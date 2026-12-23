//! The device's counters: cumulative metrics and live gauges, as relaxed atomics that are always
//! on, each timed part's longest call under a lock taken only when a call passes it, and the last
//! variant makes of compute kernels under a lock taken once a make. Each part of the runtime adds
//! to its own; nothing turns them on or off.

use crate::pipeline::DispatchVariant;
use crate::shadow::Copied;
use crate::unsubmitted::UnsubmittedCause;
use crate::{MemoryClass, PixelFormat, TextureUsage};
use ash::vk;
use metal2vulkan::cache::Hash256;
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, MeshPipelineDescriptor, RenderPipelineDescriptor, StageSource,
};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The most threads a device runs at once: its reaper, block-maker, submit, completion and host
/// threads, and its cache directory's removal thread while one runs.
const THREADS: usize = 6;

/// The upper bounds, in milliseconds, of [`Metrics::idle_frees_by_age`]'s buckets but the last.
const FREE_AGES_MS: [u64; 5] = [250, 275, 350, 500, 1000];

/// The upper bounds, in milliseconds, of [`Metrics::idle_reuses_by_age`]'s buckets but the last.
const REUSE_AGES_MS: [u64; 6] = [50, 100, 250, 500, 1000, 2000];

/// The upper bounds, in MiB, of [`Metrics::private_makes_by_len`]'s buckets past the first, the
/// unit's, but the last.
const MAKE_LENS_MIB: [u64; 4] = [32, 64, 128, 256];

/// The bucket of `nanos` under `bounds`, upper bounds in milliseconds: the first bound past it,
/// else the last bucket.
fn bucket(bounds: &[u64], nanos: u64) -> usize {
    (bounds.iter())
        .position(|&ms| nanos < ms * 1_000_000)
        .unwrap_or(bounds.len())
}

/// The bounds of each [`Timed`]'s buckets, in nanoseconds: 1, 5 and 20 ms.
const OVER_NANOS: [u64; 3] = [1_000_000, 5_000_000, 20_000_000];

/// A `vkQueueSubmit2` call longer than this, in nanoseconds (100 ms), is counted in
/// [`Metrics::submit_calls_over_100_ms`].
const LONG_SUBMIT_CALL: u64 = 100_000_000;

/// The buckets of each stage histogram of [`Metrics`]
/// ([`commit_to_scheduled`](Metrics::commit_to_scheduled) and the three after it, and
/// [`event_holds`](Metrics::event_holds)).
pub(crate) const STAGE_BUCKETS: usize = 23;

/// The stage histogram bucket of a span of `nanos` nanoseconds: 0 under 2 us, `i` from 2^i us
/// to under 2^(i+1) us, and the last from 2^22 us (about 4.19 s) on.
pub(crate) fn stage_bucket(nanos: u64) -> usize {
    match nanos / 1_000 {
        0 | 1 => 0,
        micros => (micros.ilog2() as usize).min(STAGE_BUCKETS - 1),
    }
}

/// The steps of the completion thread that split a command buffer's span from its GPU end to its
/// handlers ([`Metrics::gpu_end_to_handler_steps_nanos`]).
pub(crate) const HANDLER_STEPS: usize = 6;

/// The first bucket of [`Metrics::gpu_end_to_handler`] whose spans count in
/// [`Metrics::gpu_end_to_handler_tail`]: from 1,024 us on.
const HANDLER_TAIL_BUCKET: usize = 10;

/// A stage of a command buffer's life that [`Metrics`] keeps a histogram of.
#[derive(Clone, Copy)]
pub(crate) enum Stage {
    /// [`Metrics::commit_to_scheduled`].
    CommitToScheduled,
    /// [`Metrics::scheduled_to_gpu_start`].
    ScheduledToGpuStart,
    /// [`Metrics::gpu_run`].
    GpuRun,
    /// [`Metrics::gpu_end_to_handler`].
    GpuEndToHandler,
}

/// A part of the consumer's takes, buffer makes, exported block makes, texture makes and exported
/// surface makes the runtime times, counted on its own in [`Metrics`].
#[derive(Clone, Copy)]
pub(crate) enum Part {
    /// [`Metrics::takes`].
    Take,
    /// [`Metrics::take_lock_waits`].
    TakeLock,
    /// [`Metrics::take_makes`].
    TakeMake,
    /// [`Metrics::take_maps`].
    TakeMap,
    /// [`Metrics::take_unit_waits`].
    TakeWait,
    /// [`Metrics::maker_makes`].
    MakerMake,
    /// [`Metrics::zero_writes`].
    ZeroWrite,
    /// [`Metrics::long_take_zero_writes`].
    LongTakeZeroWrite,
    /// [`Metrics::export_makes`].
    ExportMake,
    /// [`Metrics::export_allocations`].
    ExportAllocation,
    /// [`Metrics::export_handles`].
    ExportHandle,
    /// [`Metrics::export_claims`].
    ExportClaim,
    /// [`Metrics::texture_place_lock_waits`].
    TexturePlaceLock,
    /// [`Metrics::home_lock_waits`].
    HomeLock,
    /// [`Metrics::image_creates`].
    ImageCreate,
    /// [`Metrics::image_binds`].
    ImageBind,
    /// [`Metrics::image_view_creates`].
    ImageViewCreate,
    /// [`Metrics::surface_allocations`].
    SurfaceAllocation,
    /// [`Metrics::surface_handles`].
    SurfaceHandle,
    /// [`Metrics::texture_plans`].
    TexturePlan,
    /// [`Metrics::texture_elements`].
    TextureElements,
}

/// The number of [`Part`]s.
const PARTS: usize = Part::TextureElements as usize + 1;

/// Where a first-use wait made the `VkPipeline` it waited for ([`Metrics::first_use_waits`]).
#[derive(Clone, Copy)]
pub(crate) enum FirstUse {
    /// A compute kernel's pipeline for a new workgroup size, threadgroup memory lengths or tiles
    /// ([`Metrics::first_use_variant_waits`]).
    Variant,
    /// A render content's line-class pipeline, at its first draw of lines
    /// ([`Metrics::first_use_line_waits`]).
    Lines,
    /// A render content's point-class pipeline, at its first draw of points
    /// ([`Metrics::first_use_point_waits`]).
    Points,
    /// A render content's pipeline for the depth clip mode `Clamp` or the triangle fill mode
    /// `Lines`, at its first draw under them ([`Metrics::first_use_raster_waits`]).
    Raster,
    /// A state's main pipeline, which its `finish_pipeline` makes, met by a dispatch or a draw
    /// before that make ended ([`Metrics::first_use_unfinished_waits`]).
    Unfinished,
    /// A kernel or a draw of the runtime's own, which no state of the program names
    /// ([`Metrics::first_use_own_waits`]).
    Own,
}

/// The number of [`FirstUse`] sites.
const FIRST_USE_SITES: usize = FirstUse::Own as usize + 1;

/// One of a render content's two graphics pipeline libraries a `VkPipeline` links, counted on its
/// own in [`Metrics`].
#[derive(Clone, Copy)]
pub(crate) enum LibraryPart {
    /// The vertex input interface and the pre-rasterization shaders
    /// ([`Metrics::front_libraries_made`]).
    Front,
    /// The fragment shader and the fragment output interface ([`Metrics::back_libraries_made`]).
    Back,
}

/// What a call into the translator is made for ([`Counters::translation`]): each adds to
/// [`Metrics::translation_nanos`], a render content's to
/// [`Metrics::render_translation_nanos`] too, and its fragment function's lowering to
/// [`Metrics::fragment_lowerings`] as well.
#[derive(Clone, Copy)]
pub(crate) enum TranslatorCall {
    /// A compute pipeline state's, or its kernel's.
    Kernel,
    /// A render or mesh descriptor's for a content: its variant key, its vertex function's
    /// lowering, its compile.
    Render,
    /// A render descriptor's fragment function lowered for a content.
    FragmentLowering,
}

/// The number of [`LibraryPart`] parts.
const LIBRARIES: usize = LibraryPart::Back as usize + 1;

/// The variant makes [`Counters::variant_makes`] keeps: the last this many to end.
pub(crate) const VARIANT_MAKES: usize = 256;

/// No Metal counterpart: who started a make of a compute kernel's `VkPipeline` for one
/// [`DispatchVariant`] ([`VariantMake::start`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VariantStart {
    /// The state's creation: the main pipeline of a kernel past the stage bound, which the
    /// creation makes so that the stage bound's refusal is the creation's
    /// ([`ComputePipelineState::finish_pipeline`](crate::ComputePipelineState::finish_pipeline)).
    State,
    /// A [`finish_pipeline`](crate::ComputePipelineState::finish_pipeline) call: the state's main
    /// pipeline, at a size its creation knows (a tiling kernel's tiles, an image-only kernel's
    /// square workgroups, or an observing kernel's `requiredThreadsPerThreadgroup` or declared
    /// bound of threads).
    Finish,
    /// A [`prepare_dispatch`](crate::ComputePipelineState::prepare_dispatch) call, ahead of the
    /// dispatches that run it.
    Ahead,
    /// A dispatch's encoding that found it neither made nor being made, which waited for it: a
    /// first-use wait ([`Metrics::first_use_variant_waits`]).
    FirstUse,
}

/// No Metal counterpart: one ended make of a compute kernel's `VkPipeline`
/// ([`Counters::variant_makes`]): the key it was made for, who started it, when it began and
/// ended, and the first-use waits that waited for it. Times are [`host_time`](crate::host_time)'s.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariantMake {
    /// Its number among the device's variant makes, from 0, in the order they ended.
    pub number: u64,
    /// The key of the dispatches that run it, as
    /// [`dispatch_variant`](crate::ComputePipelineState::dispatch_variant) answers them; the
    /// states of one content share it.
    pub variant: DispatchVariant,
    /// Who started it.
    pub start: VariantStart,
    /// When it began: when it was entered as being made, before its `vkCreateComputePipelines`
    /// call.
    pub began: u64,
    /// When it ended, made or failed.
    pub ended: u64,
    /// Whether it made the `VkPipeline`. A make that failed is made again by the next call or
    /// dispatch that needs it, a make of its own.
    pub made: bool,
    /// The first-use waits that waited for it: the dispatch that started it where
    /// [`start`](Self::start) is [`VariantStart::FirstUse`], and each dispatch that found it being
    /// made, a make already in flight.
    pub waits: u32,
    /// When the earliest of those waits began; 0 where none waited.
    pub first_wait: u64,
}

/// The rows [`Counters::slow_pipelines`] keeps.
pub(crate) const SLOW_PIPELINES: usize = 8;

/// No Metal counterpart: one of the slowest driver calls that made a pipeline since the device was
/// made ([`Counters::slow_pipelines`]). One row is one `vkCreateComputePipelines` or
/// `vkCreateGraphicsPipelines` call of the device, made or failed, not one state: a state's
/// pipeline takes several calls where the device links it from a front and a back library, where
/// its texture buffers may be held as words, and, for a render state on a device without the
/// attachment feedback loop, where it is made in both render pass object forms. The time of a
/// stage helper process ([`Device::fill_stage`](crate::Device::fill_stage)), which compiles on a
/// device of its own, is in no row. Times are [`host_time`](crate::host_time)'s.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlowPipeline {
    /// The [`FunctionInfo::air_hash`](metal2vulkan::library::FunctionInfo::air_hash) of the
    /// functions of its state, in the pipeline's order: the kernel; the vertex and the fragment
    /// function; or the object, the mesh and the fragment function. `None` where the state has no
    /// function or the consumer compiled it, and in every place for the runtime's own pipelines.
    pub functions: [Option<Hash256>; 3],
    /// A render state's colour attachments' pixel formats, by index, which tell apart the states of
    /// one set of functions; all `None` for a kernel and for the runtime's own pipelines.
    pub color_formats: [Option<PixelFormat>; 8],
    /// The runtime's own work before the call: the make of the content the pipeline is made from,
    /// its translation, the cache directory's lookups and, for a render state, its shader modules.
    /// The calls of one module answer one time. 0 for the runtime's own pipelines.
    pub content_nanos: u64,
    /// The call's length, which orders the rows.
    pub driver_nanos: u64,
    /// Whether the driver took the pipeline from the pipeline cache the call named, by its own word
    /// (`VkPipelineCreationFeedback`, as [`Metrics::pipeline_cache_hits`] counts it): `None` where
    /// it left the feedback invalid or the call made no pipeline. Vulkan asks a driver to set the
    /// hit where it can, no more, and to count the large majority of the work, not all of it: one
    /// that caches a shader's text and compiles it after a hit answers a hit for a long call.
    pub cache_hit: Option<bool>,
    /// When the call began.
    pub began: u64,
    /// The device's other such calls the driver was already running then.
    pub in_flight: u32,
    /// The longest a draw or a dispatch of the content waited while the call ran
    /// ([`Metrics::first_use_waits`]), a call on its own thread among them. 0 where none did: only
    /// the thread that asked for the make spent the time, in a `finish_pipeline` or a
    /// `prepare_dispatch` call or the creation of a kernel's state past the stage bound.
    pub first_use_wait_nanos: u64,
}

/// What a pipeline is made from, for its [`SlowPipeline`] row: the hashes of its functions,
/// its colour formats and the time its content's make took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Origin {
    pub(crate) functions: [Option<Hash256>; 3],
    pub(crate) colors: [Option<PixelFormat>; 8],
    pub(crate) nanos: u64,
}

/// The runtime's own pipelines' [`Origin`].
pub(crate) const OWN: Origin = Origin {
    functions: [None; 3],
    colors: [None; 8],
    nanos: 0,
};

impl Origin {
    /// Of `kernel`, whose content's make began at `began` and ends now.
    pub(crate) fn kernel(kernel: &StageSource, began: u64) -> Origin {
        Origin::of([Some(kernel), None, None], &[None; 8], began)
    }

    /// Of `descriptor`'s functions and colours ([`kernel`](Self::kernel)).
    pub(crate) fn render(descriptor: &RenderPipelineDescriptor, began: u64) -> Origin {
        let stages = [Some(&descriptor.vertex), descriptor.fragment.as_ref(), None];
        Origin::of(stages, &descriptor.color_attachments, began)
    }

    /// Of `descriptor`'s functions and colours ([`kernel`](Self::kernel)).
    pub(crate) fn mesh(descriptor: &MeshPipelineDescriptor, began: u64) -> Origin {
        let stages = [
            descriptor.object.as_ref(),
            Some(&descriptor.mesh),
            descriptor.fragment.as_ref(),
        ];
        Origin::of(stages, &descriptor.color_attachments, began)
    }

    fn of(
        stages: [Option<&StageSource>; 3],
        colors: &[Option<ColorAttachmentDescriptor>; 8],
        began: u64,
    ) -> Origin {
        Origin {
            functions: stages.map(|stage| match stage {
                Some(StageSource::Function(function)) => Some(function.function.info().air_hash),
                Some(StageSource::Compiled(_)) | None => None,
            }),
            colors: (colors.each_ref()).map(|color| color.as_ref().map(|c| c.pixel_format)),
            nanos: crate::host_time().saturating_sub(began),
        }
    }
}

/// The slowest driver calls that made a pipeline ([`Counters::slow_pipelines`]).
#[derive(Default)]
struct SlowPipelines {
    /// The calls the driver is running.
    in_flight: AtomicU32,
    /// The shortest row's time once every row is taken, 0 before: a call no longer than it takes
    /// no lock.
    least: AtomicU64,
    /// At most [`SLOW_PIPELINES`] rows, the slowest first.
    rows: Mutex<Vec<SlowPipeline>>,
}

/// The last [`VARIANT_MAKES`] variant makes to end, oldest first, and the number of the next.
#[derive(Default)]
struct VariantMakes {
    next: u64,
    kept: VecDeque<VariantMake>,
}

/// A [`Part`]'s longest call: its nanoseconds, its bytes, and whether it made an allocation of
/// its own ([`Timed::longest_made`]); a [`Site`]'s longest allocation, its nanoseconds and bytes
/// ([`SiteAllocations::longest_bytes`]).
#[derive(Clone, Copy, Default)]
struct Longest {
    nanos: u64,
    bytes: u64,
    made: bool,
}

/// A metric the runtime adds to.
#[derive(Clone, Copy)]
pub(crate) enum Metric {
    /// [`Metrics::submissions`].
    Submissions,
    /// [`Metrics::passes`].
    Passes,
    /// [`Metrics::pass_start_barriers`].
    PassStartBarriers,
    /// [`Metrics::pass_home_barriers`].
    PassHomeBarriers,
    /// [`Metrics::blit_barriers`].
    BlitBarriers,
    /// [`Metrics::dispatch_after_write_barriers`].
    DispatchAfterWriteBarriers,
    /// [`Metrics::dispatch_write_after_read_barriers`].
    DispatchWriteAfterReadBarriers,
    /// [`Metrics::dispatch_encoder_end_barriers`].
    DispatchEncoderEndBarriers,
    /// [`Metrics::dispatch_pass_end_barriers`].
    DispatchPassEndBarriers,
    /// [`Metrics::dispatch_indirect_barriers`].
    DispatchIndirectBarriers,
    /// [`Metrics::dispatch_unbound_barriers`].
    DispatchUnboundBarriers,
    /// [`Metrics::dispatch_arena_piece_barriers`].
    DispatchArenaPieceBarriers,
    /// [`Metrics::dispatch_heap_barriers`].
    DispatchHeapBarriers,
    /// [`Metrics::dispatch_other_barriers`].
    DispatchOtherBarriers,
    /// [`Metrics::segment_end_barriers`].
    SegmentEndBarriers,
    /// [`Metrics::upload_barriers`].
    UploadBarriers,
    /// [`Metrics::submit_barriers`].
    SubmitBarriers,
    /// [`Metrics::other_barriers`].
    OtherBarriers,
    /// [`Metrics::pipelines_created`].
    PipelinesCreated,
    /// [`Metrics::pipelines_linked`].
    PipelinesLinked,
    /// [`Metrics::libraries_made`].
    LibrariesMade,
    /// [`Metrics::blocks_made`].
    BlocksMade,
    /// [`Metrics::dispatches_without_effects`].
    DispatchesWithoutEffects,
    /// [`Metrics::private_arena_dispatches`].
    PrivateArenaDispatches,
    /// [`Metrics::emulated_simdgroup_dispatches`].
    EmulatedSimdgroupDispatches,
    /// [`Metrics::partial_variant_whole_grids`].
    PartialVariantWholeGrids,
    /// [`Metrics::partial_variant_ragged_grids`].
    PartialVariantRaggedGrids,
    /// [`Metrics::extended_view_dispatches`].
    ExtendedViewDispatches,
    /// [`Metrics::level_field_commands`].
    LevelFieldCommands,
    /// [`Metrics::private_arena_pieces`].
    PrivateArenaPieces,
    /// [`Metrics::private_arena_blocks`].
    PrivateArenaBlocks,
    /// [`Metrics::translations`].
    Translations,
    /// [`Metrics::translations_loaded`].
    TranslationsLoaded,
    /// [`Metrics::render_records_read`].
    RenderRecordsRead,
    /// [`Metrics::render_records_stale`].
    RenderRecordsStale,
    /// [`Metrics::word_contents`].
    WordContents,
    /// [`Metrics::heap_word_runs`].
    HeapWordRuns,
    /// [`Metrics::tested_word_runs`].
    TestedWordRuns,
    /// [`Metrics::depth_range_twins`].
    DepthRangeTwins,
    /// [`Metrics::viewport_twins`].
    ViewportTwins,
    /// [`Metrics::pulled_twins`].
    PulledTwins,
    /// [`Metrics::creations_before_seed`].
    CreationsBeforeSeed,
    /// [`Metrics::cache_writes_dropped`].
    CacheWritesDropped,
    /// [`Metrics::pipeline_caches_replaced`].
    PipelineCachesReplaced,
    /// [`Metrics::kernel_makes_dropped`].
    KernelMakesDropped,
    /// [`Metrics::pipeline_cache_writes_skipped`].
    PipelineCacheWritesSkipped,
    /// [`Metrics::ring_writes`].
    RingWrites,
    /// [`Metrics::pushes`].
    Pushes,
    /// [`Metrics::pushes_held`].
    PushesHeld,
    /// [`Metrics::bound_dispatches`].
    BoundDispatches,
    /// [`Metrics::address_dispatches`].
    AddressDispatches,
    /// [`Metrics::buffer_sets_written`].
    BufferSetsWritten,
    /// [`Metrics::buffer_sets_held`].
    BufferSetsHeld,
    /// [`Metrics::upload_waits`].
    UploadWaits,
    /// [`Metrics::staging_sleeps`].
    StagingSleeps,
    /// [`Metrics::synchronizations`].
    Synchronizations,
    /// [`Metrics::allocations_freed`].
    AllocationsFreed,
    /// [`Metrics::submissions_during_frees`].
    SubmissionsDuringFrees,
    /// [`Metrics::untimed_command_buffers`].
    UntimedCommandBuffers,
    /// [`Metrics::sampler_element_writes`].
    SamplerElementWrites,
    /// [`Metrics::stamps_not_available`].
    StampsNotAvailable,
    /// [`Metrics::completion_pairings`].
    CompletionPairings,
    /// [`Metrics::waits_behind_counter`].
    WaitsBehindCounter,
    /// [`Metrics::external_acquires`].
    ExternalAcquires,
    /// [`Metrics::external_releases`].
    ExternalReleases,
    /// [`Metrics::d3d11_plane_submissions`].
    D3d11PlaneSubmissions,
    /// [`Metrics::d3d11_plane_parts`].
    D3d11PlaneParts,
    /// [`Metrics::surfaces_in_place`].
    SurfacesInPlace,
    /// [`Metrics::surfaces_copied`].
    SurfacesCopied,
    /// [`Metrics::surface_release_waits`].
    SurfaceReleaseWaits,
    /// [`Metrics::surface_release_merges`].
    SurfaceReleaseMerges,
    /// [`Metrics::textures_in_place_over_imports`].
    TexturesInPlaceOverImports,
    /// [`Metrics::chroma_contents`].
    ChromaContents,
    /// [`Metrics::chroma_launches`].
    ChromaLaunches,
    /// [`Metrics::two_plane_contents`].
    TwoPlaneContents,
    /// [`Metrics::two_plane_launches`].
    TwoPlaneLaunches,
    /// [`Metrics::rows_contents`].
    RowsContents,
    /// [`Metrics::rows_contents_unrun`].
    RowsContentsUnrun,
    /// [`Metrics::rows_dispatches`].
    RowsDispatches,
    /// [`Metrics::exported_blocks_addressed`].
    ExportedBlocksAddressed,
    /// [`Metrics::texture_clear_barriers`].
    TextureClearBarriers,
    /// [`Metrics::managed_over_releases`].
    ManagedOverReleases,
    /// [`Metrics::managed_over_release_copies`].
    ManagedOverReleaseCopies,
    /// [`Metrics::attachment_loop_reads`].
    AttachmentLoopReads,
    /// [`Metrics::attachment_in_place_reads`].
    AttachmentInPlaceReads,
    /// [`Metrics::colorless_attachment_reads`].
    ColorlessAttachmentReads,
    /// [`Metrics::in_pass_barriers`].
    InPassBarriers,
    /// [`Metrics::unslotted_attachment_reads`].
    UnslottedAttachmentReads,
    /// [`Metrics::unread_texture_declarations`].
    UnreadTextureDeclarations,
    /// [`Metrics::sparse_binds`].
    SparseBinds,
    /// [`Metrics::sparse_bind_reads`].
    SparseBindReads,
    /// [`Metrics::import_settles`].
    ImportSettles,
    /// [`Metrics::imports_held`].
    ImportsHeld,
    /// [`Metrics::resolves`].
    Resolves,
    /// [`Metrics::preprocess_regions_remade`].
    PreprocessRegionsRemade,
    /// [`Metrics::stage_fills`].
    StageFills,
    /// [`Metrics::stage_fills_unwritten`].
    StageFillsUnwritten,
    /// [`Metrics::pipelines_from_stage_fills`].
    PipelinesFromStageFills,
    /// [`Metrics::visibility_queries_split`].
    VisibilityQueriesSplit,
    /// [`Metrics::visibility_results_summed`].
    VisibilityResultsSummed,
    /// [`Metrics::overlapping_copies_refused`].
    OverlappingCopiesRefused,
    /// [`Metrics::heap_moves`].
    HeapMoves,
    /// [`Metrics::stencil_bit_draws`].
    StencilBitDraws,
    /// [`Metrics::sample_copies`].
    SampleCopies,
    /// [`Metrics::sample_interpolating_states`].
    SampleInterpolatingStates,
    /// [`Metrics::rendering_interrupts`].
    RenderingInterrupts,
    /// [`Metrics::mesh_threadgroups_past_device`].
    MeshThreadgroupsPastDevice,
    /// [`Metrics::mesh_draws_launched`].
    MeshDrawsLaunched,
    /// [`Metrics::mesh_object_grids_whole`].
    MeshObjectGridsWhole,
    /// [`Metrics::mesh_object_grids_in_pieces`].
    MeshObjectGridsInPieces,
    /// [`Metrics::indirect_executions`].
    IndirectExecutions,
    /// [`Metrics::indirect_execution_commands`].
    IndirectExecutionCommands,
    /// [`Metrics::indirect_state_runs`].
    IndirectStateRuns,
    /// [`Metrics::indirect_record_draws`].
    IndirectRecordDraws,
    /// [`Metrics::submit_retries`].
    SubmitRetries,
    /// [`Metrics::command_buffers_out_of_memory`].
    CommandBuffersOutOfMemory,
    /// [`Metrics::allocation_retries`].
    AllocationRetries,
    /// [`Metrics::allocation_retries_made`].
    AllocationRetriesMade,
    /// [`Metrics::record_retries`].
    RecordRetries,
    /// [`Metrics::renderings_before_first_draw`].
    RenderingsBeforeFirstDraw,
    /// [`Metrics::repeated_state_sets`].
    RepeatedStateSets,
    /// [`Metrics::over_copies_before_clears`].
    OverCopiesBeforeClears,
    /// [`Metrics::over_copy_bytes_before_clears`].
    OverCopyBytesBeforeClears,
    /// [`Metrics::renderings_not_begun`].
    RenderingsNotBegun,
    /// [`Metrics::ycbcr_load_draws`].
    YCbCrLoadDraws,
    /// [`Metrics::ycbcr_store_draws`].
    YCbCrStoreDraws,
    /// [`Metrics::ycbcr_store_dispatches`].
    YCbCrStoreDispatches,
    /// [`Metrics::ycbcr_unstored_textures`].
    YCbCrUnstoredTextures,
    /// [`Metrics::home_moves`].
    HomeMoves,
    /// [`Metrics::content_lookups_at_encode`].
    ContentLookupsAtEncode,
    /// [`Metrics::over_copy_batches`].
    OverCopyBatches,
    /// [`Metrics::textures_copied_over_made`].
    TexturesCopiedOverMade,
    /// [`Metrics::textures_copied_over_gone_copied_at_most_once`].
    TexturesCopiedOverGoneAtMostOnce,
    /// [`Metrics::textures_copied_over_gone_copied_2_to_10`].
    TexturesCopiedOverGone2To10,
    /// [`Metrics::textures_copied_over_gone_copied_over_10`].
    TexturesCopiedOverGoneOver10,
}

/// The number of [`Metric`]s.
const METRICS: usize = Metric::TexturesCopiedOverGoneOver10 as usize + 1;

/// Every [`Metric`], in its order: each at its own index.
const METRIC_ORDER: [Metric; METRICS] = [
    Metric::Submissions,
    Metric::Passes,
    Metric::PassStartBarriers,
    Metric::PassHomeBarriers,
    Metric::BlitBarriers,
    Metric::DispatchAfterWriteBarriers,
    Metric::DispatchWriteAfterReadBarriers,
    Metric::DispatchEncoderEndBarriers,
    Metric::DispatchPassEndBarriers,
    Metric::DispatchIndirectBarriers,
    Metric::DispatchUnboundBarriers,
    Metric::DispatchArenaPieceBarriers,
    Metric::DispatchHeapBarriers,
    Metric::DispatchOtherBarriers,
    Metric::SegmentEndBarriers,
    Metric::UploadBarriers,
    Metric::SubmitBarriers,
    Metric::OtherBarriers,
    Metric::PipelinesCreated,
    Metric::PipelinesLinked,
    Metric::LibrariesMade,
    Metric::BlocksMade,
    Metric::DispatchesWithoutEffects,
    Metric::PrivateArenaDispatches,
    Metric::EmulatedSimdgroupDispatches,
    Metric::PartialVariantWholeGrids,
    Metric::PartialVariantRaggedGrids,
    Metric::ExtendedViewDispatches,
    Metric::LevelFieldCommands,
    Metric::PrivateArenaPieces,
    Metric::PrivateArenaBlocks,
    Metric::Translations,
    Metric::TranslationsLoaded,
    Metric::RenderRecordsRead,
    Metric::RenderRecordsStale,
    Metric::WordContents,
    Metric::HeapWordRuns,
    Metric::TestedWordRuns,
    Metric::DepthRangeTwins,
    Metric::ViewportTwins,
    Metric::PulledTwins,
    Metric::CreationsBeforeSeed,
    Metric::CacheWritesDropped,
    Metric::PipelineCachesReplaced,
    Metric::KernelMakesDropped,
    Metric::PipelineCacheWritesSkipped,
    Metric::RingWrites,
    Metric::Pushes,
    Metric::PushesHeld,
    Metric::BoundDispatches,
    Metric::AddressDispatches,
    Metric::BufferSetsWritten,
    Metric::BufferSetsHeld,
    Metric::UploadWaits,
    Metric::StagingSleeps,
    Metric::Synchronizations,
    Metric::AllocationsFreed,
    Metric::SubmissionsDuringFrees,
    Metric::UntimedCommandBuffers,
    Metric::SamplerElementWrites,
    Metric::StampsNotAvailable,
    Metric::CompletionPairings,
    Metric::WaitsBehindCounter,
    Metric::ExternalAcquires,
    Metric::ExternalReleases,
    Metric::D3d11PlaneSubmissions,
    Metric::D3d11PlaneParts,
    Metric::SurfacesInPlace,
    Metric::SurfacesCopied,
    Metric::SurfaceReleaseWaits,
    Metric::SurfaceReleaseMerges,
    Metric::TexturesInPlaceOverImports,
    Metric::ChromaContents,
    Metric::ChromaLaunches,
    Metric::TwoPlaneContents,
    Metric::TwoPlaneLaunches,
    Metric::RowsContents,
    Metric::RowsContentsUnrun,
    Metric::RowsDispatches,
    Metric::ExportedBlocksAddressed,
    Metric::TextureClearBarriers,
    Metric::ManagedOverReleases,
    Metric::ManagedOverReleaseCopies,
    Metric::AttachmentLoopReads,
    Metric::AttachmentInPlaceReads,
    Metric::ColorlessAttachmentReads,
    Metric::InPassBarriers,
    Metric::UnslottedAttachmentReads,
    Metric::UnreadTextureDeclarations,
    Metric::SparseBinds,
    Metric::SparseBindReads,
    Metric::ImportSettles,
    Metric::ImportsHeld,
    Metric::Resolves,
    Metric::PreprocessRegionsRemade,
    Metric::StageFills,
    Metric::StageFillsUnwritten,
    Metric::PipelinesFromStageFills,
    Metric::VisibilityQueriesSplit,
    Metric::VisibilityResultsSummed,
    Metric::OverlappingCopiesRefused,
    Metric::HeapMoves,
    Metric::StencilBitDraws,
    Metric::SampleCopies,
    Metric::SampleInterpolatingStates,
    Metric::RenderingInterrupts,
    Metric::MeshThreadgroupsPastDevice,
    Metric::MeshDrawsLaunched,
    Metric::MeshObjectGridsWhole,
    Metric::MeshObjectGridsInPieces,
    Metric::IndirectExecutions,
    Metric::IndirectExecutionCommands,
    Metric::IndirectStateRuns,
    Metric::IndirectRecordDraws,
    Metric::SubmitRetries,
    Metric::CommandBuffersOutOfMemory,
    Metric::AllocationRetries,
    Metric::AllocationRetriesMade,
    Metric::RecordRetries,
    Metric::RenderingsBeforeFirstDraw,
    Metric::RepeatedStateSets,
    Metric::OverCopiesBeforeClears,
    Metric::OverCopyBytesBeforeClears,
    Metric::RenderingsNotBegun,
    Metric::YCbCrLoadDraws,
    Metric::YCbCrStoreDraws,
    Metric::YCbCrStoreDispatches,
    Metric::YCbCrUnstoredTextures,
    Metric::HomeMoves,
    Metric::ContentLookupsAtEncode,
    Metric::OverCopyBatches,
    Metric::TexturesCopiedOverMade,
    Metric::TexturesCopiedOverGoneAtMostOnce,
    Metric::TexturesCopiedOverGone2To10,
    Metric::TexturesCopiedOverGoneOver10,
];

// Each metric of the order is at its own index.
const _: () = {
    let mut at = 0;
    while at < METRICS {
        assert!(METRIC_ORDER[at] as usize == at);
        at += 1;
    }
};

/// What a command buffer's recording counts as its encoders record, added to the device's
/// counters once an encoder ends ([`Counters::add`]): no command an encoder records writes a
/// counter the device's threads share.
pub(crate) struct Tally {
    counts: [u64; METRICS],
    /// The metrics counted since the tally was last added, a bit each: metric `m`'s bit `m % 64`
    /// of word `m / 64`.
    counted: [u64; METRICS.div_ceil(64)],
}

impl Default for Tally {
    fn default() -> Self {
        Tally {
            counts: [0; METRICS],
            counted: [0; METRICS.div_ceil(64)],
        }
    }
}

impl Tally {
    /// Counts one more of `metric`.
    pub(crate) fn count(&mut self, metric: Metric) {
        self.count_by(metric, 1);
    }

    /// Counts `n` more of `metric`; none leaves it uncounted.
    pub(crate) fn count_by(&mut self, metric: Metric, n: u64) {
        if n == 0 {
            return;
        }
        let at = metric as usize;
        self.counts[at] += n;
        self.counted[at / 64] |= 1 << (at % 64);
    }
}

/// Of `barriers`, image barriers the runtime records, those [`Metrics::home_moves`] counts: a
/// move between two layouts, from neither undefined nor preinitialized, that names neither the
/// attachment feedback layout nor the present layout.
pub(crate) fn home_moves(barriers: &[ash::vk::ImageMemoryBarrier2<'_>]) -> u64 {
    use ash::vk::ImageLayout as L;
    let kept = [L::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, L::PRESENT_SRC_KHR];
    let first = [L::UNDEFINED, L::PREINITIALIZED];
    (barriers.iter())
        .filter(|b| {
            b.old_layout != b.new_layout
                && !first.contains(&b.old_layout)
                && !kept.contains(&b.old_layout)
                && !kept.contains(&b.new_layout)
        })
        .count() as u64
}

/// A gauge the runtime moves.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gauge {
    /// [`Gauges::handles_out`].
    HandlesOut,
    /// [`Gauges::buffers`].
    Buffers,
    /// [`Gauges::textures`].
    Textures,
    /// [`Gauges::samplers`].
    Samplers,
    /// [`Gauges::lod_clamp_variants`].
    LodClampVariants,
    /// [`Gauges::level_elements`].
    LevelElements,
    /// [`Gauges::descriptor_slots`].
    DescriptorSlots,
    /// [`Gauges::pipelines`].
    Pipelines,
    /// [`Gauges::kernels`].
    Kernels,
    /// [`Gauges::kernel_variants`].
    KernelVariants,
    /// [`Gauges::word_pipelines`].
    WordPipelines,
    /// [`Gauges::libraries`].
    Libraries,
    /// [`Gauges::word_texture_buffers`].
    WordTextureBuffers,
    /// [`Gauges::rows_views`].
    RowsViews,
    /// [`Gauges::chroma_textures`].
    ChromaTextures,
    /// [`Gauges::two_plane_textures`].
    TwoPlaneTextures,
    /// The textures and views of `BGR10_XR_sRGB` that shaders may read through an index of their
    /// own, read inside the crate alone: while any lives, a draw or dispatch of a stage that reaches
    /// a `float` colour texture through a handle (`PipelineInterface::handle_float_images`) runs the
    /// content lowered under `LoweringInputs::xr_srgb_handles`.
    XrSrgbTextures,
    /// The textures and views whose codes a function maps to Metal's values only in a content with
    /// the map of extended-range textures (`TextureInner::holds_codes`), read inside the crate
    /// alone: while any lives, a draw or dispatch of a stage that reaches a `float` colour texture
    /// through a handle runs such a content (`Kinds::maps`).
    CodedTextures,
    /// The textures over Managed buffers' device copies in images of their own, live or released
    /// with a copy back owed (`crate::over::ManagedOvers`'s entries), read inside the crate alone:
    /// while there are none, a draw that reaches a Managed buffer looks at no buffer for one.
    ManagedOvers,
    /// The render pipeline states alive a draw or an execution of which waits for the passes
    /// before it with every stage (`crate::render::RenderCompiled::early`), read inside the crate
    /// alone: while one lives, each pass's barriers are of every stage.
    EarlyStates,
    /// The `R10UnormX6` textures and views that shaders may reach through an index of their own,
    /// read inside the crate alone (`crate::texture::live_padded_plane`): while any lives, a draw
    /// or dispatch of a stage that reads or writes a plain 2D `float` texture through a handle
    /// (`PipelineInterface::handle_float_images`, `handle_float_writes`) runs the content lowered
    /// under `LoweringInputs::padded_handles`.
    R10X6Textures,
    /// As [`R10X6Textures`](Self::R10X6Textures), of `RG10UnormX12`.
    Rg10X12Textures,
    /// [`Gauges::kernel_entries`].
    KernelEntries,
    /// [`Gauges::texture_facts`].
    TextureFacts,
    /// [`Gauges::render_contents`].
    RenderContents,
    /// [`Gauges::attachment_views`].
    AttachmentViews,
    /// [`Gauges::blocks`].
    Blocks,
    /// [`Gauges::allocations_in_use`].
    AllocationsInUse,
    /// [`Gauges::ring_blocks`].
    RingBlocks,
    /// [`Gauges::command_buffers`].
    CommandBuffers,
    /// [`Gauges::events`].
    Events,
    /// [`Gauges::device_samplers`].
    DeviceSamplers,
    /// [`Gauges::spilled_bytes`].
    SpilledBytes,
    /// [`Gauges::managed_spilled_bytes`].
    ManagedSpilledBytes,
    /// [`Gauges::host_bytes`].
    HostBytes,
    /// [`Gauges::shared_allocation_bytes`].
    SharedAllocationBytes,
    /// [`Gauges::private_allocation_bytes`].
    PrivateAllocationBytes,
    /// [`Gauges::shared_idle_bytes`].
    SharedIdleBytes,
    /// [`Gauges::private_idle_bytes`].
    PrivateIdleBytes,
    /// [`Gauges::staging_bytes`].
    StagingBytes,
    /// [`Gauges::stage_entries`].
    StageEntries,
    /// [`Gauges::stage_entry_bytes`].
    StageEntryBytes,
    /// [`Gauges::pipeline_cache_bytes`].
    PipelineCacheBytes,
    /// [`Gauges::shadows`].
    Shadows,
    /// [`Gauges::shadow_bytes`].
    ShadowBytes,
    /// [`Gauges::resolve_images`].
    ResolveImages,
    /// [`Gauges::resolve_image_bytes`].
    ResolveImageBytes,
    /// [`Gauges::render_passes`].
    RenderPasses,
    /// [`Gauges::framebuffers`].
    Framebuffers,
    /// [`Gauges::plane_stand_ins`].
    PlaneStandIns,
    /// [`Gauges::plane_stand_in_bytes`].
    PlaneStandInBytes,
    /// [`Gauges::ycbcr_float_images`].
    YCbCrFloatImages,
    /// [`Gauges::ycbcr_float_image_bytes`].
    YCbCrFloatImageBytes,
    /// [`Gauges::textures_copied_over`].
    TexturesCopiedOver,
    /// [`Gauges::recorder_command_buffers`].
    RecorderCommandBuffers,
    /// [`Gauges::idle_recorder_command_buffers`].
    IdleRecorderCommandBuffers,
    /// [`Gauges::timestamp_pools`].
    TimestampPools,
    /// [`Gauges::occlusion_pools`].
    OcclusionPools,
    /// [`Gauges::buffer_set_pools`].
    BufferSetPools,
    /// [`Gauges::input_set_pools`].
    InputSetPools,
    /// [`Gauges::second_plane_sets`].
    SecondPlaneSets,
    /// [`Gauges::imports`].
    Imports,
    /// [`Gauges::exports`].
    Exports,
    /// [`Gauges::surface_imports`].
    SurfaceImports,
    /// [`Gauges::surface_buffers`].
    SurfaceBuffers,
    /// [`Gauges::over_imports`].
    OverImports,
    /// [`Gauges::texture_block_bytes`].
    TextureBlockBytes,
    /// [`Gauges::texture_block_held_bytes`].
    TextureBlockHeldBytes,
    /// [`Gauges::texture_block_sparse_bytes`].
    TextureBlockSparseBytes,
    /// [`Gauges::texture_block_sparse_blocks`].
    TextureBlockSparseBlocks,
    /// [`Gauges::private_take_held_bytes`].
    PrivateTakeHeldBytes,
    /// [`Gauges::private_take_bytes`].
    PrivateTakeBytes,
    /// [`Gauges::private_take_sparse_bytes`].
    PrivateTakeSparseBytes,
    /// [`Gauges::private_take_sparse_allocations`].
    PrivateTakeSparseAllocations,
    /// [`Gauges::private_units`].
    PrivateUnits,
    /// [`Gauges::private_unit_used_bytes`].
    PrivateUnitUsedBytes,
    /// [`Gauges::texture_own_bytes`].
    TextureOwnBytes,
    /// [`Gauges::shared_buffer_bytes`].
    SharedBufferBytes,
    /// [`Gauges::private_buffer_bytes`].
    PrivateBufferBytes,
    /// [`Gauges::shared_placed_bytes`].
    SharedPlacedBytes,
    /// [`Gauges::private_placed_bytes`].
    PrivatePlacedBytes,
    /// [`Gauges::import_bytes`].
    ImportBytes,
    /// [`Gauges::export_bytes`].
    ExportBytes,
    /// [`Gauges::surface_import_bytes`].
    SurfaceImportBytes,
    /// [`Gauges::releases_waiting`].
    ReleasesWaiting,
    /// [`Gauges::managed_overs_released`].
    ManagedOversReleased,
    /// [`Gauges::unfreed_bytes`].
    UnfreedBytes,
    /// [`Gauges::frees_in_flight`].
    FreesInFlight,
    /// [`Gauges::unsubmitted_command_buffers`].
    UnsubmittedCommandBuffers,
    /// [`Gauges::releases_behind_unsubmitted`].
    ReleasesBehindUnsubmitted,
    /// [`Gauges::indirect_command_buffers`].
    IndirectCommandBuffers,
    /// [`Gauges::preprocess_used_bytes`].
    PreprocessUsedBytes,
    /// [`Gauges::preprocess_idle_bytes`].
    PreprocessIdleBytes,
}

/// A site that allocates on the consumer's threads, inside its calls, counted on its own in
/// [`Metrics`].
#[derive(Clone, Copy)]
pub(crate) enum Site {
    /// [`Metrics::texture_allocations`].
    Texture,
    /// [`Metrics::texture_block_allocations`].
    TextureBlock,
    /// [`Metrics::ring_block_allocations`].
    RingBlock,
    /// [`Metrics::staging_region_allocations`].
    StagingRegion,
    /// [`Metrics::zero_source_allocations`].
    ZeroSource,
    /// [`Metrics::shared_take_allocations`].
    SharedTake,
    /// [`Metrics::private_take_allocations`].
    PrivateTake,
    /// [`Metrics::private_arena_allocations`].
    PrivateArena,
}

impl Site {
    /// The site of the consumer's takes of `class` ([`Device::take_block`](crate::Device::take_block)).
    pub(crate) fn take(class: crate::MemoryClass) -> Site {
        match class {
            crate::MemoryClass::Shared => Site::SharedTake,
            crate::MemoryClass::Private => Site::PrivateTake,
        }
    }
}

/// The number of [`Site`]s.
const SITES: usize = Site::PrivateArena as usize + 1;

/// No Metal counterpart, as Metal makes no such copy: why a texture over a buffer
/// ([`Buffer::new_texture`](crate::Buffer::new_texture)) lives in an image of its own that the
/// device copies its bytes into and back, as the texture's making decides it, or, for one in place
/// over host memory's import, its one restore pair: the [`Metrics`] pair its copies count in, and
/// an [`OverCopyKind`]'s cause.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverCause {
    /// The buffer's bytes are in host memory's import, and the device is discrete or virtual
    /// ([`Device::has_unified_memory`](crate::Device::has_unified_memory) false) or its external
    /// image query offers no linear image of the texture's format and usage for its handle: the
    /// copies at the texture's uses ([`Metrics::over_copies_host_memory`]).
    HostMemory,
    /// Not a copied texture: one in place over host memory's import, on an integrated or CPU
    /// device, whose move home comes between a save of the bytes under it and their write-back,
    /// one pair of copies in the texture's life, inside its make
    /// ([`Metrics::over_copies_host_memory_restore`]).
    HostMemoryRestore,
    /// A dma-buf's one import that takes no image here ([`Metrics::over_copies_dma_buf`]).
    DmaBuf,
    /// An import over several dma-bufs ([`Metrics::over_copies_dma_bufs`]).
    DmaBufs,
    /// Memory dedicated to one object ([`Metrics::over_copies_dedicated`]).
    Dedicated,
    /// An exported surface's buffer ([`Metrics::over_copies_surface`]).
    Surface,
    /// A block whose memory spilled ([`Metrics::over_copies_spilled`]).
    Spilled,
    /// No linear image of the format, usage and size ([`Metrics::over_copies_linear`]).
    Linear,
    /// A format feature the linear tiling lacks ([`Metrics::over_copies_linear_features`]).
    LinearFeatures,
    /// No linear image with the storage usage for the texture's views of another format, which
    /// Metal lets it write through (`PixelFormatView` with `ShaderWrite` usage), where the device
    /// makes the plain linear image ([`Metrics::over_copies_view_storage`]).
    ViewStorage,
    /// The linear image's rows at another pitch ([`Metrics::over_copies_pitch`]).
    Pitch,
    /// A render target's subresource or backing past its reach ([`Metrics::over_copies_render_reach`]).
    RenderReach,
    /// A place off the image's alignment ([`Metrics::over_copies_alignment`]).
    Alignment,
    /// The linear image's other memory requirements ([`Metrics::over_copies_image_memory`]).
    ImageMemory,
    /// A dma-buf's explicit `DRM_FORMAT_MOD_LINEAR` image whose one plane, at the texture's place
    /// in the dma-buf and at its `bytes_per_row`, ends past the dma-buf (its place plus its height
    /// of rows at that pitch), or the driver refuses
    /// (`VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT`), or the driver makes but lays at
    /// another offset or row pitch, or a driver-bug row says the driver reads at another pitch:
    /// which of the four, its [`PlaneLayoutCause`] ([`Metrics::over_copies_plane_layout`], which
    /// counts the four together).
    PlaneLayout(PlaneLayoutCause),
    /// A dma-buf's explicit `DRM_FORMAT_MOD_LINEAR` image whose own import of the dma-buf would
    /// pass half the device's `maxMemoryAllocationCount` in such imports
    /// ([`Gauges::over_imports`](crate::Gauges::over_imports)) or its `maxMemoryAllocationCount`
    /// of live allocations, or finds no fd to spare for its duplicate of the dma-buf's fd (its
    /// own, or the block's, which a block whose import found none holds none of)
    /// ([`Metrics::over_copies_allocations`]).
    Allocations,
}

impl OverCause {
    /// Its place in the counters' arrays by cause ([`Metrics`]' pair and unkept kinds of each
    /// cause): the four [`PlaneLayoutCause`]s share [`OverCause::PlaneLayout`]'s.
    const fn index(self) -> usize {
        match self {
            OverCause::HostMemory => 0,
            OverCause::HostMemoryRestore => 1,
            OverCause::DmaBuf => 2,
            OverCause::DmaBufs => 3,
            OverCause::Dedicated => 4,
            OverCause::Surface => 5,
            OverCause::Spilled => 6,
            OverCause::Linear => 7,
            OverCause::LinearFeatures => 8,
            OverCause::ViewStorage => 9,
            OverCause::Pitch => 10,
            OverCause::RenderReach => 11,
            OverCause::Alignment => 12,
            OverCause::ImageMemory => 13,
            OverCause::PlaneLayout(_) => 14,
            OverCause::Allocations => 15,
        }
    }
}

/// The number of places in the counters' arrays by cause ([`OverCause::index`]).
const OVER_CAUSES: usize = OverCause::Allocations.index() + 1;

/// No Metal counterpart, as Metal makes no such copy: which check found the one plane of a
/// dma-buf's explicit `DRM_FORMAT_MOD_LINEAR` image, at the texture's place in the dma-buf and at
/// its `bytes_per_row`, not the texture's bytes ([`OverCause::PlaneLayout`]). Each is decided once,
/// at the texture's making.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneLayoutCause {
    /// The runtime's own bound: the plane, its place plus its height of rows at its pitch, ends
    /// past the dma-buf's import, though the texture's last row ends within it.
    PastDmaBuf,
    /// The driver refuses the plane (`VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT`).
    Refused,
    /// The driver makes the image but lays its plane (`vkGetImageSubresourceLayout` of
    /// `VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT`) at another offset or row pitch than the one
    /// asked, where Vulkan has it validate the plane layout and refuse one it does not take
    /// (`VkImageDrmFormatModifierExplicitCreateInfoEXT`).
    Moved,
    /// The driver takes and lays the plane as asked but reads its rows at another pitch, as a row
    /// of the runtime's driver-bug table says
    /// ([`DriverBug::LinearPlanePitch`](crate::floor::DriverBug::LinearPlanePitch)): on RADV, a
    /// plane whose pitch in texels times its rows is no multiple of 64 texels, nor of 256 bytes'
    /// texels where those are more. Decided once the driver has laid the plane.
    Misread,
}

/// The kinds of counted copy [`Counters::over_copy_kinds`] keeps: the first this many copied.
pub(crate) const OVER_COPY_KINDS: usize = 256;

/// No Metal counterpart, as Metal makes no such copy: a kind of texture over a buffer whose bytes
/// the device copies ([`Metrics::over_copies`]), into an image of its own and back or, in place
/// over host memory's import, once around its move home ([`OverCause::HostMemoryRestore`]), as
/// the device first copied one ([`Counters::over_copy_kinds`]): why, and the texture's pixel
/// format, size, usage and pitch in the buffer.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverCopyKind {
    /// Why the texture is copied: not in place, or restored in place
    /// ([`OverCause::HostMemoryRestore`]).
    pub cause: OverCause,
    /// The texture's pixel format.
    pub pixel_format: PixelFormat,
    /// Its width, in texels.
    pub width: u32,
    /// Its height, in texels.
    pub height: u32,
    /// Its usage, as its descriptor stated it.
    pub usage: TextureUsage,
    /// The bytes from one of its rows' start to the next's in the buffer, as the texture was made
    /// with them (`bytesPerRow`): a texture of one size at two pitches is two kinds.
    pub bytes_per_row: u64,
}

/// No Metal counterpart: a device's counters ([`Device::counters`](crate::Device::counters)).
///
/// A cheap handle that stays readable after the device is torn down, so a test can read the
/// gauges at zero once it is gone. Reads are relaxed: each value is exact once the work that
/// moves it has stopped, and close while it runs. What an encoder's commands count (its passes,
/// barriers, pushes, ring writes, dispatches without effects and synchronizes) arrives when the
/// encoder ends, all at once.
#[derive(Clone)]
pub struct Counters {
    atomics: Arc<Atomics>,
}

/// An event's value reads (`EventInner::reached`) and the completion thread's GPU waits, for the
/// tests ([`Counters::event_reads`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EventReads {
    /// Counter reads.
    pub(crate) reads: u64,
    /// Host waits with a timeout of 0 that a read above the value confirmed asked for.
    pub(crate) waits: u64,
    /// Reads whose value no wait confirmed.
    pub(crate) not_yet: u64,
    /// The completion thread's returns from its GPU wait.
    pub(crate) wakes: u64,
    /// The semaphores those waits waited on, summed, and the most of one.
    pub(crate) semaphores: u64,
    pub(crate) most_semaphores: u64,
}

/// [`EventReads`]' steps, as [`Counters::event_read`] takes them.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) mod event_step {
    pub(crate) const READ: usize = 0;
    pub(crate) const WAIT: usize = 1;
    pub(crate) const NOT_YET: usize = 2;
    pub(crate) const WAKE: usize = 3;
}

#[derive(Default)]
struct Atomics {
    /// [`Gauges::threads`]: each slot a running thread's id, 0 where none holds it.
    threads: [AtomicU64; THREADS],
    submissions: AtomicU64,
    submit_infos: AtomicU64,
    submit_call_nanos: AtomicU64,
    submit_call_max_nanos: AtomicU64,
    pipeline_creation_nanos: AtomicU64,
    pipeline_creation_max_nanos: AtomicU64,
    pipeline_cache_hits: AtomicU64,
    pipeline_cache_misses: AtomicU64,
    translation_nanos: AtomicU64,
    render_translation_nanos: AtomicU64,
    /// The render descriptors' fragment functions lowered: their count and total nanoseconds
    /// ([`Metrics::fragment_lowerings`]).
    fragment_lowerings: [AtomicU64; 2],
    submit_calls_over_100_ms: AtomicU64,
    queue_lock_wait_nanos: AtomicU64,
    queue_lock_wait_max_nanos: AtomicU64,
    /// Each [`Stage`]'s histogram, at its index, and its spans summed.
    stages: [[AtomicU64; STAGE_BUCKETS]; 4],
    stage_nanos: [AtomicU64; 4],
    scheduled_behind_nanos: AtomicU64,
    handler_steps_nanos: [AtomicU64; HANDLER_STEPS],
    handler_tail: AtomicU64,
    handler_tail_steps_nanos: [AtomicU64; HANDLER_STEPS],
    calibrations: AtomicU64,
    calibration_nanos: AtomicU64,
    completion_pairings: AtomicU64,
    event_holds: [AtomicU64; STAGE_BUCKETS],
    held_starts: AtomicU64,
    held_start_gap_nanos: AtomicU64,
    held_for_room: AtomicU64,
    passes: AtomicU64,
    pass_start_barriers: AtomicU64,
    pass_home_barriers: AtomicU64,
    blit_barriers: AtomicU64,
    dispatch_after_write_barriers: AtomicU64,
    dispatch_write_after_read_barriers: AtomicU64,
    dispatch_encoder_end_barriers: AtomicU64,
    dispatch_pass_end_barriers: AtomicU64,
    dispatch_indirect_barriers: AtomicU64,
    dispatch_unbound_barriers: AtomicU64,
    dispatch_arena_piece_barriers: AtomicU64,
    dispatch_heap_barriers: AtomicU64,
    dispatch_other_barriers: AtomicU64,
    segment_end_barriers: AtomicU64,
    upload_barriers: AtomicU64,
    submit_barriers: AtomicU64,
    other_barriers: AtomicU64,
    bytes_copied: AtomicU64,
    bytes_zeroed: AtomicU64,
    takes_from_free_ranges: AtomicU64,
    block_zero_fills: AtomicU64,
    block_zero_fill_bytes: AtomicU64,
    texture_clears: AtomicU64,
    texture_clear_bytes: AtomicU64,
    texture_clear_barriers: AtomicU64,
    managed_over_releases: AtomicU64,
    managed_over_release_copies: AtomicU64,
    cache_bytes_written: AtomicU64,
    pipelines_created: AtomicU64,
    pipelines_linked: AtomicU64,
    libraries_made: AtomicU64,
    first_use_waits: AtomicU64,
    first_use_wait_nanos: AtomicU64,
    first_use_wait_max_nanos: AtomicU64,
    /// Each [`FirstUse`] site's waits, at its index: their count, total and longest nanoseconds.
    first_use_sites: [[AtomicU64; 3]; FIRST_USE_SITES],
    /// The makes ahead of a dispatch: their count and total nanoseconds.
    made_ahead: [AtomicU64; 2],
    /// The words twins made: their count and total nanoseconds.
    word_pipelines_made: [AtomicU64; 2],
    /// The pipelines `finish_pipeline` calls made: their count and total nanoseconds.
    finished: [AtomicU64; 2],
    /// Each [`LibraryPart`]'s makes, at its index: their count, total and longest nanoseconds, and
    /// the makes that found it made.
    library_makes: [[AtomicU64; 4]; LIBRARIES],
    /// The links' total and longest nanoseconds ([`Metrics::pipeline_link_nanos`]).
    link_times: [AtomicU64; 2],
    /// The render contents' makes: their count, total and longest nanoseconds
    /// ([`Metrics::render_content_makes`]).
    content_makes: [AtomicU64; 3],
    /// [`Metrics::failed_finishes`].
    failed_finishes: AtomicU64,
    /// [`Counters::variant_makes`].
    variant_makes: Mutex<VariantMakes>,
    /// [`Counters::slow_pipelines`].
    slow_pipelines: SlowPipelines,
    blocks_made: AtomicU64,
    block_bytes_made: AtomicU64,
    consumer_allocations: AtomicU64,
    consumer_allocation_nanos: AtomicU64,
    consumer_allocation_max_nanos: AtomicU64,
    maker_allocation_nanos: AtomicU64,
    /// Each [`Site`]'s allocations, at its index: their count, their bytes and the longest's
    /// nanoseconds; then its takes that landed in an allocation made ahead, their count and bytes.
    sites: [[AtomicU64; 5]; SITES],
    /// Each [`Site`]'s longest allocation, at its index, set whole by the call that passes it.
    site_longest: [Mutex<Longest>; SITES],
    maker_waits: AtomicU64,
    maker_wait_max_nanos: AtomicU64,
    maker_memory_calls: AtomicU64,
    maker_yields: AtomicU64,
    maker_yield_nanos: AtomicU64,
    unfreed_bytes_max: AtomicU64,
    dispatches_without_effects: AtomicU64,
    private_arena_dispatches: AtomicU64,
    emulated_simdgroup_dispatches: AtomicU64,
    partial_variant_whole_grids: AtomicU64,
    partial_variant_ragged_grids: AtomicU64,
    translations_at_encode: AtomicU64,
    translation_at_encode_nanos: AtomicU64,
    translation_at_encode_max_nanos: AtomicU64,
    extended_view_dispatches: AtomicU64,
    level_field_commands: AtomicU64,
    private_arena_pieces: AtomicU64,
    private_arena_blocks: AtomicU64,
    shared_long_reuses: AtomicU64,
    private_long_reuses: AtomicU64,
    allocations_mapped: AtomicU64,
    allocations_mapped_on_takes: AtomicU64,
    allocation_map_refusals: AtomicU64,
    translations: AtomicU64,
    translations_loaded: AtomicU64,
    render_records_read: AtomicU64,
    render_records_stale: AtomicU64,
    word_contents: AtomicU64,
    heap_word_runs: AtomicU64,
    tested_word_runs: AtomicU64,
    depth_range_twins: AtomicU64,
    viewport_twins: AtomicU64,
    pulled_twins: AtomicU64,
    creations_before_seed: AtomicU64,
    pipeline_cache_looks_skipped: AtomicU64,
    pipeline_cache_lock_waits: AtomicU64,
    pipeline_cache_lock_wait_nanos: AtomicU64,
    pipeline_cache_lock_wait_max_nanos: AtomicU64,
    cache_lookup_nanos: AtomicU64,
    cache_lookup_max_nanos: AtomicU64,
    cache_writes_dropped: AtomicU64,
    pipeline_caches_replaced: AtomicU64,
    kernel_makes_dropped: AtomicU64,
    pipeline_cache_writes_skipped: AtomicU64,
    ring_writes: AtomicU64,
    pushes: AtomicU64,
    pushes_held: AtomicU64,
    bound_dispatches: AtomicU64,
    address_dispatches: AtomicU64,
    buffer_sets_written: AtomicU64,
    buffer_sets_held: AtomicU64,
    upload_waits: AtomicU64,
    staging_sleeps: AtomicU64,
    synchronizations: AtomicU64,
    commit_lock_wait_nanos: AtomicU64,
    commit_lock_wait_max_nanos: AtomicU64,
    longest_unsubmitted_nanos: AtomicU64,
    /// The longest wait from a commit to its scheduling ([`Counters::unsubmitted_for`]): its
    /// nanoseconds, the host time of its commit, and its cause.
    longest_unsubmitted: Mutex<(u64, u64, UnsubmittedCause)>,
    over_copies: AtomicU64,
    over_copy_bytes: AtomicU64,
    over_copies_imported: AtomicU64,
    over_copy_bytes_imported: AtomicU64,
    over_copy_bytes_private: AtomicU64,
    over_copy_bytes_shared: AtomicU64,
    /// Each [`OverCause`]'s over-copies, at its index: their count and bytes.
    over_by_cause: [[AtomicU64; 2]; OVER_CAUSES],
    /// The first [`OVER_COPY_KINDS`] kinds copied, in that order ([`Counters::over_copy_kinds`]).
    over_kinds: Mutex<Vec<OverCopyKind>>,
    /// Each live image of a texture over a buffer in an image of its own, with its copies so far
    /// ([`Counters::copied_over_made`], [`Counters::copied_over_gone`]): one entry for each such
    /// image the device holds.
    copied_over_images: Mutex<HashMap<vk::Image, u64>>,
    /// Each [`OverCause`]'s copies of a kind not kept, at its index; their sum is
    /// [`Metrics::over_copies_unkept_kind`].
    over_unkept_by_cause: [AtomicU64; OVER_CAUSES],
    attachment_read_copies: AtomicU64,
    attachment_read_copy_bytes: AtomicU64,
    attachment_read_copy_bytes_own_pixel: AtomicU64,
    attachment_read_copy_bytes_whole_texture: AtomicU64,
    attachment_read_copy_bytes_first_in_pass: AtomicU64,
    attachment_read_copy_bytes_after_barrier: AtomicU64,
    attachment_read_copy_bytes_beyond_held: AtomicU64,
    resolve_copies: AtomicU64,
    resolve_copy_bytes: AtomicU64,
    plane_copies_in: AtomicU64,
    plane_copy_in_bytes: AtomicU64,
    plane_copies_out: AtomicU64,
    plane_copy_out_bytes: AtomicU64,
    attachment_loop_reads: AtomicU64,
    attachment_in_place_reads: AtomicU64,
    colorless_attachment_reads: AtomicU64,
    in_pass_barriers: AtomicU64,
    unslotted_attachment_reads: AtomicU64,
    unread_texture_declarations: AtomicU64,
    allocations_freed: AtomicU64,
    submissions_during_frees: AtomicU64,
    submit_call_nanos_during_frees: AtomicU64,
    shared_remade_after_frees: AtomicU64,
    private_remade_after_frees: AtomicU64,
    idle_frees_by_age: [AtomicU64; FREE_AGES_MS.len() + 1],
    idle_frees_by_cause: [AtomicU64; 5],
    idle_reuses_by_age: [AtomicU64; REUSE_AGES_MS.len() + 1],
    private_makes_by_len: [[AtomicU64; 2]; MAKE_LENS_MIB.len() + 2],
    managed_bytes_captured: AtomicU64,
    over_copies_captured: AtomicU64,
    over_copies_draw_rows: AtomicU64,
    held_releases: AtomicU64,
    held_release_bytes: AtomicU64,
    held_release_starts: AtomicU64,
    untimed_command_buffers: AtomicU64,
    sampler_element_writes: AtomicU64,
    stamps_not_available: AtomicU64,
    runtime_command_buffers: AtomicU64,
    waits_behind_counter: AtomicU64,
    external_acquires: AtomicU64,
    external_releases: AtomicU64,
    d3d11_plane_submissions: AtomicU64,
    d3d11_plane_parts: AtomicU64,
    surfaces_in_place: AtomicU64,
    surfaces_copied: AtomicU64,
    textures_in_place_over_imports: AtomicU64,
    chroma_contents: AtomicU64,
    chroma_launches: AtomicU64,
    two_plane_contents: AtomicU64,
    two_plane_launches: AtomicU64,
    extended_contents: AtomicU64,
    extended_content_nanos: AtomicU64,
    rows_contents: AtomicU64,
    rows_contents_unrun: AtomicU64,
    rows_dispatches: AtomicU64,
    rows_content_nanos: AtomicU64,
    rows_content_max_nanos: AtomicU64,
    exported_blocks_addressed: AtomicU64,
    surface_waits: AtomicU64,
    surface_wait_nanos: AtomicU64,
    surface_wait_max_nanos: AtomicU64,
    surface_wait_submissions: AtomicU64,
    surface_release_waits: AtomicU64,
    surface_release_merges: AtomicU64,
    restoring_makes: AtomicU64,
    restoring_make_drain_nanos: AtomicU64,
    restoring_make_wait_nanos: AtomicU64,
    restoring_make_wait_submissions: AtomicU64,
    restoring_makes_shared: AtomicU64,
    restoring_make_shared_wait_nanos: AtomicU64,
    sparse_binds: AtomicU64,
    sparse_bind_reads: AtomicU64,
    import_settles: AtomicU64,
    imports_held: AtomicU64,
    imports_held_max: AtomicU64,
    imports_held_bytes_max: AtomicU64,
    sparse_bind_pending_max_nanos: AtomicU64,
    resolves: AtomicU64,
    preprocess_regions_remade: AtomicU64,
    stage_fills: AtomicU64,
    stage_fills_unwritten: AtomicU64,
    pipelines_from_stage_fills: AtomicU64,
    render_makes_past_kernel_bound: AtomicU64,
    render_weight_past_kernel_bound_max: AtomicU64,
    visibility_queries_split: AtomicU64,
    visibility_results_summed: AtomicU64,
    overlapping_copies_refused: AtomicU64,
    heap_moves: AtomicU64,
    stencil_bit_draws: AtomicU64,
    sample_copies: AtomicU64,
    sample_interpolating_states: AtomicU64,
    rendering_interrupts: AtomicU64,
    mesh_threadgroups_past_device: AtomicU64,
    mesh_draws_launched: AtomicU64,
    mesh_object_grids_whole: AtomicU64,
    mesh_object_grids_in_pieces: AtomicU64,
    indirect_executions: AtomicU64,
    indirect_execution_commands: AtomicU64,
    indirect_state_runs: AtomicU64,
    indirect_record_draws: AtomicU64,
    submit_retries: AtomicU64,
    command_buffers_out_of_memory: AtomicU64,
    allocation_retries: AtomicU64,
    allocation_retries_made: AtomicU64,
    record_retries: AtomicU64,
    renderings_before_first_draw: AtomicU64,
    repeated_state_sets: AtomicU64,
    over_copies_before_clears: AtomicU64,
    over_copy_bytes_before_clears: AtomicU64,
    renderings_not_begun: AtomicU64,
    ycbcr_load_draws: AtomicU64,
    ycbcr_store_draws: AtomicU64,
    ycbcr_store_dispatches: AtomicU64,
    ycbcr_unstored_textures: AtomicU64,
    home_moves: AtomicU64,
    content_lookups_at_encode: AtomicU64,
    over_copy_batches: AtomicU64,
    textures_copied_over_made: AtomicU64,
    textures_copied_over_gone_at_most_once: AtomicU64,
    textures_copied_over_gone_2_to_10: AtomicU64,
    textures_copied_over_gone_over_10: AtomicU64,
    tiled_fills: AtomicU64,
    tiled_fill_bytes: AtomicU64,
    /// Each [`Part`]'s calls, at its index: their count, bytes, total and longest nanoseconds,
    /// and those over each of [`OVER_NANOS`].
    parts: [[AtomicU64; 7]; PARTS],
    /// Each [`Part`]'s longest call, at its index, set whole by the call that passes it.
    longest: [Mutex<Longest>; PARTS],
    handles_out: AtomicU64,
    buffers: AtomicU64,
    textures: AtomicU64,
    samplers: AtomicU64,
    lod_clamp_variants: AtomicU64,
    level_elements: AtomicU64,
    pipelines: AtomicU64,
    kernels: AtomicU64,
    kernel_variants: AtomicU64,
    word_pipelines: AtomicU64,
    libraries: AtomicU64,
    word_texture_buffers: AtomicU64,
    rows_views: AtomicU64,
    chroma_textures: AtomicU64,
    two_plane_textures: AtomicU64,
    xr_srgb_textures: AtomicU64,
    coded_textures: AtomicU64,
    managed_overs: AtomicU64,
    early_states: AtomicU64,
    r10_x6_textures: AtomicU64,
    rg10_x12_textures: AtomicU64,
    kernel_entries: AtomicU64,
    texture_facts: AtomicU64,
    render_contents: AtomicU64,
    attachment_views: AtomicU64,
    command_buffers: AtomicU64,
    descriptor_slots: AtomicU64,
    blocks: AtomicU64,
    allocations_in_use: AtomicU64,
    ring_blocks: AtomicU64,
    events: AtomicU64,
    device_samplers: AtomicU64,
    spilled_bytes: AtomicU64,
    managed_spilled_bytes: AtomicU64,
    host_bytes: AtomicU64,
    shared_allocation_bytes: AtomicU64,
    private_allocation_bytes: AtomicU64,
    shared_idle_bytes: AtomicU64,
    private_idle_bytes: AtomicU64,
    /// When the oldest idle Shared allocation the idle rule weighs became idle, in nanoseconds of
    /// [`host_time`](crate::host_time); 0 where none is.
    shared_idle_since: AtomicU64,
    /// As [`shared_idle_since`](Self::shared_idle_since), of Private allocations.
    private_idle_since: AtomicU64,
    /// The bytes of the Shared reserve's allocations ([`Gauges::shared_reserve_bytes`]).
    shared_reserve_bytes: AtomicU64,
    /// As [`shared_reserve_bytes`](Self::shared_reserve_bytes), of Private allocations.
    private_reserve_bytes: AtomicU64,
    /// The bytes of the Shared long allocations a later take holds
    /// ([`Gauges::shared_long_reused_bytes`]).
    shared_long_reused_bytes: AtomicU64,
    /// As [`shared_long_reused_bytes`](Self::shared_long_reused_bytes), of Private allocations.
    private_long_reused_bytes: AtomicU64,
    staging_bytes: AtomicU64,
    stage_entries: AtomicU64,
    stage_entry_bytes: AtomicU64,
    pipeline_cache_bytes: AtomicU64,
    shadows: AtomicU64,
    shadow_bytes: AtomicU64,
    resolve_images: AtomicU64,
    resolve_image_bytes: AtomicU64,
    render_passes: AtomicU64,
    framebuffers: AtomicU64,
    plane_stand_ins: AtomicU64,
    plane_stand_in_bytes: AtomicU64,
    ycbcr_float_images: AtomicU64,
    ycbcr_float_image_bytes: AtomicU64,
    textures_copied_over: AtomicU64,
    recorder_command_buffers: AtomicU64,
    idle_recorder_command_buffers: AtomicU64,
    timestamp_pools: AtomicU64,
    occlusion_pools: AtomicU64,
    buffer_set_pools: AtomicU64,
    input_set_pools: AtomicU64,
    second_plane_sets: AtomicU64,
    imports: AtomicU64,
    exports: AtomicU64,
    surface_imports: AtomicU64,
    surface_buffers: AtomicU64,
    over_imports: AtomicU64,
    texture_block_bytes: AtomicU64,
    texture_block_held_bytes: AtomicU64,
    texture_block_sparse_bytes: AtomicU64,
    texture_block_sparse_blocks: AtomicU64,
    private_take_held_bytes: AtomicU64,
    private_take_bytes: AtomicU64,
    private_take_sparse_bytes: AtomicU64,
    private_take_sparse_allocations: AtomicU64,
    private_units: AtomicU64,
    private_unit_used_bytes: AtomicU64,
    texture_own_bytes: AtomicU64,
    shared_buffer_bytes: AtomicU64,
    private_buffer_bytes: AtomicU64,
    shared_placed_bytes: AtomicU64,
    private_placed_bytes: AtomicU64,
    import_bytes: AtomicU64,
    export_bytes: AtomicU64,
    surface_import_bytes: AtomicU64,
    releases_waiting: AtomicU64,
    managed_overs_released: AtomicU64,
    unfreed_bytes: AtomicU64,
    frees_in_flight: AtomicU64,
    unsubmitted_command_buffers: AtomicU64,
    releases_behind_unsubmitted: AtomicU64,
    indirect_command_buffers: AtomicU64,
    preprocess_used_bytes: AtomicU64,
    preprocess_idle_bytes: AtomicU64,
    /// Shared memory's flushes and invalidates (`crate::coherence`), after every other counter,
    /// so a device that makes none keeps each of those at its place.
    shared_flushes: AtomicU64,
    shared_flushed_bytes: AtomicU64,
    shared_invalidates: AtomicU64,
    shared_invalidated_bytes: AtomicU64,
    shared_coherence_failures: AtomicU64,
    shared_reach_flushed_bytes: AtomicU64,
    shared_retire_flushed_bytes: AtomicU64,
    shared_event_flushed_bytes: AtomicU64,
    shared_staging_flushed_bytes: AtomicU64,
    shared_flush_nanos: AtomicU64,
    shared_invalidate_nanos: AtomicU64,
    /// Segment ends whose barrier reaches the host, for the tests.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    host_reaches: AtomicU64,
    /// An event's value reads (`EventInner::reached`), for the tests: its counter reads, the host
    /// waits they made, the waits that did not confirm a value read ("not yet"), and the completion
    /// thread's returns from its GPU wait; then the semaphores of those waits, summed, and the
    /// most of one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    event_reads: [AtomicU64; 6],
    /// Barriers that ended a blit of an image, and the global memory barriers they held, for the
    /// tests.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    closings: [AtomicU64; 2],
    /// Writes of heap buffers behind a barrier that `crate::alias::takes_over` widened, for the
    /// tests.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    takeovers: AtomicU64,
    /// Reads of the pipeline cache's data for a blob write, for the tests.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    cache_data_reads: AtomicU64,
    /// Dispatches and draws that ran a words twin, for the tests.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    twin_runs: AtomicU64,
}

/// [`Atomics::copied_over_images`], locked.
fn lock_images(a: &Atomics) -> MutexGuard<'_, HashMap<vk::Image, u64>> {
    (a.copied_over_images.lock()).unwrap_or_else(PoisonError::into_inner)
}

impl Counters {
    /// Counters at zero, for a new device.
    pub(crate) fn new() -> Counters {
        Counters {
            atomics: Arc::default(),
        }
    }

    /// Counts one more of `metric`.
    pub(crate) fn count(&self, metric: Metric) {
        self.metric(metric).fetch_add(1, Relaxed);
    }

    /// Counts `n` more of `metric`.
    pub(crate) fn count_by(&self, metric: Metric, n: u64) {
        self.metric(metric).fetch_add(n, Relaxed);
    }

    /// Adds what `tally` counted, and leaves it at zero: one atomic add for each metric it
    /// counted, and none where it counted nothing.
    pub(crate) fn add(&self, tally: &mut Tally) {
        for (word, counted) in tally.counted.iter_mut().enumerate() {
            while *counted != 0 {
                let at = 64 * word + counted.trailing_zeros() as usize;
                *counted &= *counted - 1;
                let count = tally.counts[at];
                tally.counts[at] = 0;
                self.metric(METRIC_ORDER[at]).fetch_add(count, Relaxed);
            }
        }
    }

    /// The atomic of `metric`.
    fn metric(&self, metric: Metric) -> &AtomicU64 {
        let a = &self.atomics;
        match metric {
            Metric::Submissions => &a.submissions,
            Metric::Passes => &a.passes,
            Metric::PassStartBarriers => &a.pass_start_barriers,
            Metric::PassHomeBarriers => &a.pass_home_barriers,
            Metric::BlitBarriers => &a.blit_barriers,
            Metric::DispatchAfterWriteBarriers => &a.dispatch_after_write_barriers,
            Metric::DispatchWriteAfterReadBarriers => &a.dispatch_write_after_read_barriers,
            Metric::DispatchEncoderEndBarriers => &a.dispatch_encoder_end_barriers,
            Metric::DispatchPassEndBarriers => &a.dispatch_pass_end_barriers,
            Metric::DispatchIndirectBarriers => &a.dispatch_indirect_barriers,
            Metric::DispatchUnboundBarriers => &a.dispatch_unbound_barriers,
            Metric::DispatchArenaPieceBarriers => &a.dispatch_arena_piece_barriers,
            Metric::DispatchHeapBarriers => &a.dispatch_heap_barriers,
            Metric::DispatchOtherBarriers => &a.dispatch_other_barriers,
            Metric::SegmentEndBarriers => &a.segment_end_barriers,
            Metric::UploadBarriers => &a.upload_barriers,
            Metric::SubmitBarriers => &a.submit_barriers,
            Metric::OtherBarriers => &a.other_barriers,
            Metric::PipelinesCreated => &a.pipelines_created,
            Metric::PipelinesLinked => &a.pipelines_linked,
            Metric::LibrariesMade => &a.libraries_made,
            Metric::BlocksMade => &a.blocks_made,
            Metric::DispatchesWithoutEffects => &a.dispatches_without_effects,
            Metric::PrivateArenaDispatches => &a.private_arena_dispatches,
            Metric::EmulatedSimdgroupDispatches => &a.emulated_simdgroup_dispatches,
            Metric::PartialVariantWholeGrids => &a.partial_variant_whole_grids,
            Metric::PartialVariantRaggedGrids => &a.partial_variant_ragged_grids,
            Metric::ExtendedViewDispatches => &a.extended_view_dispatches,
            Metric::LevelFieldCommands => &a.level_field_commands,
            Metric::PrivateArenaPieces => &a.private_arena_pieces,
            Metric::PrivateArenaBlocks => &a.private_arena_blocks,
            Metric::Translations => &a.translations,
            Metric::TranslationsLoaded => &a.translations_loaded,
            Metric::RenderRecordsRead => &a.render_records_read,
            Metric::RenderRecordsStale => &a.render_records_stale,
            Metric::WordContents => &a.word_contents,
            Metric::HeapWordRuns => &a.heap_word_runs,
            Metric::TestedWordRuns => &a.tested_word_runs,
            Metric::DepthRangeTwins => &a.depth_range_twins,
            Metric::ViewportTwins => &a.viewport_twins,
            Metric::PulledTwins => &a.pulled_twins,
            Metric::CreationsBeforeSeed => &a.creations_before_seed,
            Metric::CacheWritesDropped => &a.cache_writes_dropped,
            Metric::PipelineCachesReplaced => &a.pipeline_caches_replaced,
            Metric::KernelMakesDropped => &a.kernel_makes_dropped,
            Metric::PipelineCacheWritesSkipped => &a.pipeline_cache_writes_skipped,
            Metric::RingWrites => &a.ring_writes,
            Metric::Pushes => &a.pushes,
            Metric::PushesHeld => &a.pushes_held,
            Metric::BoundDispatches => &a.bound_dispatches,
            Metric::AddressDispatches => &a.address_dispatches,
            Metric::BufferSetsWritten => &a.buffer_sets_written,
            Metric::BufferSetsHeld => &a.buffer_sets_held,
            Metric::UploadWaits => &a.upload_waits,
            Metric::StagingSleeps => &a.staging_sleeps,
            Metric::Synchronizations => &a.synchronizations,
            Metric::AllocationsFreed => &a.allocations_freed,
            Metric::SubmissionsDuringFrees => &a.submissions_during_frees,
            Metric::UntimedCommandBuffers => &a.untimed_command_buffers,
            Metric::SamplerElementWrites => &a.sampler_element_writes,
            Metric::StampsNotAvailable => &a.stamps_not_available,
            Metric::CompletionPairings => &a.completion_pairings,
            Metric::WaitsBehindCounter => &a.waits_behind_counter,
            Metric::ExternalAcquires => &a.external_acquires,
            Metric::ExternalReleases => &a.external_releases,
            Metric::D3d11PlaneSubmissions => &a.d3d11_plane_submissions,
            Metric::D3d11PlaneParts => &a.d3d11_plane_parts,
            Metric::SurfacesInPlace => &a.surfaces_in_place,
            Metric::SurfacesCopied => &a.surfaces_copied,
            Metric::SurfaceReleaseWaits => &a.surface_release_waits,
            Metric::SurfaceReleaseMerges => &a.surface_release_merges,
            Metric::TexturesInPlaceOverImports => &a.textures_in_place_over_imports,
            Metric::ChromaContents => &a.chroma_contents,
            Metric::ChromaLaunches => &a.chroma_launches,
            Metric::TwoPlaneContents => &a.two_plane_contents,
            Metric::TwoPlaneLaunches => &a.two_plane_launches,
            Metric::RowsContents => &a.rows_contents,
            Metric::RowsContentsUnrun => &a.rows_contents_unrun,
            Metric::RowsDispatches => &a.rows_dispatches,
            Metric::ExportedBlocksAddressed => &a.exported_blocks_addressed,
            Metric::TextureClearBarriers => &a.texture_clear_barriers,
            Metric::ManagedOverReleases => &a.managed_over_releases,
            Metric::ManagedOverReleaseCopies => &a.managed_over_release_copies,
            Metric::AttachmentLoopReads => &a.attachment_loop_reads,
            Metric::AttachmentInPlaceReads => &a.attachment_in_place_reads,
            Metric::ColorlessAttachmentReads => &a.colorless_attachment_reads,
            Metric::InPassBarriers => &a.in_pass_barriers,
            Metric::UnslottedAttachmentReads => &a.unslotted_attachment_reads,
            Metric::UnreadTextureDeclarations => &a.unread_texture_declarations,
            Metric::SparseBinds => &a.sparse_binds,
            Metric::SparseBindReads => &a.sparse_bind_reads,
            Metric::ImportSettles => &a.import_settles,
            Metric::ImportsHeld => &a.imports_held,
            Metric::Resolves => &a.resolves,
            Metric::PreprocessRegionsRemade => &a.preprocess_regions_remade,
            Metric::StageFills => &a.stage_fills,
            Metric::StageFillsUnwritten => &a.stage_fills_unwritten,
            Metric::PipelinesFromStageFills => &a.pipelines_from_stage_fills,
            Metric::VisibilityQueriesSplit => &a.visibility_queries_split,
            Metric::VisibilityResultsSummed => &a.visibility_results_summed,
            Metric::OverlappingCopiesRefused => &a.overlapping_copies_refused,
            Metric::HeapMoves => &a.heap_moves,
            Metric::StencilBitDraws => &a.stencil_bit_draws,
            Metric::SampleCopies => &a.sample_copies,
            Metric::SampleInterpolatingStates => &a.sample_interpolating_states,
            Metric::RenderingInterrupts => &a.rendering_interrupts,
            Metric::MeshThreadgroupsPastDevice => &a.mesh_threadgroups_past_device,
            Metric::MeshDrawsLaunched => &a.mesh_draws_launched,
            Metric::MeshObjectGridsWhole => &a.mesh_object_grids_whole,
            Metric::MeshObjectGridsInPieces => &a.mesh_object_grids_in_pieces,
            Metric::IndirectExecutions => &a.indirect_executions,
            Metric::IndirectExecutionCommands => &a.indirect_execution_commands,
            Metric::IndirectStateRuns => &a.indirect_state_runs,
            Metric::IndirectRecordDraws => &a.indirect_record_draws,
            Metric::SubmitRetries => &a.submit_retries,
            Metric::CommandBuffersOutOfMemory => &a.command_buffers_out_of_memory,
            Metric::AllocationRetries => &a.allocation_retries,
            Metric::AllocationRetriesMade => &a.allocation_retries_made,
            Metric::RecordRetries => &a.record_retries,
            Metric::RenderingsBeforeFirstDraw => &a.renderings_before_first_draw,
            Metric::RepeatedStateSets => &a.repeated_state_sets,
            Metric::OverCopiesBeforeClears => &a.over_copies_before_clears,
            Metric::OverCopyBytesBeforeClears => &a.over_copy_bytes_before_clears,
            Metric::RenderingsNotBegun => &a.renderings_not_begun,
            Metric::YCbCrLoadDraws => &a.ycbcr_load_draws,
            Metric::YCbCrStoreDraws => &a.ycbcr_store_draws,
            Metric::YCbCrStoreDispatches => &a.ycbcr_store_dispatches,
            Metric::YCbCrUnstoredTextures => &a.ycbcr_unstored_textures,
            Metric::HomeMoves => &a.home_moves,
            Metric::ContentLookupsAtEncode => &a.content_lookups_at_encode,
            Metric::OverCopyBatches => &a.over_copy_batches,
            Metric::TexturesCopiedOverMade => &a.textures_copied_over_made,
            Metric::TexturesCopiedOverGoneAtMostOnce => &a.textures_copied_over_gone_at_most_once,
            Metric::TexturesCopiedOverGone2To10 => &a.textures_copied_over_gone_2_to_10,
            Metric::TexturesCopiedOverGoneOver10 => &a.textures_copied_over_gone_over_10,
        }
    }

    /// One more render pipeline translated whose heaviest stage, of entry weight `weight`, is past
    /// the kernels' stage bound.
    pub(crate) fn render_past_kernel_bound(&self, weight: u64) {
        let a = &self.atomics;
        a.render_makes_past_kernel_bound.fetch_add(1, Relaxed);
        a.render_weight_past_kernel_bound_max
            .fetch_max(weight, Relaxed);
    }

    /// One more first-use wait at `site`: an encoding call that made the `VkPipeline` it needed,
    /// for `nanos` nanoseconds, in the total and in its site's.
    pub(crate) fn first_use_wait(&self, site: FirstUse, nanos: u64) {
        let a = &self.atomics;
        a.first_use_waits.fetch_add(1, Relaxed);
        a.first_use_wait_nanos.fetch_add(nanos, Relaxed);
        a.first_use_wait_max_nanos.fetch_max(nanos, Relaxed);
        let [count, total, longest] = &a.first_use_sites[site as usize];
        count.fetch_add(1, Relaxed);
        total.fetch_add(nanos, Relaxed);
        longest.fetch_max(nanos, Relaxed);
    }

    /// One more make of a kernel's pipeline on a
    /// [`prepare_dispatch`](crate::ComputePipelineState::prepare_dispatch) call's thread, for
    /// `nanos` nanoseconds ([`Metrics::made_ahead_variants`]).
    pub(crate) fn made_ahead(&self, nanos: u64) {
        let [count, total] = &self.atomics.made_ahead;
        count.fetch_add(1, Relaxed);
        total.fetch_add(nanos, Relaxed);
    }

    /// One more words twin made, for `nanos` nanoseconds of its make
    /// ([`Metrics::word_pipelines_created`]).
    pub(crate) fn word_pipeline(&self, nanos: u64) {
        let [count, total] = &self.atomics.word_pipelines_made;
        count.fetch_add(1, Relaxed);
        total.fetch_add(nanos, Relaxed);
    }

    /// One more pipeline a `finish_pipeline` call made, for `nanos` nanoseconds
    /// ([`Metrics::finished_pipelines`]).
    pub(crate) fn finished(&self, nanos: u64) {
        let [count, total] = &self.atomics.finished;
        count.fetch_add(1, Relaxed);
        total.fetch_add(nanos, Relaxed);
    }

    /// One more `finish_pipeline` call whose make failed ([`Metrics::failed_finishes`]).
    pub(crate) fn finish_failed(&self) {
        self.atomics.failed_finishes.fetch_add(1, Relaxed);
    }

    /// One more graphics pipeline library of `part` made, in `nanos` nanoseconds
    /// ([`Metrics::front_libraries_made`], [`Metrics::back_libraries_made`]).
    pub(crate) fn library_made(&self, part: LibraryPart, nanos: u64) {
        let [made, total, longest, _] = &self.atomics.library_makes[part as usize];
        made.fetch_add(1, Relaxed);
        total.fetch_add(nanos, Relaxed);
        longest.fetch_max(nanos, Relaxed);
    }

    /// One more `VkPipeline` make that found its library of `part` made
    /// ([`Metrics::front_libraries_found`], [`Metrics::back_libraries_found`]).
    pub(crate) fn library_found(&self, part: LibraryPart) {
        let [.., found] = &self.atomics.library_makes[part as usize];
        found.fetch_add(1, Relaxed);
    }

    /// One more link's time, `nanos` nanoseconds ([`Metrics::pipeline_link_nanos`]); the link
    /// itself counts in [`Metrics::pipelines_linked`].
    pub(crate) fn link(&self, nanos: u64) {
        let [total, longest] = &self.atomics.link_times;
        total.fetch_add(nanos, Relaxed);
        longest.fetch_max(nanos, Relaxed);
    }

    /// One more render content's make, of `nanos` nanoseconds ([`Metrics::render_content_makes`]).
    pub(crate) fn render_content_made(&self, nanos: u64) {
        let [made, total, longest] = &self.atomics.content_makes;
        made.fetch_add(1, Relaxed);
        total.fetch_add(nanos, Relaxed);
        longest.fetch_max(nanos, Relaxed);
    }

    /// One more ended variant make, `make` of its number: kept, and the oldest kept dropped past
    /// [`VARIANT_MAKES`].
    pub(crate) fn variant_made(&self, make: impl FnOnce(u64) -> VariantMake) {
        let mut makes = (self.atomics.variant_makes.lock()).unwrap_or_else(PoisonError::into_inner);
        if makes.kept.len() == VARIANT_MAKES {
            makes.kept.pop_front();
        }
        let number = makes.next;
        makes.next += 1;
        makes.kept.push_back(make(number));
    }

    /// The driver begins a call that makes one pipeline, which
    /// [`pipeline_creation`](Self::pipeline_creation) ends: the number it was already running.
    pub(crate) fn pipeline_creation_begins(&self) -> u32 {
        let slow = &self.atomics.slow_pipelines;
        slow.in_flight.fetch_add(1, Relaxed)
    }

    /// A draw or a dispatch waited from `began` until `ended` for a pipeline of the content of
    /// `origin`: the kept rows of its calls in that time hold how much of the wait each was
    /// ([`SlowPipeline::first_use_wait_nanos`]).
    pub(crate) fn pipeline_waited(&self, origin: &Origin, began: u64, ended: u64) {
        let slow = &self.atomics.slow_pipelines;
        let mut rows = (slow.rows.lock()).unwrap_or_else(PoisonError::into_inner);
        for row in rows.iter_mut() {
            if (row.functions, row.content_nanos) == (origin.functions, origin.nanos) {
                let end = ended.min(row.began + row.driver_nanos);
                let waited = end.saturating_sub(began.max(row.began));
                row.first_use_wait_nanos = row.first_use_wait_nanos.max(waited);
            }
        }
    }

    /// No Metal counterpart: the slowest driver calls that made a pipeline since the device was
    /// made, at most 8, the slowest first; of two of one length the earlier to end is first. One
    /// row is one call, and the time of a stage helper process is in none ([`SlowPipeline`]).
    /// [`Metrics::pipeline_creation_max_nanos`] is the first row's time.
    pub fn slow_pipelines(&self) -> Vec<SlowPipeline> {
        let slow = &self.atomics.slow_pipelines;
        (slow.rows.lock())
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// No Metal counterpart: the kept variant makes numbered `from` or later, oldest first. The
    /// device keeps the last 256 to end, so a reader that passes one past the last number it read
    /// gets each make once, and a number missing at the front was dropped before the read.
    pub fn variant_makes(&self, from: u64) -> Vec<VariantMake> {
        let makes = (self.atomics.variant_makes.lock()).unwrap_or_else(PoisonError::into_inner);
        (makes.kept.iter())
            .filter(|make| make.number >= from)
            .copied()
            .collect()
    }

    /// One more surface wait ([`Metrics::surface_waits`]): `nanos` nanoseconds, for `submissions`
    /// of the runtime's submissions.
    pub(crate) fn surface_wait(&self, nanos: u64, submissions: u64) {
        let a = &self.atomics;
        a.surface_waits.fetch_add(1, Relaxed);
        a.surface_wait_nanos.fetch_add(nanos, Relaxed);
        a.surface_wait_max_nanos.fetch_max(nanos, Relaxed);
        a.surface_wait_submissions.fetch_add(submissions, Relaxed);
    }

    /// One more restoring make ([`Metrics::restoring_makes`]): `drained` nanoseconds waiting for
    /// the GPU work already submitted (0 without a fence), then `waited` waiting for its restore,
    /// for `submissions` of the runtime's submissions; `shared` where its restore went ahead of a
    /// group's command buffers with uploads that use memory another API shares.
    pub(crate) fn restoring_make(&self, drained: u64, waited: u64, submissions: u64, shared: bool) {
        let a = &self.atomics;
        a.restoring_makes.fetch_add(1, Relaxed);
        a.restoring_make_drain_nanos.fetch_add(drained, Relaxed);
        a.restoring_make_wait_nanos.fetch_add(waited, Relaxed);
        a.restoring_make_wait_submissions
            .fetch_add(submissions, Relaxed);
        if shared {
            a.restoring_makes_shared.fetch_add(1, Relaxed);
            a.restoring_make_shared_wait_nanos
                .fetch_add(waited, Relaxed);
        }
    }

    /// A commit that waited `nanos` nanoseconds to take the submission lock
    /// ([`Metrics::commit_lock_wait_nanos`]).
    pub(crate) fn commit_lock_wait(&self, nanos: u64) {
        let a = &self.atomics;
        a.commit_lock_wait_nanos.fetch_add(nanos, Relaxed);
        a.commit_lock_wait_max_nanos.fetch_max(nanos, Relaxed);
    }

    /// A command buffer committed at the host time `committed` and not yet scheduled at `now`, or
    /// scheduled then ([`Metrics::longest_unsubmitted_nanos`]), for what `cause` answers, asked
    /// only where the wait is the longest so far.
    pub(crate) fn unsubmitted_for(
        &self,
        committed: u64,
        now: u64,
        cause: impl FnOnce() -> UnsubmittedCause,
    ) {
        let nanos = now.saturating_sub(committed);
        let a = &self.atomics;
        // As a part's longest call ([`Counters::timed`]): only a wait past the longest so far
        // takes the lock, and the record keeps the longer of two that pass it at once.
        if nanos > a.longest_unsubmitted_nanos.fetch_max(nanos, Relaxed) {
            let mut record = (a.longest_unsubmitted.lock()).unwrap_or_else(PoisonError::into_inner);
            if nanos > record.0 {
                *record = (nanos, committed, cause());
            }
        }
    }

    /// A look of the reaper's at the pipeline cache skipped
    /// ([`Metrics::pipeline_cache_looks_skipped`]).
    pub(crate) fn pipeline_cache_look_skipped(&self) {
        (self.atomics.pipeline_cache_looks_skipped).fetch_add(1, Relaxed);
    }

    /// A creation through the pipeline cache that waited `nanos` nanoseconds for the reaper's look
    /// at it or for the process's first creation ([`Metrics::pipeline_cache_lock_waits`]).
    pub(crate) fn pipeline_cache_lock_wait(&self, nanos: u64) {
        let a = &self.atomics;
        a.pipeline_cache_lock_waits.fetch_add(1, Relaxed);
        a.pipeline_cache_lock_wait_nanos.fetch_add(nanos, Relaxed);
        a.pipeline_cache_lock_wait_max_nanos
            .fetch_max(nanos, Relaxed);
    }

    /// A lookup in the cache directory that took `nanos` nanoseconds of the creating thread
    /// ([`Metrics::cache_lookup_nanos`]).
    pub(crate) fn cache_lookup(&self, nanos: u64) {
        let a = &self.atomics;
        a.cache_lookup_nanos.fetch_add(nanos, Relaxed);
        a.cache_lookup_max_nanos.fetch_max(nanos, Relaxed);
    }

    /// A submission of `infos` submit infos ([`Metrics::submit_infos`]).
    pub(crate) fn submitted_infos(&self, infos: u64) {
        self.atomics.submit_infos.fetch_add(infos, Relaxed);
    }

    /// A `vkFlushMappedMemoryRanges` or `vkInvalidateMappedMemoryRanges` call over `bytes` bytes
    /// of Shared memory ([`Metrics::shared_flushes`] and the three after it) that took `nanos`
    /// nanoseconds ([`Metrics::shared_flush_nanos`], [`Metrics::shared_invalidate_nanos`]), a
    /// flush's bytes counted again by its point ([`Metrics::shared_reach_flushed_bytes`] and the
    /// three after it), `failed` where it did not return success
    /// ([`Metrics::shared_coherence_failures`]).
    pub(crate) fn coherence(
        &self,
        call: crate::coherence::Call,
        bytes: u64,
        nanos: u64,
        failed: bool,
    ) {
        use crate::coherence::{Call, Point};
        let a = &self.atomics;
        let (calls, total, time) = match call {
            Call::Flush(point) => {
                let at = match point {
                    Point::Reach => &a.shared_reach_flushed_bytes,
                    Point::Retirement => &a.shared_retire_flushed_bytes,
                    Point::EventSeen => &a.shared_event_flushed_bytes,
                    Point::Staging => &a.shared_staging_flushed_bytes,
                };
                at.fetch_add(bytes, Relaxed);
                (
                    &a.shared_flushes,
                    &a.shared_flushed_bytes,
                    &a.shared_flush_nanos,
                )
            }
            Call::Invalidate => (
                &a.shared_invalidates,
                &a.shared_invalidated_bytes,
                &a.shared_invalidate_nanos,
            ),
        };
        calls.fetch_add(1, Relaxed);
        total.fetch_add(bytes, Relaxed);
        time.fetch_add(nanos, Relaxed);
        if failed {
            a.shared_coherence_failures.fetch_add(1, Relaxed);
        }
    }

    /// A `vkQueueSubmit2` call that took `nanos` nanoseconds ([`Metrics::submit_call_nanos`]).
    pub(crate) fn submit_call(&self, nanos: u64) {
        let a = &self.atomics;
        a.submit_call_nanos.fetch_add(nanos, Relaxed);
        a.submit_call_max_nanos.fetch_max(nanos, Relaxed);
        if nanos > LONG_SUBMIT_CALL {
            a.submit_calls_over_100_ms.fetch_add(1, Relaxed);
        }
    }

    /// A `vkCreateComputePipelines` or `vkCreateGraphicsPipelines` call of one pipeline of
    /// `origin` ended, that began at `began`, `in_flight` others running then
    /// ([`pipeline_creation_begins`](Self::pipeline_creation_begins)), and took `nanos`
    /// nanoseconds ([`Metrics::pipeline_creation_nanos`],
    /// [`Metrics::pipeline_creation_max_nanos`]), kept where it is among the slowest
    /// ([`Counters::slow_pipelines`]); its creation feedback's flags `feedback`
    /// ([`Metrics::pipeline_cache_hits`], [`Metrics::pipeline_cache_misses`]): empty for a call
    /// that made no pipeline, and without the valid bit where the driver left the feedback
    /// invalid, each of which counts neither a hit nor a miss.
    pub(crate) fn pipeline_creation(
        &self,
        origin: &Origin,
        (began, nanos, in_flight): (u64, u64, u32),
        feedback: ash::vk::PipelineCreationFeedbackFlags,
    ) {
        use ash::vk::PipelineCreationFeedbackFlags as Flags;
        let a = &self.atomics;
        let hit = (feedback.contains(Flags::VALID))
            .then(|| feedback.contains(Flags::APPLICATION_PIPELINE_CACHE_HIT));
        let slow = &a.slow_pipelines;
        slow.in_flight.fetch_sub(1, Relaxed);
        if nanos > slow.least.load(Relaxed) {
            let mut rows = (slow.rows.lock()).unwrap_or_else(PoisonError::into_inner);
            let at = rows.partition_point(|row| row.driver_nanos >= nanos);
            if at < SLOW_PIPELINES {
                rows.truncate(SLOW_PIPELINES - 1);
                let row = SlowPipeline {
                    functions: origin.functions,
                    color_formats: origin.colors,
                    content_nanos: origin.nanos,
                    driver_nanos: nanos,
                    cache_hit: hit,
                    began,
                    in_flight,
                    first_use_wait_nanos: 0,
                };
                rows.insert(at, row);
                if let Some(least) = rows.get(SLOW_PIPELINES - 1) {
                    slow.least.store(least.driver_nanos, Relaxed);
                }
            }
        }
        a.pipeline_creation_nanos.fetch_add(nanos, Relaxed);
        a.pipeline_creation_max_nanos.fetch_max(nanos, Relaxed);
        if let Some(hit) = hit {
            let cache = match hit {
                true => &a.pipeline_cache_hits,
                false => &a.pipeline_cache_misses,
            };
            cache.fetch_add(1, Relaxed);
        }
    }

    /// A call into the translator for `call` that took `nanos` nanoseconds
    /// ([`Metrics::translation_nanos`], and by `call` [`Metrics::render_translation_nanos`] and
    /// [`Metrics::fragment_lowerings`]).
    pub(crate) fn translation(&self, nanos: u64, call: TranslatorCall) {
        let a = &self.atomics;
        a.translation_nanos.fetch_add(nanos, Relaxed);
        if let TranslatorCall::Kernel = call {
            return;
        }
        a.render_translation_nanos.fetch_add(nanos, Relaxed);
        if let TranslatorCall::FragmentLowering = call {
            let [lowered, total] = &a.fragment_lowerings;
            lowered.fetch_add(1, Relaxed);
            total.fetch_add(nanos, Relaxed);
        }
    }

    /// A submission that waited `nanos` nanoseconds for the runtime's queue lock before its
    /// calls ([`Metrics::queue_lock_wait_nanos`]).
    pub(crate) fn queue_lock_wait(&self, nanos: u64) {
        let a = &self.atomics;
        a.queue_lock_wait_nanos.fetch_add(nanos, Relaxed);
        a.queue_lock_wait_max_nanos.fetch_max(nanos, Relaxed);
    }

    /// A command buffer's span of `nanos` nanoseconds at `stage`, in its histogram and its sum
    /// ([`Metrics::commit_to_scheduled`] and the three after it, and their `_nanos` sums).
    pub(crate) fn stage(&self, stage: Stage, nanos: u64) {
        self.atomics.stages[stage as usize][stage_bucket(nanos)].fetch_add(1, Relaxed);
        self.atomics.stage_nanos[stage as usize].fetch_add(nanos, Relaxed);
    }

    /// Of a command buffer's span from its scheduling to its GPU start, the `nanos` nanoseconds
    /// under other command buffers' GPU spans ([`Metrics::scheduled_to_gpu_start_behind_nanos`]).
    pub(crate) fn scheduled_behind(&self, nanos: u64) {
        self.atomics
            .scheduled_behind_nanos
            .fetch_add(nanos, Relaxed);
    }

    /// A command buffer's span of `nanos` nanoseconds from its GPU end to its handlers, split at
    /// the completion thread's `steps` ([`Metrics::gpu_end_to_handler_steps_nanos`], and the tail's
    /// where the span is 1,024 us or more).
    pub(crate) fn handler_steps(&self, nanos: u64, steps: [u64; HANDLER_STEPS]) {
        let a = &self.atomics;
        for (sum, step) in a.handler_steps_nanos.iter().zip(steps) {
            sum.fetch_add(step, Relaxed);
        }
        if stage_bucket(nanos) >= HANDLER_TAIL_BUCKET {
            a.handler_tail.fetch_add(1, Relaxed);
            for (sum, step) in a.handler_tail_steps_nanos.iter().zip(steps) {
                sum.fetch_add(step, Relaxed);
            }
        }
    }

    /// One more calibration of the GPU's clock against the host's, its call `nanos` nanoseconds
    /// long ([`Metrics::calibrations`]).
    pub(crate) fn calibrated(&self, nanos: u64) {
        self.atomics.calibrations.fetch_add(1, Relaxed);
        self.atomics.calibration_nanos.fetch_add(nanos, Relaxed);
    }

    /// A segment the submit thread held `nanos` nanoseconds for an event's value
    /// ([`Metrics::event_holds`]).
    pub(crate) fn event_hold(&self, nanos: u64) {
        self.atomics.event_holds[stage_bucket(nanos)].fetch_add(1, Relaxed);
    }

    /// A group held behind its queue's submissions in flight goes, a completion having left room
    /// ([`Metrics::held_starts`]).
    pub(crate) fn held_start(&self) {
        self.atomics.held_starts.fetch_add(1, Relaxed);
    }

    /// A command buffer is scheduled while its queue holds it, not staged, for room
    /// ([`Metrics::held_for_room`]).
    pub(crate) fn held_for_room(&self) {
        self.atomics.held_for_room.fetch_add(1, Relaxed);
    }

    /// Such a group's first timed command buffer started `nanos` nanoseconds after the latest end
    /// of those submitted before it ([`Metrics::held_start_gap_nanos`]).
    pub(crate) fn held_start_gap(&self, nanos: u64) {
        self.atomics.held_start_gap_nanos.fetch_add(nanos, Relaxed);
    }

    /// `count` more of the runtime's own command buffers passed to `vkQueueSubmit2`
    /// ([`Metrics::runtime_command_buffers`]).
    pub(crate) fn runtime_command_buffers(&self, count: u64) {
        self.atomics
            .runtime_command_buffers
            .fetch_add(count, Relaxed);
    }

    /// An allocation of `bytes` made for blocks ([`Metrics::block_bytes_made`]).
    pub(crate) fn allocated(&self, bytes: u64) {
        self.atomics.block_bytes_made.fetch_add(bytes, Relaxed);
    }

    /// An idle allocation whose free began after `nanos` nanoseconds idle, freed for `cause`
    /// ([`Metrics::idle_frees_by_age`], [`Metrics::idle_frees_by_cause`]).
    pub(crate) fn freed_idle(&self, nanos: u64, cause: crate::memory::Cause) {
        use crate::memory::Cause;
        let a = &self.atomics;
        a.idle_frees_by_age[bucket(&FREE_AGES_MS, nanos)].fetch_add(1, Relaxed);
        let at = match cause {
            Cause::PassedOver => 0,
            Cause::Quiet => 1,
            Cause::Short => 2,
            Cause::Spilled => 3,
            Cause::OverBound => 4,
        };
        a.idle_frees_by_cause[at].fetch_add(1, Relaxed);
    }

    /// An allocation of the pool's Private class of `len` bytes made
    /// ([`Metrics::private_makes_by_len`]): the unit's ([`crate::memory::ALLOCATION_LEN`]) or
    /// shorter in the first bucket, a long one in the bucket of its length.
    pub(crate) fn made_private(&self, len: u64) {
        let at = match len <= crate::memory::ALLOCATION_LEN {
            true => 0,
            false => {
                1 + (MAKE_LENS_MIB.iter())
                    .position(|&mib| len <= mib << 20)
                    .unwrap_or(MAKE_LENS_MIB.len())
            }
        };
        let [count, bytes] = &self.atomics.private_makes_by_len[at];
        count.fetch_add(1, Relaxed);
        bytes.fetch_add(len, Relaxed);
    }

    /// An idle allocation taken again after `nanos` nanoseconds idle
    /// ([`Metrics::idle_reuses_by_age`]).
    pub(crate) fn reused_idle(&self, nanos: u64) {
        self.atomics.idle_reuses_by_age[bucket(&REUSE_AGES_MS, nanos)].fetch_add(1, Relaxed);
    }

    /// When the oldest idle allocation of a class (Shared where `shared`) that the idle rule weighs
    /// became idle, in nanoseconds of [`host_time`](crate::host_time); 0 where none is
    /// ([`Gauges::shared_idle_age_nanos`]).
    pub(crate) fn idle_since(&self, shared: bool, since: u64) {
        let a = &self.atomics;
        let atomic = if shared {
            &a.shared_idle_since
        } else {
            &a.private_idle_since
        };
        atomic.store(since, Relaxed);
    }

    /// The bytes of the reserve of a class (Shared where `shared`): its idle allocations the idle
    /// rule does not weigh ([`Gauges::shared_reserve_bytes`]).
    pub(crate) fn reserve_bytes(&self, shared: bool, bytes: u64) {
        let a = &self.atomics;
        let atomic = if shared {
            &a.shared_reserve_bytes
        } else {
            &a.private_reserve_bytes
        };
        atomic.store(bytes, Relaxed);
    }

    /// The bytes of a class's long allocations (Shared where `shared`) that hold a block of a take
    /// after the one each was made for ([`Gauges::shared_long_reused_bytes`]).
    pub(crate) fn long_reused_bytes(&self, shared: bool, bytes: u64) {
        let a = &self.atomics;
        let atomic = if shared {
            &a.shared_long_reused_bytes
        } else {
            &a.private_long_reused_bytes
        };
        atomic.store(bytes, Relaxed);
    }

    /// A `vkAllocateMemory` that took `nanos` nanoseconds, on the block-maker thread where
    /// `maker`, else on a thread of the consumer's ([`Metrics::consumer_allocation_nanos`]).
    pub(crate) fn allocation_time(&self, nanos: u64, maker: bool) {
        let a = &self.atomics;
        if maker {
            a.maker_allocation_nanos.fetch_add(nanos, Relaxed);
        } else {
            a.consumer_allocations.fetch_add(1, Relaxed);
            a.consumer_allocation_nanos.fetch_add(nanos, Relaxed);
            a.consumer_allocation_max_nanos.fetch_max(nanos, Relaxed);
        }
    }

    /// One more import of `bytes` ([`Gauges::imports`] and [`Gauges::import_bytes`]).
    pub(crate) fn imported(&self, bytes: u64) {
        self.rise(Gauge::Imports);
        self.rise_by(Gauge::ImportBytes, bytes);
    }

    /// One import of `bytes` freed.
    pub(crate) fn import_freed(&self, bytes: u64) {
        self.fall(Gauge::Imports);
        self.fall_by(Gauge::ImportBytes, bytes);
    }

    /// One more export of `bytes` ([`Gauges::exports`] and [`Gauges::export_bytes`]).
    pub(crate) fn exported(&self, bytes: u64) {
        self.rise(Gauge::Exports);
        self.rise_by(Gauge::ExportBytes, bytes);
    }

    /// One export of `bytes` freed.
    pub(crate) fn export_freed(&self, bytes: u64) {
        self.fall(Gauge::Exports);
        self.fall_by(Gauge::ExportBytes, bytes);
    }

    /// One more surface plane import of `bytes` ([`Gauges::surface_imports`] and
    /// [`Gauges::surface_import_bytes`]).
    pub(crate) fn surface_imported(&self, bytes: u64) {
        self.rise(Gauge::SurfaceImports);
        self.rise_by(Gauge::SurfaceImportBytes, bytes);
    }

    /// One surface plane import of `bytes` freed.
    pub(crate) fn surface_import_freed(&self, bytes: u64) {
        self.fall(Gauge::SurfaceImports);
        self.fall_by(Gauge::SurfaceImportBytes, bytes);
    }

    /// One call of `part`, of `bytes` bytes, that took `nanos` nanoseconds ([`Metrics::takes`]
    /// and the other parts').
    pub(crate) fn timed(&self, part: Part, bytes: u64, nanos: u64, made: bool) {
        let [count, all, total, longest, over @ ..] = &self.atomics.parts[part as usize];
        count.fetch_add(1, Relaxed);
        all.fetch_add(bytes, Relaxed);
        total.fetch_add(nanos, Relaxed);
        // Only a call past the longest so far takes the lock, which nothing else holds while it
        // takes another; of two that pass it at once, the longer is kept.
        if nanos > longest.fetch_max(nanos, Relaxed) {
            let record = &self.atomics.longest[part as usize];
            let mut record = record.lock().unwrap_or_else(PoisonError::into_inner);
            if nanos > record.nanos {
                *record = Longest { nanos, bytes, made };
            }
        }
        for (bound, over) in OVER_NANOS.iter().zip(over) {
            if nanos > *bound {
                over.fetch_add(1, Relaxed);
            }
        }
    }

    /// `call`'s answer, the call timed as one of `part` of `bytes` bytes that made no allocation.
    pub(crate) fn time<T>(&self, part: Part, bytes: u64, call: impl FnOnce() -> T) -> T {
        let started = crate::host_time();
        let answer = call();
        self.timed(part, bytes, crate::host_time() - started, false);
        answer
    }

    /// A content with the map of extended-range textures made for a state whose own has none, that
    /// took `nanos` nanoseconds ([`Metrics::extended_contents`],
    /// [`Metrics::extended_content_nanos`]).
    pub(crate) fn extended_content(&self, nanos: u64) {
        let a = &self.atomics;
        a.extended_contents.fetch_add(1, Relaxed);
        a.extended_content_nanos.fetch_add(nanos, Relaxed);
    }

    /// A content made for textures held as rows of their buffers that took `nanos` nanoseconds
    /// ([`Metrics::rows_contents`], [`Metrics::rows_content_nanos`],
    /// [`Metrics::rows_content_max_nanos`]).
    pub(crate) fn rows_content(&self, nanos: u64) {
        let a = &self.atomics;
        a.rows_contents.fetch_add(1, Relaxed);
        a.rows_content_nanos.fetch_add(nanos, Relaxed);
        a.rows_content_max_nanos.fetch_max(nanos, Relaxed);
    }

    /// A make at encode that took `nanos` nanoseconds ([`Metrics::translations_at_encode`],
    /// [`Metrics::translation_at_encode_nanos`]).
    pub(crate) fn translation_at_encode(&self, nanos: u64) {
        let a = &self.atomics;
        a.translations_at_encode.fetch_add(1, Relaxed);
        a.translation_at_encode_nanos.fetch_add(nanos, Relaxed);
        a.translation_at_encode_max_nanos.fetch_max(nanos, Relaxed);
    }

    /// A block over several dma-bufs given back that waited `nanos` nanoseconds for its bind
    /// ([`Metrics::sparse_bind_pending_max_nanos`]).
    pub(crate) fn bind_pending(&self, nanos: u64) {
        (self.atomics.sparse_bind_pending_max_nanos).fetch_max(nanos, Relaxed);
    }

    /// A call that waited `nanos` nanoseconds for the block-maker thread's make of an internal it
    /// needs ([`Metrics::maker_waits`]).
    pub(crate) fn maker_wait(&self, nanos: u64) {
        let a = &self.atomics;
        a.maker_waits.fetch_add(1, Relaxed);
        a.maker_wait_max_nanos.fetch_max(nanos, Relaxed);
    }

    /// A `vkAllocateMemory` or `vkFreeMemory` made ahead of need, before which the thread waited
    /// `waited` nanoseconds for the submit calls its previous one met, `None` where none was left
    /// inside the driver ([`Metrics::maker_memory_calls`]).
    pub(crate) fn maker_memory_call(&self, waited: Option<u64>) {
        let a = &self.atomics;
        a.maker_memory_calls.fetch_add(1, Relaxed);
        if let Some(nanos) = waited {
            a.maker_yields.fetch_add(1, Relaxed);
            a.maker_yield_nanos.fetch_add(nanos, Relaxed);
        }
    }

    /// One more import held as it was given back ([`Metrics::imports_held`]), with which `held` are,
    /// of `bytes`.
    pub(crate) fn import_held(&self, held: u64, bytes: u64) {
        self.count(Metric::ImportsHeld);
        self.atomics.imports_held_max.fetch_max(held, Relaxed);
        self.atomics
            .imports_held_bytes_max
            .fetch_max(bytes, Relaxed);
    }

    /// `bytes` of memory handed to the block-maker thread to free ([`Gauges::unfreed_bytes`]), and
    /// the gauge as this rise left it into its maximum ([`Metrics::unfreed_bytes_max`]): the add's
    /// own previous value and `bytes`, not a second read, which a free on that thread between the
    /// two could have lowered.
    pub(crate) fn given_back(&self, bytes: u64) {
        let after = self.gauge(Gauge::UnfreedBytes).fetch_add(bytes, Relaxed) + bytes;
        self.atomics.unfreed_bytes_max.fetch_max(after, Relaxed);
    }

    /// A `vkAllocateMemory` of `bytes` that took `nanos` nanoseconds at `site`, on a thread of the
    /// consumer's ([`Metrics::texture_allocations`] and the other sites').
    pub(crate) fn site_allocation(&self, site: Site, bytes: u64, nanos: u64) {
        let [count, total, longest, ..] = &self.atomics.sites[site as usize];
        count.fetch_add(1, Relaxed);
        total.fetch_add(bytes, Relaxed);
        // As a part's longest call ([`Counters::timed`]): only a call past the longest so far
        // takes the lock.
        if nanos > longest.fetch_max(nanos, Relaxed) {
            let record = &self.atomics.site_longest[site as usize];
            let mut record = record.lock().unwrap_or_else(PoisonError::into_inner);
            if nanos > record.nanos {
                *record = Longest {
                    nanos,
                    bytes,
                    made: true,
                };
            }
        }
    }

    /// A take of `bytes` at `site` that landed in an allocation the block-maker thread made ahead
    /// of need, the first take to land in it ([`SiteAllocations::takes_ahead`]).
    pub(crate) fn site_take_ahead(&self, site: Site, bytes: u64) {
        let [.., ahead, ahead_bytes] = &self.atomics.sites[site as usize];
        ahead.fetch_add(1, Relaxed);
        ahead_bytes.fetch_add(bytes, Relaxed);
    }

    /// `bytes` more copied for a call ([`Metrics::bytes_copied`]).
    pub(crate) fn copied(&self, bytes: u64) {
        self.atomics.bytes_copied.fetch_add(bytes, Relaxed);
    }

    /// One more copy between a texture over a buffer and its image of its own, of `bytes`
    /// ([`Metrics::over_copies`], [`Metrics::over_copy_bytes`]), which count in
    /// [`Metrics::bytes_copied`] too, and where the bytes shaders reach of the buffer are in an
    /// imported block (`imported`), in [`Metrics::over_copies_imported`] and
    /// [`Metrics::over_copy_bytes_imported`]; by the class of the memory those bytes are in
    /// (`class`, `None` for a Managed buffer's device copy), in
    /// [`Metrics::over_copy_bytes_private`] or [`Metrics::over_copy_bytes_shared`]; in the pair of
    /// the texture's cause; and its `kind` kept where it is new and fewer than
    /// [`OVER_COPY_KINDS`] are kept, else, new, in [`Metrics::over_copies_unkept_kind`] under its
    /// cause. A copy of a texture's image of its own counts for that `image` too
    /// ([`copied_over_gone`](Self::copied_over_gone)).
    pub(crate) fn over_copied(
        &self,
        image: Option<vk::Image>,
        bytes: u64,
        imported: bool,
        class: Option<MemoryClass>,
        kind: OverCopyKind,
    ) {
        let a = &self.atomics;
        if let Some(image) = image {
            if let Some(copies) = lock_images(a).get_mut(&image) {
                *copies += 1;
            }
        }
        a.over_copies.fetch_add(1, Relaxed);
        a.over_copy_bytes.fetch_add(bytes, Relaxed);
        a.bytes_copied.fetch_add(bytes, Relaxed);
        if imported {
            a.over_copies_imported.fetch_add(1, Relaxed);
            a.over_copy_bytes_imported.fetch_add(bytes, Relaxed);
        }
        if let Some(class) = class {
            let class_bytes = match class {
                MemoryClass::Private => &a.over_copy_bytes_private,
                MemoryClass::Shared => &a.over_copy_bytes_shared,
            };
            class_bytes.fetch_add(bytes, Relaxed);
        }
        let [copies, copy_bytes] = &a.over_by_cause[kind.cause.index()];
        copies.fetch_add(1, Relaxed);
        copy_bytes.fetch_add(bytes, Relaxed);
        let mut kinds = (a.over_kinds.lock()).unwrap_or_else(PoisonError::into_inner);
        if kinds.contains(&kind) {
            return;
        }
        if kinds.len() < OVER_COPY_KINDS {
            kinds.push(kind);
        } else {
            a.over_unkept_by_cause[kind.cause.index()].fetch_add(1, Relaxed);
        }
    }

    /// One more fill of a tiled texture's image from its buffer, of `bytes`
    /// ([`Metrics::tiled_fills`], [`Metrics::tiled_fill_bytes`]), which count in
    /// [`Metrics::bytes_copied`] too (`crate::tiled`).
    pub(crate) fn tiled_filled(&self, bytes: u64) {
        let a = &self.atomics;
        a.tiled_fills.fetch_add(1, Relaxed);
        a.tiled_fill_bytes.fetch_add(bytes, Relaxed);
        a.bytes_copied.fetch_add(bytes, Relaxed);
    }

    /// `image`, of a texture over a buffer in an image of its own, made
    /// ([`Metrics::textures_copied_over_made`]): its copies count from here until
    /// [`copied_over_gone`](Self::copied_over_gone).
    pub(crate) fn copied_over_made(&self, image: vk::Image) {
        let a = &self.atomics;
        a.textures_copied_over_made.fetch_add(1, Relaxed);
        lock_images(a).insert(image, 0);
    }

    /// `image`, of [`copied_over_made`](Self::copied_over_made), gone: counted by its copies
    /// ([`Metrics::textures_copied_over_gone_copied_at_most_once`] and the two beside it).
    pub(crate) fn copied_over_gone(&self, image: vk::Image) {
        let a = &self.atomics;
        let copies = lock_images(a).remove(&image).unwrap_or(0);
        let bucket = match copies {
            0 | 1 => &a.textures_copied_over_gone_at_most_once,
            2..=10 => &a.textures_copied_over_gone_2_to_10,
            _ => &a.textures_copied_over_gone_over_10,
        };
        bucket.fetch_add(1, Relaxed);
    }

    /// No Metal counterpart, as Metal makes no such copy: the kinds of texture over a buffer the
    /// device copied into an image of its own and back ([`Metrics::over_copies`]), the first 256
    /// in the order first copied, from the `from`th on. A reader that passes the number it has
    /// read gets each kind once, as it is first copied. Once 256 are kept, a copy of a kind not
    /// among them counts in [`Metrics::over_copies_unkept_kind`] instead, and in its cause's
    /// `over_copies_unkept_kind_` field.
    pub fn over_copy_kinds(&self, from: usize) -> Vec<OverCopyKind> {
        let kinds = (self.atomics.over_kinds.lock()).unwrap_or_else(PoisonError::into_inner);
        kinds.get(from..).unwrap_or_default().to_vec()
    }

    /// `copies` more copies of attachments' images into their shadows, of `copied`'s bytes
    /// ([`Metrics::attachment_read_copies`], [`Metrics::attachment_read_copy_bytes`]), which
    /// count in [`Metrics::bytes_copied`] too, and parted by read and by when they came
    /// ([`Metrics::attachment_read_copy_bytes_own_pixel`] and the fields beside it).
    pub(crate) fn attachment_read_copied(&self, copies: u64, copied: &Copied) {
        let a = &self.atomics;
        let bytes = copied.bytes();
        a.attachment_read_copies.fetch_add(copies, Relaxed);
        a.attachment_read_copy_bytes.fetch_add(bytes, Relaxed);
        a.bytes_copied.fetch_add(bytes, Relaxed);
        a.attachment_read_copy_bytes_own_pixel
            .fetch_add(copied.own_pixel, Relaxed);
        a.attachment_read_copy_bytes_whole_texture
            .fetch_add(copied.whole_texture, Relaxed);
        a.attachment_read_copy_bytes_first_in_pass
            .fetch_add(copied.first_in_pass, Relaxed);
        a.attachment_read_copy_bytes_after_barrier
            .fetch_add(copied.after_barrier, Relaxed);
        a.attachment_read_copy_bytes_beyond_held
            .fetch_add(copied.beyond_held, Relaxed);
    }

    /// A copy between a marked surface plane and its stand-in, of `bytes`, into the stand-in
    /// (`into`) as a pass begins or out of it as the pass ends ([`Metrics::plane_copies_in`],
    /// [`Metrics::plane_copies_out`] and their bytes), which counts in [`Metrics::bytes_copied`]
    /// too.
    pub(crate) fn plane_copied(&self, into: bool, bytes: u64) {
        let a = &self.atomics;
        let (copies, sum) = match into {
            true => (&a.plane_copies_in, &a.plane_copy_in_bytes),
            false => (&a.plane_copies_out, &a.plane_copy_out_bytes),
        };
        copies.fetch_add(1, Relaxed);
        sum.fetch_add(bytes, Relaxed);
        a.bytes_copied.fetch_add(bytes, Relaxed);
    }

    /// A copy of what a pass resolved into a resolve image, of `bytes`
    /// ([`Metrics::resolve_copies`], [`Metrics::resolve_copy_bytes`]), which counts in
    /// [`Metrics::bytes_copied`] too.
    pub(crate) fn resolve_copied(&self, bytes: u64) {
        let a = &self.atomics;
        a.resolve_copies.fetch_add(1, Relaxed);
        a.resolve_copy_bytes.fetch_add(bytes, Relaxed);
        a.bytes_copied.fetch_add(bytes, Relaxed);
    }

    /// `bytes` more of a new buffer zeroed ([`Metrics::bytes_zeroed`]).
    pub(crate) fn zeroed(&self, bytes: u64) {
        self.atomics.bytes_zeroed.fetch_add(bytes, Relaxed);
    }

    /// A take carved from a long allocation made for another take, of a Shared one where `shared`
    /// ([`Metrics::shared_long_reuses`]).
    pub(crate) fn long_reuse(&self, shared: bool) {
        let a = &self.atomics;
        let atomic = if shared {
            &a.shared_long_reuses
        } else {
            &a.private_long_reuses
        };
        atomic.fetch_add(1, Relaxed);
    }

    /// A `vkQueueSubmit2` call of `nanos` nanoseconds that met one of the block-maker thread's
    /// frees ([`Metrics::submit_call_nanos_during_frees`]).
    pub(crate) fn submit_call_during_free(&self, nanos: u64) {
        (self.atomics.submit_call_nanos_during_frees).fetch_add(nanos, Relaxed);
    }

    /// An allocation of the pool, of the Shared class where `shared`, made within a second after
    /// an idle one of its class and length was freed ([`Metrics::shared_remade_after_frees`]).
    pub(crate) fn remade_after_free(&self, shared: bool) {
        let a = &self.atomics;
        let atomic = if shared {
            &a.shared_remade_after_frees
        } else {
            &a.private_remade_after_frees
        };
        atomic.fetch_add(1, Relaxed);
    }

    /// An allocation the consumer's hook mapped, inside a take where `on_take`
    /// ([`Metrics::allocations_mapped`]).
    pub(crate) fn mapped(&self, on_take: bool) {
        let a = &self.atomics;
        let atomic = if on_take {
            &a.allocations_mapped_on_takes
        } else {
            &a.allocations_mapped
        };
        atomic.fetch_add(1, Relaxed);
    }

    /// An allocation the consumer's hook did not map ([`Metrics::allocation_map_refusals`]).
    pub(crate) fn map_refused(&self) {
        self.atomics.allocation_map_refusals.fetch_add(1, Relaxed);
    }

    /// A take carved from a free range ([`Metrics::takes_from_free_ranges`]).
    pub(crate) fn carved(&self) {
        self.atomics.takes_from_free_ranges.fetch_add(1, Relaxed);
    }

    /// A zero fill of `bytes` the consumer asked of a Private block
    /// ([`Metrics::block_zero_fills`]).
    pub(crate) fn zero_filled(&self, bytes: u64) {
        let a = &self.atomics;
        a.block_zero_fills.fetch_add(1, Relaxed);
        a.block_zero_fill_bytes.fetch_add(bytes, Relaxed);
    }

    /// A new texture's image of `bytes` of memory zeroed in its move home
    /// ([`Metrics::texture_clears`]).
    pub(crate) fn texture_cleared(&self, bytes: u64) {
        let a = &self.atomics;
        a.texture_clears.fetch_add(1, Relaxed);
        a.texture_clear_bytes.fetch_add(bytes, Relaxed);
    }

    /// `bytes` more of Managed buffers' bytes a commit's copy-in copies
    /// ([`Metrics::managed_bytes_captured`]), and `overs` more copies into the images of textures
    /// over its ranges after them ([`Metrics::over_copies_captured`]), which
    /// [`over_copied`](Self::over_copied) counted as each was recorded.
    pub(crate) fn captured(&self, bytes: u64, overs: u64) {
        let a = &self.atomics;
        a.managed_bytes_captured.fetch_add(bytes, Relaxed);
        a.over_copies_captured.fetch_add(overs, Relaxed);
    }

    /// One more copy into a texture's image that a draw at slots its rows would serve takes, or
    /// a leading copy only such draws lean on ([`Metrics::over_copies_draw_rows`]), which
    /// [`over_copied`](Self::over_copied) counted as it was recorded.
    pub(crate) fn over_copied_draw_rows(&self) {
        self.atomics.over_copies_draw_rows.fetch_add(1, Relaxed);
    }

    /// One more release of `bytes` while an upload not yet submitted held it
    /// ([`Metrics::held_releases`], [`Metrics::held_release_bytes`]), and one that would start a
    /// send where `starts` ([`Metrics::held_release_starts`]).
    pub(crate) fn held_release(&self, bytes: u64, starts: bool) {
        let a = &self.atomics;
        a.held_releases.fetch_add(1, Relaxed);
        a.held_release_bytes.fetch_add(bytes, Relaxed);
        if starts {
            a.held_release_starts.fetch_add(1, Relaxed);
        }
    }

    /// `bytes` more written to the cache directory ([`Metrics::cache_bytes_written`]).
    pub(crate) fn cache_written(&self, bytes: u64) {
        self.atomics.cache_bytes_written.fetch_add(bytes, Relaxed);
    }

    /// One more segment end whose barrier reaches the host.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn reach_host(&self) {
        self.atomics.host_reaches.fetch_add(1, Relaxed);
    }

    /// The segment ends whose barrier reached the host.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn host_reaches(&self) -> u64 {
        self.atomics.host_reaches.load(Relaxed)
    }

    /// One more of an event's value reads' steps, [`EventReads`]'s field `step` in its order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn event_read(&self, step: usize) {
        self.atomics.event_reads[step].fetch_add(1, Relaxed);
    }

    /// The completion thread waits on the GPU, on `semaphores` semaphores.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gpu_wait(&self, semaphores: u32) {
        let [.., sum, most] = &self.atomics.event_reads;
        sum.fetch_add(u64::from(semaphores), Relaxed);
        most.fetch_max(u64::from(semaphores), Relaxed);
    }

    /// The event value reads' steps so far.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn event_reads(&self) -> EventReads {
        let [reads, waits, not_yet, wakes, semaphores, most_semaphores] =
            (self.atomics.event_reads.each_ref()).map(|n| n.load(Relaxed));
        EventReads {
            reads,
            waits,
            not_yet,
            wakes,
            semaphores,
            most_semaphores,
        }
    }

    /// The calibrations made.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn calibrations(&self) -> u64 {
        self.atomics.calibrations.load(Relaxed)
    }

    /// The pairings taken at completions ([`Metrics::completion_pairings`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn completion_pairings(&self) -> u64 {
        self.atomics.completion_pairings.load(Relaxed)
    }

    /// One more write of a heap buffer that `crate::alias::takes_over` found over a texture's.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn took_over(&self) {
        self.atomics.takeovers.fetch_add(1, Relaxed);
    }

    /// The writes of heap buffers `crate::alias::takes_over` found over a texture's.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn takeovers(&self) -> u64 {
        self.atomics.takeovers.load(Relaxed)
    }

    /// One more barrier that ended a blit of an image, holding `globals` global memory barriers.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn closed(&self, globals: u32) {
        let closings = &self.atomics.closings;
        closings[0].fetch_add(1, Relaxed);
        closings[1].fetch_add(u64::from(globals), Relaxed);
    }

    /// The barriers that ended a blit of an image, and the global memory barriers they held.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn closings(&self) -> (u64, u64) {
        let closings = &self.atomics.closings;
        (closings[0].load(Relaxed), closings[1].load(Relaxed))
    }

    /// One more read of the pipeline cache's data for a blob write.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn read_cache_data(&self) {
        self.atomics.cache_data_reads.fetch_add(1, Relaxed);
    }

    /// The reads of the pipeline cache's data for a blob write.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn cache_data_reads(&self) -> u64 {
        self.atomics.cache_data_reads.load(Relaxed)
    }

    /// One more dispatch or draw that ran a words twin.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn ran_twin(&self) {
        self.atomics.twin_runs.fetch_add(1, Relaxed);
    }

    /// The dispatches and draws that ran a words twin.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn twin_runs(&self) -> u64 {
        self.atomics.twin_runs.load(Relaxed)
    }

    /// One more live resource of `gauge`'s kind.
    pub(crate) fn rise(&self, gauge: Gauge) {
        self.gauge(gauge).fetch_add(1, Relaxed);
    }

    /// One more live resource of `gauge`'s kind where fewer than `max` live; false, and no
    /// change, where `max` do.
    pub(crate) fn rise_below(&self, gauge: Gauge, max: u64) -> bool {
        (self.gauge(gauge))
            .try_update(Relaxed, Relaxed, |live| (live < max).then_some(live + 1))
            .is_ok()
    }

    /// `amount` more of `gauge`'s kind where the gauge stays at most `max`, in one atomic step,
    /// so two callers never both pass `max`; `Err` with the gauge as it stood, and no change,
    /// where it would not.
    pub(crate) fn rise_by_within(&self, gauge: Gauge, amount: u64, max: u64) -> Result<(), u64> {
        (self.gauge(gauge))
            .try_update(Relaxed, Relaxed, |live| {
                (live.checked_add(amount)).filter(|&after| after <= max)
            })
            .map(|_| ())
    }

    /// The live resources of `gauge`'s kind.
    pub(crate) fn live(&self, gauge: Gauge) -> u64 {
        self.gauge(gauge).load(Relaxed)
    }

    /// One fewer live resource of `gauge`'s kind.
    pub(crate) fn fall(&self, gauge: Gauge) {
        self.gauge(gauge).fetch_sub(1, Relaxed);
    }

    /// `amount` more of `gauge`'s kind: bytes, for [`Gauge::SpilledBytes`] and the idle bytes.
    pub(crate) fn rise_by(&self, gauge: Gauge, amount: u64) {
        self.gauge(gauge).fetch_add(amount, Relaxed);
    }

    /// `amount` fewer of `gauge`'s kind.
    pub(crate) fn fall_by(&self, gauge: Gauge, amount: u64) {
        self.gauge(gauge).fetch_sub(amount, Relaxed);
    }

    /// `gauge` at `value`: what an object the device holds counts itself, read after it moved.
    pub(crate) fn set(&self, gauge: Gauge, value: u64) {
        self.gauge(gauge).store(value, Relaxed);
    }

    fn gauge(&self, gauge: Gauge) -> &AtomicU64 {
        let a = &self.atomics;
        match gauge {
            Gauge::HandlesOut => &a.handles_out,
            Gauge::Buffers => &a.buffers,
            Gauge::Textures => &a.textures,
            Gauge::Samplers => &a.samplers,
            Gauge::LodClampVariants => &a.lod_clamp_variants,
            Gauge::LevelElements => &a.level_elements,
            Gauge::DescriptorSlots => &a.descriptor_slots,
            Gauge::Pipelines => &a.pipelines,
            Gauge::Kernels => &a.kernels,
            Gauge::KernelVariants => &a.kernel_variants,
            Gauge::WordPipelines => &a.word_pipelines,
            Gauge::Libraries => &a.libraries,
            Gauge::WordTextureBuffers => &a.word_texture_buffers,
            Gauge::RowsViews => &a.rows_views,
            Gauge::ChromaTextures => &a.chroma_textures,
            Gauge::TwoPlaneTextures => &a.two_plane_textures,
            Gauge::XrSrgbTextures => &a.xr_srgb_textures,
            Gauge::CodedTextures => &a.coded_textures,
            Gauge::ManagedOvers => &a.managed_overs,
            Gauge::EarlyStates => &a.early_states,
            Gauge::R10X6Textures => &a.r10_x6_textures,
            Gauge::Rg10X12Textures => &a.rg10_x12_textures,
            Gauge::KernelEntries => &a.kernel_entries,
            Gauge::TextureFacts => &a.texture_facts,
            Gauge::RenderContents => &a.render_contents,
            Gauge::AttachmentViews => &a.attachment_views,
            Gauge::Blocks => &a.blocks,
            Gauge::AllocationsInUse => &a.allocations_in_use,
            Gauge::RingBlocks => &a.ring_blocks,
            Gauge::CommandBuffers => &a.command_buffers,
            Gauge::Events => &a.events,
            Gauge::DeviceSamplers => &a.device_samplers,
            Gauge::SpilledBytes => &a.spilled_bytes,
            Gauge::ManagedSpilledBytes => &a.managed_spilled_bytes,
            Gauge::HostBytes => &a.host_bytes,
            Gauge::SharedAllocationBytes => &a.shared_allocation_bytes,
            Gauge::PrivateAllocationBytes => &a.private_allocation_bytes,
            Gauge::SharedIdleBytes => &a.shared_idle_bytes,
            Gauge::PrivateIdleBytes => &a.private_idle_bytes,
            Gauge::StagingBytes => &a.staging_bytes,
            Gauge::StageEntries => &a.stage_entries,
            Gauge::StageEntryBytes => &a.stage_entry_bytes,
            Gauge::PipelineCacheBytes => &a.pipeline_cache_bytes,
            Gauge::Shadows => &a.shadows,
            Gauge::ShadowBytes => &a.shadow_bytes,
            Gauge::ResolveImages => &a.resolve_images,
            Gauge::ResolveImageBytes => &a.resolve_image_bytes,
            Gauge::RenderPasses => &a.render_passes,
            Gauge::Framebuffers => &a.framebuffers,
            Gauge::PlaneStandIns => &a.plane_stand_ins,
            Gauge::PlaneStandInBytes => &a.plane_stand_in_bytes,
            Gauge::YCbCrFloatImages => &a.ycbcr_float_images,
            Gauge::YCbCrFloatImageBytes => &a.ycbcr_float_image_bytes,
            Gauge::TexturesCopiedOver => &a.textures_copied_over,
            Gauge::RecorderCommandBuffers => &a.recorder_command_buffers,
            Gauge::IdleRecorderCommandBuffers => &a.idle_recorder_command_buffers,
            Gauge::TimestampPools => &a.timestamp_pools,
            Gauge::OcclusionPools => &a.occlusion_pools,
            Gauge::BufferSetPools => &a.buffer_set_pools,
            Gauge::InputSetPools => &a.input_set_pools,
            Gauge::SecondPlaneSets => &a.second_plane_sets,
            Gauge::Imports => &a.imports,
            Gauge::Exports => &a.exports,
            Gauge::SurfaceImports => &a.surface_imports,
            Gauge::SurfaceBuffers => &a.surface_buffers,
            Gauge::OverImports => &a.over_imports,
            Gauge::TextureBlockBytes => &a.texture_block_bytes,
            Gauge::TextureBlockHeldBytes => &a.texture_block_held_bytes,
            Gauge::TextureBlockSparseBytes => &a.texture_block_sparse_bytes,
            Gauge::TextureBlockSparseBlocks => &a.texture_block_sparse_blocks,
            Gauge::PrivateTakeHeldBytes => &a.private_take_held_bytes,
            Gauge::PrivateTakeBytes => &a.private_take_bytes,
            Gauge::PrivateTakeSparseBytes => &a.private_take_sparse_bytes,
            Gauge::PrivateTakeSparseAllocations => &a.private_take_sparse_allocations,
            Gauge::PrivateUnits => &a.private_units,
            Gauge::PrivateUnitUsedBytes => &a.private_unit_used_bytes,
            Gauge::TextureOwnBytes => &a.texture_own_bytes,
            Gauge::SharedBufferBytes => &a.shared_buffer_bytes,
            Gauge::PrivateBufferBytes => &a.private_buffer_bytes,
            Gauge::SharedPlacedBytes => &a.shared_placed_bytes,
            Gauge::PrivatePlacedBytes => &a.private_placed_bytes,
            Gauge::ImportBytes => &a.import_bytes,
            Gauge::ExportBytes => &a.export_bytes,
            Gauge::SurfaceImportBytes => &a.surface_import_bytes,
            Gauge::ReleasesWaiting => &a.releases_waiting,
            Gauge::ManagedOversReleased => &a.managed_overs_released,
            Gauge::UnfreedBytes => &a.unfreed_bytes,
            Gauge::FreesInFlight => &a.frees_in_flight,
            Gauge::UnsubmittedCommandBuffers => &a.unsubmitted_command_buffers,
            Gauge::ReleasesBehindUnsubmitted => &a.releases_behind_unsubmitted,
            Gauge::IndirectCommandBuffers => &a.indirect_command_buffers,
            Gauge::PreprocessUsedBytes => &a.preprocess_used_bytes,
            Gauge::PreprocessIdleBytes => &a.preprocess_idle_bytes,
        }
    }

    /// No Metal counterpart: the cumulative counts since the device was made.
    pub fn metrics(&self) -> Metrics {
        let a = &self.atomics;
        let site = |site: Site| {
            let [count, bytes, longest, ahead, ahead_bytes] = &a.sites[site as usize];
            let record =
                *(a.site_longest[site as usize].lock()).unwrap_or_else(PoisonError::into_inner);
            SiteAllocations {
                count: count.load(Relaxed),
                bytes: bytes.load(Relaxed),
                longest_nanos: longest.load(Relaxed),
                longest_bytes: record.bytes,
                takes_ahead: ahead.load(Relaxed),
                takes_ahead_bytes: ahead_bytes.load(Relaxed),
            }
        };
        let first_use =
            |site: FirstUse| (a.first_use_sites[site as usize].each_ref()).map(|n| n.load(Relaxed));
        let [variant, lines, points, raster, unfinished, own] = [
            FirstUse::Variant,
            FirstUse::Lines,
            FirstUse::Points,
            FirstUse::Raster,
            FirstUse::Unfinished,
            FirstUse::Own,
        ]
        .map(first_use);
        let made_ahead = (a.made_ahead.each_ref()).map(|n| n.load(Relaxed));
        // The longest wait, its commit's time and its cause, one record's, so all are of one wait.
        let unsubmitted = *(a.longest_unsubmitted.lock()).unwrap_or_else(PoisonError::into_inner);
        let word_pipelines = (a.word_pipelines_made.each_ref()).map(|n| n.load(Relaxed));
        let finished = (a.finished.each_ref()).map(|n| n.load(Relaxed));
        let library = |part: LibraryPart| {
            (a.library_makes[part as usize].each_ref()).map(|n| n.load(Relaxed))
        };
        let [front, back] = [LibraryPart::Front, LibraryPart::Back].map(library);
        let links = (a.link_times.each_ref()).map(|n| n.load(Relaxed));
        let contents = (a.content_makes.each_ref()).map(|n| n.load(Relaxed));
        let fragment_lowerings = (a.fragment_lowerings.each_ref()).map(|n| n.load(Relaxed));
        let part = |part: Part| {
            let [count, bytes, total, _, over_1, over_5, over_20] = &a.parts[part as usize];
            let longest =
                *(a.longest[part as usize].lock()).unwrap_or_else(PoisonError::into_inner);
            Timed {
                count: count.load(Relaxed),
                bytes: bytes.load(Relaxed),
                total_nanos: total.load(Relaxed),
                longest_nanos: longest.nanos,
                longest_bytes: longest.bytes,
                longest_made: longest.made,
                over_1_ms: over_1.load(Relaxed),
                over_5_ms: over_5.load(Relaxed),
                over_20_ms: over_20.load(Relaxed),
            }
        };
        // The plane layout's causes count in one place ([`OverCause::index`]).
        const PLANE_LAYOUT: OverCause = OverCause::PlaneLayout(PlaneLayoutCause::PastDmaBuf);
        let over =
            |cause: OverCause| (a.over_by_cause[cause.index()].each_ref()).map(|n| n.load(Relaxed));
        let unkept = |cause: OverCause| a.over_unkept_by_cause[cause.index()].load(Relaxed);
        let unkept_kinds = (a.over_unkept_by_cause.iter())
            .map(|n| n.load(Relaxed))
            .sum();
        let stage = |stage: Stage| (a.stages[stage as usize].each_ref()).map(|n| n.load(Relaxed));
        let stage_nanos = |stage: Stage| a.stage_nanos[stage as usize].load(Relaxed);
        // A dispatch's barrier counts in one source, and each barrier in one cause; their sums
        // are every dispatch's barriers and every barrier.
        let sources = [
            &a.dispatch_after_write_barriers,
            &a.dispatch_write_after_read_barriers,
            &a.dispatch_encoder_end_barriers,
            &a.dispatch_pass_end_barriers,
            &a.dispatch_indirect_barriers,
            &a.dispatch_unbound_barriers,
            &a.dispatch_arena_piece_barriers,
            &a.dispatch_heap_barriers,
            &a.dispatch_other_barriers,
        ]
        .map(|n| n.load(Relaxed));
        let dispatch_hazard = sources.iter().sum();
        let causes = [
            a.pass_start_barriers.load(Relaxed),
            a.pass_home_barriers.load(Relaxed),
            a.blit_barriers.load(Relaxed),
            dispatch_hazard,
            a.segment_end_barriers.load(Relaxed),
            a.upload_barriers.load(Relaxed),
            a.other_barriers.load(Relaxed),
        ];
        let [pass_start, pass_home, blit, _, segment_end, upload, other] = causes;
        let [on_write, on_read, encoder_end, pass_end, indirect, unbound, arena, heap, rest] =
            sources;
        Metrics {
            submissions: a.submissions.load(Relaxed),
            submit_infos: a.submit_infos.load(Relaxed),
            shared_flushes: a.shared_flushes.load(Relaxed),
            shared_flushed_bytes: a.shared_flushed_bytes.load(Relaxed),
            shared_invalidates: a.shared_invalidates.load(Relaxed),
            shared_invalidated_bytes: a.shared_invalidated_bytes.load(Relaxed),
            shared_coherence_failures: a.shared_coherence_failures.load(Relaxed),
            shared_reach_flushed_bytes: a.shared_reach_flushed_bytes.load(Relaxed),
            shared_retire_flushed_bytes: a.shared_retire_flushed_bytes.load(Relaxed),
            shared_event_flushed_bytes: a.shared_event_flushed_bytes.load(Relaxed),
            shared_staging_flushed_bytes: a.shared_staging_flushed_bytes.load(Relaxed),
            shared_flush_nanos: a.shared_flush_nanos.load(Relaxed),
            shared_invalidate_nanos: a.shared_invalidate_nanos.load(Relaxed),
            submit_call_nanos: a.submit_call_nanos.load(Relaxed),
            submit_call_max_nanos: a.submit_call_max_nanos.load(Relaxed),
            pipeline_creation_nanos: a.pipeline_creation_nanos.load(Relaxed),
            pipeline_creation_max_nanos: a.pipeline_creation_max_nanos.load(Relaxed),
            pipeline_cache_hits: a.pipeline_cache_hits.load(Relaxed),
            pipeline_cache_misses: a.pipeline_cache_misses.load(Relaxed),
            translation_nanos: a.translation_nanos.load(Relaxed),
            render_translation_nanos: a.render_translation_nanos.load(Relaxed),
            fragment_lowerings: fragment_lowerings[0],
            fragment_lowering_nanos: fragment_lowerings[1],
            submit_calls_over_100_ms: a.submit_calls_over_100_ms.load(Relaxed),
            queue_lock_wait_nanos: a.queue_lock_wait_nanos.load(Relaxed),
            queue_lock_wait_max_nanos: a.queue_lock_wait_max_nanos.load(Relaxed),
            commit_to_scheduled: stage(Stage::CommitToScheduled),
            commit_to_scheduled_nanos: stage_nanos(Stage::CommitToScheduled),
            scheduled_to_gpu_start: stage(Stage::ScheduledToGpuStart),
            scheduled_to_gpu_start_nanos: stage_nanos(Stage::ScheduledToGpuStart),
            scheduled_to_gpu_start_behind_nanos: a.scheduled_behind_nanos.load(Relaxed),
            gpu_run: stage(Stage::GpuRun),
            gpu_run_nanos: stage_nanos(Stage::GpuRun),
            gpu_end_to_handler: stage(Stage::GpuEndToHandler),
            gpu_end_to_handler_nanos: stage_nanos(Stage::GpuEndToHandler),
            gpu_end_to_handler_steps_nanos: (a.handler_steps_nanos.each_ref())
                .map(|n| n.load(Relaxed)),
            gpu_end_to_handler_tail: a.handler_tail.load(Relaxed),
            gpu_end_to_handler_tail_steps_nanos: (a.handler_tail_steps_nanos.each_ref())
                .map(|n| n.load(Relaxed)),
            calibrations: a.calibrations.load(Relaxed),
            calibration_nanos: a.calibration_nanos.load(Relaxed),
            completion_pairings: a.completion_pairings.load(Relaxed),
            event_holds: (a.event_holds.each_ref()).map(|n| n.load(Relaxed)),
            held_starts: a.held_starts.load(Relaxed),
            held_start_gap_nanos: a.held_start_gap_nanos.load(Relaxed),
            held_for_room: a.held_for_room.load(Relaxed),
            passes: a.passes.load(Relaxed),
            barriers: causes.iter().sum(),
            pass_start_barriers: pass_start,
            pass_home_barriers: pass_home,
            blit_barriers: blit,
            dispatch_hazard_barriers: dispatch_hazard,
            dispatch_after_write_barriers: on_write,
            dispatch_write_after_read_barriers: on_read,
            dispatch_encoder_end_barriers: encoder_end,
            dispatch_pass_end_barriers: pass_end,
            dispatch_indirect_barriers: indirect,
            dispatch_unbound_barriers: unbound,
            dispatch_arena_piece_barriers: arena,
            dispatch_heap_barriers: heap,
            dispatch_other_barriers: rest,
            segment_end_barriers: segment_end,
            upload_barriers: upload,
            submit_barriers: a.submit_barriers.load(Relaxed),
            other_barriers: other,
            bytes_copied: a.bytes_copied.load(Relaxed),
            bytes_zeroed: a.bytes_zeroed.load(Relaxed),
            takes_from_free_ranges: a.takes_from_free_ranges.load(Relaxed),
            block_zero_fills: a.block_zero_fills.load(Relaxed),
            block_zero_fill_bytes: a.block_zero_fill_bytes.load(Relaxed),
            texture_clears: a.texture_clears.load(Relaxed),
            texture_clear_bytes: a.texture_clear_bytes.load(Relaxed),
            texture_clear_barriers: a.texture_clear_barriers.load(Relaxed),
            managed_over_releases: a.managed_over_releases.load(Relaxed),
            managed_over_release_copies: a.managed_over_release_copies.load(Relaxed),
            pipelines_created: a.pipelines_created.load(Relaxed),
            pipelines_linked: a.pipelines_linked.load(Relaxed),
            libraries_made: a.libraries_made.load(Relaxed),
            front_libraries_made: front[0],
            front_library_nanos: front[1],
            front_library_max_nanos: front[2],
            front_libraries_found: front[3],
            back_libraries_made: back[0],
            back_library_nanos: back[1],
            back_library_max_nanos: back[2],
            back_libraries_found: back[3],
            pipeline_link_nanos: links[0],
            pipeline_link_max_nanos: links[1],
            render_content_makes: contents[0],
            render_content_make_nanos: contents[1],
            render_content_make_max_nanos: contents[2],
            first_use_waits: a.first_use_waits.load(Relaxed),
            first_use_wait_nanos: a.first_use_wait_nanos.load(Relaxed),
            first_use_wait_max_nanos: a.first_use_wait_max_nanos.load(Relaxed),
            first_use_variant_waits: variant[0],
            first_use_variant_wait_nanos: variant[1],
            first_use_variant_wait_max_nanos: variant[2],
            first_use_line_waits: lines[0],
            first_use_line_wait_nanos: lines[1],
            first_use_line_wait_max_nanos: lines[2],
            first_use_point_waits: points[0],
            first_use_point_wait_nanos: points[1],
            first_use_point_wait_max_nanos: points[2],
            first_use_raster_waits: raster[0],
            first_use_raster_wait_nanos: raster[1],
            first_use_raster_wait_max_nanos: raster[2],
            first_use_unfinished_waits: unfinished[0],
            first_use_unfinished_wait_nanos: unfinished[1],
            first_use_unfinished_wait_max_nanos: unfinished[2],
            first_use_own_waits: own[0],
            first_use_own_wait_nanos: own[1],
            first_use_own_wait_max_nanos: own[2],
            made_ahead_variants: made_ahead[0],
            made_ahead_variant_nanos: made_ahead[1],
            word_pipelines_created: word_pipelines[0],
            word_pipeline_nanos: word_pipelines[1],
            finished_pipelines: finished[0],
            finished_pipeline_nanos: finished[1],
            failed_finishes: a.failed_finishes.load(Relaxed),
            blocks_made: a.blocks_made.load(Relaxed),
            block_bytes_made: a.block_bytes_made.load(Relaxed),
            consumer_allocations: a.consumer_allocations.load(Relaxed),
            consumer_allocation_nanos: a.consumer_allocation_nanos.load(Relaxed),
            consumer_allocation_max_nanos: a.consumer_allocation_max_nanos.load(Relaxed),
            maker_allocation_nanos: a.maker_allocation_nanos.load(Relaxed),
            texture_allocations: site(Site::Texture),
            texture_block_allocations: site(Site::TextureBlock),
            ring_block_allocations: site(Site::RingBlock),
            staging_region_allocations: site(Site::StagingRegion),
            zero_source_allocations: site(Site::ZeroSource),
            shared_take_allocations: site(Site::SharedTake),
            private_take_allocations: site(Site::PrivateTake),
            private_arena_allocations: site(Site::PrivateArena),
            maker_waits: a.maker_waits.load(Relaxed),
            maker_wait_max_nanos: a.maker_wait_max_nanos.load(Relaxed),
            maker_memory_calls: a.maker_memory_calls.load(Relaxed),
            maker_yields: a.maker_yields.load(Relaxed),
            maker_yield_nanos: a.maker_yield_nanos.load(Relaxed),
            unfreed_bytes_max: a.unfreed_bytes_max.load(Relaxed),
            shared_long_reuses: a.shared_long_reuses.load(Relaxed),
            private_long_reuses: a.private_long_reuses.load(Relaxed),
            allocations_mapped: a.allocations_mapped.load(Relaxed),
            allocations_mapped_on_takes: a.allocations_mapped_on_takes.load(Relaxed),
            allocation_map_refusals: a.allocation_map_refusals.load(Relaxed),
            dispatches_without_effects: a.dispatches_without_effects.load(Relaxed),
            private_arena_dispatches: a.private_arena_dispatches.load(Relaxed),
            emulated_simdgroup_dispatches: a.emulated_simdgroup_dispatches.load(Relaxed),
            partial_variant_whole_grids: a.partial_variant_whole_grids.load(Relaxed),
            partial_variant_ragged_grids: a.partial_variant_ragged_grids.load(Relaxed),
            translations_at_encode: a.translations_at_encode.load(Relaxed),
            translation_at_encode_nanos: a.translation_at_encode_nanos.load(Relaxed),
            translation_at_encode_max_nanos: a.translation_at_encode_max_nanos.load(Relaxed),
            extended_view_dispatches: a.extended_view_dispatches.load(Relaxed),
            level_field_commands: a.level_field_commands.load(Relaxed),
            private_arena_pieces: a.private_arena_pieces.load(Relaxed),
            private_arena_blocks: a.private_arena_blocks.load(Relaxed),
            translations: a.translations.load(Relaxed),
            translations_loaded: a.translations_loaded.load(Relaxed),
            render_records_read: a.render_records_read.load(Relaxed),
            render_records_stale: a.render_records_stale.load(Relaxed),
            word_contents: a.word_contents.load(Relaxed),
            heap_word_runs: a.heap_word_runs.load(Relaxed),
            tested_word_runs: a.tested_word_runs.load(Relaxed),
            depth_range_twins: a.depth_range_twins.load(Relaxed),
            viewport_twins: a.viewport_twins.load(Relaxed),
            pulled_twins: a.pulled_twins.load(Relaxed),
            creations_before_seed: a.creations_before_seed.load(Relaxed),
            pipeline_cache_looks_skipped: a.pipeline_cache_looks_skipped.load(Relaxed),
            pipeline_cache_lock_waits: a.pipeline_cache_lock_waits.load(Relaxed),
            pipeline_cache_lock_wait_nanos: a.pipeline_cache_lock_wait_nanos.load(Relaxed),
            pipeline_cache_lock_wait_max_nanos: a.pipeline_cache_lock_wait_max_nanos.load(Relaxed),
            cache_lookup_nanos: a.cache_lookup_nanos.load(Relaxed),
            cache_lookup_max_nanos: a.cache_lookup_max_nanos.load(Relaxed),
            cache_writes_dropped: a.cache_writes_dropped.load(Relaxed),
            pipeline_caches_replaced: a.pipeline_caches_replaced.load(Relaxed),
            kernel_makes_dropped: a.kernel_makes_dropped.load(Relaxed),
            pipeline_cache_writes_skipped: a.pipeline_cache_writes_skipped.load(Relaxed),
            cache_bytes_written: a.cache_bytes_written.load(Relaxed),
            ring_writes: a.ring_writes.load(Relaxed),
            pushes: a.pushes.load(Relaxed),
            pushes_held: a.pushes_held.load(Relaxed),
            bound_dispatches: a.bound_dispatches.load(Relaxed),
            address_dispatches: a.address_dispatches.load(Relaxed),
            buffer_sets_written: a.buffer_sets_written.load(Relaxed),
            buffer_sets_held: a.buffer_sets_held.load(Relaxed),
            upload_waits: a.upload_waits.load(Relaxed),
            staging_sleeps: a.staging_sleeps.load(Relaxed),
            synchronizations: a.synchronizations.load(Relaxed),
            commit_lock_wait_nanos: a.commit_lock_wait_nanos.load(Relaxed),
            commit_lock_wait_max_nanos: a.commit_lock_wait_max_nanos.load(Relaxed),
            longest_unsubmitted_nanos: unsubmitted.0,
            longest_unsubmitted_at: unsubmitted.1,
            longest_unsubmitted_cause: unsubmitted.2,
            over_copies: a.over_copies.load(Relaxed),
            over_copy_bytes: a.over_copy_bytes.load(Relaxed),
            over_copies_imported: a.over_copies_imported.load(Relaxed),
            over_copy_bytes_imported: a.over_copy_bytes_imported.load(Relaxed),
            over_copy_bytes_private: a.over_copy_bytes_private.load(Relaxed),
            over_copy_bytes_shared: a.over_copy_bytes_shared.load(Relaxed),
            over_copies_host_memory: over(OverCause::HostMemory)[0],
            over_copy_bytes_host_memory: over(OverCause::HostMemory)[1],
            over_copies_host_memory_restore: over(OverCause::HostMemoryRestore)[0],
            over_copy_bytes_host_memory_restore: over(OverCause::HostMemoryRestore)[1],
            over_copies_dma_buf: over(OverCause::DmaBuf)[0],
            over_copy_bytes_dma_buf: over(OverCause::DmaBuf)[1],
            over_copies_dma_bufs: over(OverCause::DmaBufs)[0],
            over_copy_bytes_dma_bufs: over(OverCause::DmaBufs)[1],
            over_copies_dedicated: over(OverCause::Dedicated)[0],
            over_copy_bytes_dedicated: over(OverCause::Dedicated)[1],
            over_copies_surface: over(OverCause::Surface)[0],
            over_copy_bytes_surface: over(OverCause::Surface)[1],
            over_copies_spilled: over(OverCause::Spilled)[0],
            over_copy_bytes_spilled: over(OverCause::Spilled)[1],
            over_copies_linear: over(OverCause::Linear)[0],
            over_copy_bytes_linear: over(OverCause::Linear)[1],
            over_copies_linear_features: over(OverCause::LinearFeatures)[0],
            over_copy_bytes_linear_features: over(OverCause::LinearFeatures)[1],
            over_copies_view_storage: over(OverCause::ViewStorage)[0],
            over_copy_bytes_view_storage: over(OverCause::ViewStorage)[1],
            over_copies_pitch: over(OverCause::Pitch)[0],
            over_copy_bytes_pitch: over(OverCause::Pitch)[1],
            over_copies_render_reach: over(OverCause::RenderReach)[0],
            over_copy_bytes_render_reach: over(OverCause::RenderReach)[1],
            over_copies_alignment: over(OverCause::Alignment)[0],
            over_copy_bytes_alignment: over(OverCause::Alignment)[1],
            over_copies_image_memory: over(OverCause::ImageMemory)[0],
            over_copy_bytes_image_memory: over(OverCause::ImageMemory)[1],
            over_copies_plane_layout: over(PLANE_LAYOUT)[0],
            over_copy_bytes_plane_layout: over(PLANE_LAYOUT)[1],
            over_copies_allocations: over(OverCause::Allocations)[0],
            over_copy_bytes_allocations: over(OverCause::Allocations)[1],
            over_copies_unkept_kind: unkept_kinds,
            over_copies_unkept_kind_host_memory: unkept(OverCause::HostMemory),
            over_copies_unkept_kind_host_memory_restore: unkept(OverCause::HostMemoryRestore),
            over_copies_unkept_kind_dma_buf: unkept(OverCause::DmaBuf),
            over_copies_unkept_kind_dma_bufs: unkept(OverCause::DmaBufs),
            over_copies_unkept_kind_dedicated: unkept(OverCause::Dedicated),
            over_copies_unkept_kind_surface: unkept(OverCause::Surface),
            over_copies_unkept_kind_spilled: unkept(OverCause::Spilled),
            over_copies_unkept_kind_linear: unkept(OverCause::Linear),
            over_copies_unkept_kind_linear_features: unkept(OverCause::LinearFeatures),
            over_copies_unkept_kind_view_storage: unkept(OverCause::ViewStorage),
            over_copies_unkept_kind_pitch: unkept(OverCause::Pitch),
            over_copies_unkept_kind_render_reach: unkept(OverCause::RenderReach),
            over_copies_unkept_kind_alignment: unkept(OverCause::Alignment),
            over_copies_unkept_kind_image_memory: unkept(OverCause::ImageMemory),
            over_copies_unkept_kind_plane_layout: unkept(PLANE_LAYOUT),
            over_copies_unkept_kind_allocations: unkept(OverCause::Allocations),
            attachment_read_copies: a.attachment_read_copies.load(Relaxed),
            attachment_read_copy_bytes: a.attachment_read_copy_bytes.load(Relaxed),
            attachment_read_copy_bytes_own_pixel: a
                .attachment_read_copy_bytes_own_pixel
                .load(Relaxed),
            attachment_read_copy_bytes_whole_texture: a
                .attachment_read_copy_bytes_whole_texture
                .load(Relaxed),
            attachment_read_copy_bytes_first_in_pass: a
                .attachment_read_copy_bytes_first_in_pass
                .load(Relaxed),
            attachment_read_copy_bytes_after_barrier: a
                .attachment_read_copy_bytes_after_barrier
                .load(Relaxed),
            attachment_read_copy_bytes_beyond_held: a
                .attachment_read_copy_bytes_beyond_held
                .load(Relaxed),
            resolve_copies: a.resolve_copies.load(Relaxed),
            resolve_copy_bytes: a.resolve_copy_bytes.load(Relaxed),
            plane_copies_in: a.plane_copies_in.load(Relaxed),
            plane_copy_in_bytes: a.plane_copy_in_bytes.load(Relaxed),
            plane_copies_out: a.plane_copies_out.load(Relaxed),
            plane_copy_out_bytes: a.plane_copy_out_bytes.load(Relaxed),
            attachment_loop_reads: a.attachment_loop_reads.load(Relaxed),
            attachment_in_place_reads: a.attachment_in_place_reads.load(Relaxed),
            colorless_attachment_reads: a.colorless_attachment_reads.load(Relaxed),
            in_pass_barriers: a.in_pass_barriers.load(Relaxed),
            unslotted_attachment_reads: a.unslotted_attachment_reads.load(Relaxed),
            unread_texture_declarations: a.unread_texture_declarations.load(Relaxed),
            allocations_freed: a.allocations_freed.load(Relaxed),
            submissions_during_frees: a.submissions_during_frees.load(Relaxed),
            submit_call_nanos_during_frees: a.submit_call_nanos_during_frees.load(Relaxed),
            shared_remade_after_frees: a.shared_remade_after_frees.load(Relaxed),
            private_remade_after_frees: a.private_remade_after_frees.load(Relaxed),
            idle_frees_by_age: std::array::from_fn(|at| a.idle_frees_by_age[at].load(Relaxed)),
            idle_frees_by_cause: {
                let [passed_over, quiet, short_of_memory, spilled, over_bound] =
                    std::array::from_fn(|at| a.idle_frees_by_cause[at].load(Relaxed));
                IdleFrees {
                    passed_over,
                    quiet,
                    short_of_memory,
                    spilled,
                    over_bound,
                }
            },
            idle_reuses_by_age: std::array::from_fn(|at| a.idle_reuses_by_age[at].load(Relaxed)),
            private_makes_by_len: std::array::from_fn(|at| {
                let [count, bytes] = &a.private_makes_by_len[at];
                LenMakes {
                    count: count.load(Relaxed),
                    bytes: bytes.load(Relaxed),
                }
            }),
            managed_bytes_captured: a.managed_bytes_captured.load(Relaxed),
            over_copies_captured: a.over_copies_captured.load(Relaxed),
            over_copies_draw_rows: a.over_copies_draw_rows.load(Relaxed),
            held_releases: a.held_releases.load(Relaxed),
            held_release_bytes: a.held_release_bytes.load(Relaxed),
            held_release_starts: a.held_release_starts.load(Relaxed),
            untimed_command_buffers: a.untimed_command_buffers.load(Relaxed),
            sampler_element_writes: a.sampler_element_writes.load(Relaxed),
            stamps_not_available: a.stamps_not_available.load(Relaxed),
            runtime_command_buffers: a.runtime_command_buffers.load(Relaxed),
            waits_behind_counter: a.waits_behind_counter.load(Relaxed),
            external_acquires: a.external_acquires.load(Relaxed),
            external_releases: a.external_releases.load(Relaxed),
            d3d11_plane_submissions: a.d3d11_plane_submissions.load(Relaxed),
            d3d11_plane_parts: a.d3d11_plane_parts.load(Relaxed),
            surfaces_in_place: a.surfaces_in_place.load(Relaxed),
            surfaces_copied: a.surfaces_copied.load(Relaxed),
            textures_in_place_over_imports: a.textures_in_place_over_imports.load(Relaxed),
            chroma_contents: a.chroma_contents.load(Relaxed),
            chroma_launches: a.chroma_launches.load(Relaxed),
            two_plane_contents: a.two_plane_contents.load(Relaxed),
            two_plane_launches: a.two_plane_launches.load(Relaxed),
            extended_contents: a.extended_contents.load(Relaxed),
            extended_content_nanos: a.extended_content_nanos.load(Relaxed),
            rows_contents: a.rows_contents.load(Relaxed),
            rows_contents_unrun: a.rows_contents_unrun.load(Relaxed),
            rows_dispatches: a.rows_dispatches.load(Relaxed),
            rows_content_nanos: a.rows_content_nanos.load(Relaxed),
            rows_content_max_nanos: a.rows_content_max_nanos.load(Relaxed),
            exported_blocks_addressed: a.exported_blocks_addressed.load(Relaxed),
            surface_waits: a.surface_waits.load(Relaxed),
            surface_wait_nanos: a.surface_wait_nanos.load(Relaxed),
            surface_wait_max_nanos: a.surface_wait_max_nanos.load(Relaxed),
            surface_wait_submissions: a.surface_wait_submissions.load(Relaxed),
            surface_release_waits: a.surface_release_waits.load(Relaxed),
            surface_release_merges: a.surface_release_merges.load(Relaxed),
            restoring_makes: a.restoring_makes.load(Relaxed),
            restoring_make_drain_nanos: a.restoring_make_drain_nanos.load(Relaxed),
            restoring_make_wait_nanos: a.restoring_make_wait_nanos.load(Relaxed),
            restoring_make_wait_submissions: a.restoring_make_wait_submissions.load(Relaxed),
            restoring_makes_shared: a.restoring_makes_shared.load(Relaxed),
            restoring_make_shared_wait_nanos: a.restoring_make_shared_wait_nanos.load(Relaxed),
            sparse_binds: a.sparse_binds.load(Relaxed),
            sparse_bind_reads: a.sparse_bind_reads.load(Relaxed),
            import_settles: a.import_settles.load(Relaxed),
            imports_held: a.imports_held.load(Relaxed),
            imports_held_max: a.imports_held_max.load(Relaxed),
            imports_held_bytes_max: a.imports_held_bytes_max.load(Relaxed),
            sparse_bind_pending_max_nanos: a.sparse_bind_pending_max_nanos.load(Relaxed),
            resolves: a.resolves.load(Relaxed),
            preprocess_regions_remade: a.preprocess_regions_remade.load(Relaxed),
            stage_fills: a.stage_fills.load(Relaxed),
            stage_fills_unwritten: a.stage_fills_unwritten.load(Relaxed),
            pipelines_from_stage_fills: a.pipelines_from_stage_fills.load(Relaxed),
            render_makes_past_kernel_bound: a.render_makes_past_kernel_bound.load(Relaxed),
            render_weight_past_kernel_bound_max: a
                .render_weight_past_kernel_bound_max
                .load(Relaxed),
            visibility_queries_split: a.visibility_queries_split.load(Relaxed),
            visibility_results_summed: a.visibility_results_summed.load(Relaxed),
            overlapping_copies_refused: a.overlapping_copies_refused.load(Relaxed),
            heap_moves: a.heap_moves.load(Relaxed),
            stencil_bit_draws: a.stencil_bit_draws.load(Relaxed),
            sample_copies: a.sample_copies.load(Relaxed),
            sample_interpolating_states: a.sample_interpolating_states.load(Relaxed),
            rendering_interrupts: a.rendering_interrupts.load(Relaxed),
            mesh_threadgroups_past_device: a.mesh_threadgroups_past_device.load(Relaxed),
            mesh_draws_launched: a.mesh_draws_launched.load(Relaxed),
            mesh_object_grids_whole: a.mesh_object_grids_whole.load(Relaxed),
            mesh_object_grids_in_pieces: a.mesh_object_grids_in_pieces.load(Relaxed),
            indirect_executions: a.indirect_executions.load(Relaxed),
            indirect_execution_commands: a.indirect_execution_commands.load(Relaxed),
            indirect_state_runs: a.indirect_state_runs.load(Relaxed),
            indirect_record_draws: a.indirect_record_draws.load(Relaxed),
            submit_retries: a.submit_retries.load(Relaxed),
            command_buffers_out_of_memory: a.command_buffers_out_of_memory.load(Relaxed),
            allocation_retries: a.allocation_retries.load(Relaxed),
            allocation_retries_made: a.allocation_retries_made.load(Relaxed),
            record_retries: a.record_retries.load(Relaxed),
            renderings_before_first_draw: a.renderings_before_first_draw.load(Relaxed),
            repeated_state_sets: a.repeated_state_sets.load(Relaxed),
            over_copies_before_clears: a.over_copies_before_clears.load(Relaxed),
            over_copy_bytes_before_clears: a.over_copy_bytes_before_clears.load(Relaxed),
            renderings_not_begun: a.renderings_not_begun.load(Relaxed),
            ycbcr_load_draws: a.ycbcr_load_draws.load(Relaxed),
            ycbcr_store_draws: a.ycbcr_store_draws.load(Relaxed),
            ycbcr_store_dispatches: a.ycbcr_store_dispatches.load(Relaxed),
            ycbcr_unstored_textures: a.ycbcr_unstored_textures.load(Relaxed),
            home_moves: a.home_moves.load(Relaxed),
            content_lookups_at_encode: a.content_lookups_at_encode.load(Relaxed),
            over_copy_batches: a.over_copy_batches.load(Relaxed),
            textures_copied_over_made: a.textures_copied_over_made.load(Relaxed),
            textures_copied_over_gone_copied_at_most_once: (a
                .textures_copied_over_gone_at_most_once)
                .load(Relaxed),
            textures_copied_over_gone_copied_2_to_10: a
                .textures_copied_over_gone_2_to_10
                .load(Relaxed),
            textures_copied_over_gone_copied_over_10: a
                .textures_copied_over_gone_over_10
                .load(Relaxed),
            tiled_fills: a.tiled_fills.load(Relaxed),
            tiled_fill_bytes: a.tiled_fill_bytes.load(Relaxed),
            takes: part(Part::Take),
            take_lock_waits: part(Part::TakeLock),
            take_makes: part(Part::TakeMake),
            take_maps: part(Part::TakeMap),
            take_unit_waits: part(Part::TakeWait),
            maker_makes: part(Part::MakerMake),
            zero_writes: part(Part::ZeroWrite),
            long_take_zero_writes: part(Part::LongTakeZeroWrite),
            export_makes: part(Part::ExportMake),
            export_allocations: part(Part::ExportAllocation),
            export_handles: part(Part::ExportHandle),
            export_claims: part(Part::ExportClaim),
            texture_place_lock_waits: part(Part::TexturePlaceLock),
            home_lock_waits: part(Part::HomeLock),
            image_creates: part(Part::ImageCreate),
            image_binds: part(Part::ImageBind),
            image_view_creates: part(Part::ImageViewCreate),
            surface_allocations: part(Part::SurfaceAllocation),
            surface_handles: part(Part::SurfaceHandle),
            texture_plans: part(Part::TexturePlan),
            texture_elements: part(Part::TextureElements),
        }
    }

    /// Holds a slot of [`Gauges::threads`] for the calling thread, a thread the runtime started,
    /// until the guard drops as it ends.
    pub(crate) fn thread_started(&self) -> ThreadSlot {
        let id = os_thread_id();
        let slot = (self.atomics.threads.iter())
            .position(|slot| slot.compare_exchange(0, id, Relaxed, Relaxed).is_ok());
        ThreadSlot {
            atomics: Arc::clone(&self.atomics),
            slot,
        }
    }

    /// No Metal counterpart: the live count of each kind of resource.
    pub fn gauges(&self) -> Gauges {
        let a = &self.atomics;
        let now = crate::host_time();
        let age = |since: &AtomicU64| match since.load(Relaxed) {
            0 => 0,
            since => now.saturating_sub(since),
        };
        Gauges {
            threads: std::array::from_fn(|slot| a.threads[slot].load(Relaxed)),
            handles_out: a.handles_out.load(Relaxed),
            buffers: a.buffers.load(Relaxed),
            textures: a.textures.load(Relaxed),
            samplers: a.samplers.load(Relaxed),
            lod_clamp_variants: a.lod_clamp_variants.load(Relaxed),
            level_elements: a.level_elements.load(Relaxed),
            pipelines: a.pipelines.load(Relaxed),
            kernels: a.kernels.load(Relaxed),
            kernel_variants: a.kernel_variants.load(Relaxed),
            word_pipelines: a.word_pipelines.load(Relaxed),
            libraries: a.libraries.load(Relaxed),
            word_texture_buffers: a.word_texture_buffers.load(Relaxed),
            rows_views: a.rows_views.load(Relaxed),
            chroma_textures: a.chroma_textures.load(Relaxed),
            two_plane_textures: a.two_plane_textures.load(Relaxed),
            kernel_entries: a.kernel_entries.load(Relaxed),
            texture_facts: a.texture_facts.load(Relaxed),
            render_contents: a.render_contents.load(Relaxed),
            attachment_views: a.attachment_views.load(Relaxed),
            command_buffers: a.command_buffers.load(Relaxed),
            descriptor_slots: a.descriptor_slots.load(Relaxed),
            blocks: a.blocks.load(Relaxed),
            allocations_in_use: a.allocations_in_use.load(Relaxed),
            ring_blocks: a.ring_blocks.load(Relaxed),
            events: a.events.load(Relaxed),
            device_samplers: a.device_samplers.load(Relaxed),
            spilled_bytes: a.spilled_bytes.load(Relaxed),
            managed_spilled_bytes: a.managed_spilled_bytes.load(Relaxed),
            host_bytes: a.host_bytes.load(Relaxed),
            shared_allocation_bytes: a.shared_allocation_bytes.load(Relaxed),
            private_allocation_bytes: a.private_allocation_bytes.load(Relaxed),
            shared_idle_bytes: a.shared_idle_bytes.load(Relaxed),
            private_idle_bytes: a.private_idle_bytes.load(Relaxed),
            shared_idle_age_nanos: age(&a.shared_idle_since),
            private_idle_age_nanos: age(&a.private_idle_since),
            shared_reserve_bytes: a.shared_reserve_bytes.load(Relaxed),
            private_reserve_bytes: a.private_reserve_bytes.load(Relaxed),
            shared_long_reused_bytes: a.shared_long_reused_bytes.load(Relaxed),
            private_long_reused_bytes: a.private_long_reused_bytes.load(Relaxed),
            staging_bytes: a.staging_bytes.load(Relaxed),
            stage_entries: a.stage_entries.load(Relaxed),
            stage_entry_bytes: a.stage_entry_bytes.load(Relaxed),
            pipeline_cache_bytes: a.pipeline_cache_bytes.load(Relaxed),
            shadows: a.shadows.load(Relaxed),
            shadow_bytes: a.shadow_bytes.load(Relaxed),
            resolve_images: a.resolve_images.load(Relaxed),
            resolve_image_bytes: a.resolve_image_bytes.load(Relaxed),
            render_passes: a.render_passes.load(Relaxed),
            framebuffers: a.framebuffers.load(Relaxed),
            plane_stand_ins: a.plane_stand_ins.load(Relaxed),
            plane_stand_in_bytes: a.plane_stand_in_bytes.load(Relaxed),
            ycbcr_float_images: a.ycbcr_float_images.load(Relaxed),
            ycbcr_float_image_bytes: a.ycbcr_float_image_bytes.load(Relaxed),
            textures_copied_over: a.textures_copied_over.load(Relaxed),
            recorder_command_buffers: a.recorder_command_buffers.load(Relaxed),
            idle_recorder_command_buffers: a.idle_recorder_command_buffers.load(Relaxed),
            timestamp_pools: a.timestamp_pools.load(Relaxed),
            occlusion_pools: a.occlusion_pools.load(Relaxed),
            buffer_set_pools: a.buffer_set_pools.load(Relaxed),
            input_set_pools: a.input_set_pools.load(Relaxed),
            second_plane_sets: a.second_plane_sets.load(Relaxed),
            imports: a.imports.load(Relaxed),
            exports: a.exports.load(Relaxed),
            surface_imports: a.surface_imports.load(Relaxed),
            surface_buffers: a.surface_buffers.load(Relaxed),
            over_imports: a.over_imports.load(Relaxed),
            texture_block_bytes: a.texture_block_bytes.load(Relaxed),
            texture_block_held_bytes: a.texture_block_held_bytes.load(Relaxed),
            texture_block_sparse_bytes: a.texture_block_sparse_bytes.load(Relaxed),
            texture_block_sparse_blocks: a.texture_block_sparse_blocks.load(Relaxed),
            private_take_held_bytes: a.private_take_held_bytes.load(Relaxed),
            private_take_bytes: a.private_take_bytes.load(Relaxed),
            private_take_sparse_bytes: a.private_take_sparse_bytes.load(Relaxed),
            private_take_sparse_allocations: a.private_take_sparse_allocations.load(Relaxed),
            private_units: a.private_units.load(Relaxed),
            private_unit_used_bytes: a.private_unit_used_bytes.load(Relaxed),
            texture_own_bytes: a.texture_own_bytes.load(Relaxed),
            shared_buffer_bytes: a.shared_buffer_bytes.load(Relaxed),
            private_buffer_bytes: a.private_buffer_bytes.load(Relaxed),
            shared_placed_bytes: a.shared_placed_bytes.load(Relaxed),
            private_placed_bytes: a.private_placed_bytes.load(Relaxed),
            import_bytes: a.import_bytes.load(Relaxed),
            export_bytes: a.export_bytes.load(Relaxed),
            surface_import_bytes: a.surface_import_bytes.load(Relaxed),
            releases_waiting: a.releases_waiting.load(Relaxed),
            managed_overs_released: a.managed_overs_released.load(Relaxed),
            unfreed_bytes: a.unfreed_bytes.load(Relaxed),
            frees_in_flight: a.frees_in_flight.load(Relaxed),
            unsubmitted_command_buffers: a.unsubmitted_command_buffers.load(Relaxed),
            releases_behind_unsubmitted: a.releases_behind_unsubmitted.load(Relaxed),
            indirect_command_buffers: a.indirect_command_buffers.load(Relaxed),
            preprocess_used_bytes: a.preprocess_used_bytes.load(Relaxed),
            preprocess_idle_bytes: a.preprocess_idle_bytes.load(Relaxed),
        }
    }
}

/// No Metal counterpart: cumulative counts since the device was made. The difference of two reads
/// is what happened between them, a frame's or a command buffer's.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    /// `vkQueueSubmit2` calls.
    pub submissions: u64,
    /// The `VkSubmitInfo2`s those calls passed: the command buffers of a submission that no event
    /// signal separates share one, and the upload shares the first.
    pub submit_infos: u64,
    /// `vkFlushMappedMemoryRanges` calls over Shared memory: one before each submission whose
    /// command buffers or copy-ins reach Shared memory, one before each invalidate
    /// ([`shared_invalidates`](Self::shared_invalidates)), and one after each `replace_region`
    /// through a staging span. Only a device whose Shared type is not host-coherent makes them; on
    /// one whose type is, this and the ten after it stay 0 (the runtime README, "Shared memory's
    /// coherence").
    pub shared_flushes: u64,
    /// The bytes those calls named, each range widened to whole multiples of the device's
    /// `nonCoherentAtomSize`.
    pub shared_flushed_bytes: u64,
    /// `vkInvalidateMappedMemoryRanges` calls over Shared memory, each after a flush of the same
    /// ranges: as a command buffer that may write Shared memory retires, before its status reads
    /// completed or its handlers run; before a shared event's value a GPU signal raised reaches
    /// the host, over every such command buffer in flight; and before `get_bytes` reads a staging
    /// span.
    pub shared_invalidates: u64,
    /// The bytes those calls named, widened as the flushes' are.
    pub shared_invalidated_bytes: u64,
    /// Of those calls of both kinds, the ones that did not return success
    /// (`VK_ERROR_OUT_OF_HOST_MEMORY` or `VK_ERROR_OUT_OF_DEVICE_MEMORY`): the work went on as
    /// it would after a success.
    pub shared_coherence_failures: u64,
    /// No Metal counterpart, the runtime's own measure: of
    /// [`shared_flushed_bytes`](Self::shared_flushed_bytes), those the flush before each
    /// submission named, over the Shared memory its command buffers reach (each buffer, buffer
    /// under a texture and heap block they keep, whole) and the bytes its Managed copy-ins read.
    ///
    /// This and the three after it count each flush's bytes once, at the point that made it, so
    /// they sum to [`shared_flushed_bytes`](Self::shared_flushed_bytes); a settle's flush counts
    /// at its settle's point. Every invalidate follows a settle's flush of the same ranges, so
    /// [`shared_invalidated_bytes`](Self::shared_invalidated_bytes) is
    /// [`shared_retire_flushed_bytes`](Self::shared_retire_flushed_bytes) and
    /// [`shared_event_flushed_bytes`](Self::shared_event_flushed_bytes), plus the part of
    /// [`shared_staging_flushed_bytes`](Self::shared_staging_flushed_bytes) that `get_bytes`
    /// settled. Both hold for a read made while no call is under way, and for the difference of
    /// two such reads.
    pub shared_reach_flushed_bytes: u64,
    /// No Metal counterpart, the runtime's own measure: of
    /// [`shared_flushed_bytes`](Self::shared_flushed_bytes), those the settle as each command
    /// buffer retires named, over what its commands may write, before its status reads completed
    /// or its handlers run; each is invalidated after its flush.
    pub shared_retire_flushed_bytes: u64,
    /// No Metal counterpart, the runtime's own measure: of
    /// [`shared_flushed_bytes`](Self::shared_flushed_bytes), those the settles before a shared
    /// event's value a GPU signal raised reaches the host named, each over what every command
    /// buffer then committed and not yet retired may write, once for each value seen above the
    /// last; each is invalidated after its flush.
    pub shared_event_flushed_bytes: u64,
    /// No Metal counterpart, the runtime's own measure: of
    /// [`shared_flushed_bytes`](Self::shared_flushed_bytes), those the runtime's own host
    /// accesses named: the staging span `Texture::replace_region` writes and the staging span
    /// `Texture::get_bytes` reads (flushed, then invalidated).
    pub shared_staging_flushed_bytes: u64,
    /// No Metal counterpart, the runtime's own measure: the nanoseconds of
    /// [`host_time`](crate::host_time) the `vkFlushMappedMemoryRanges` calls over Shared memory
    /// took, from each call to its return, in total: the time inside the driver, on the thread
    /// that made the call. A device whose Shared type is host-coherent makes none and reads no
    /// clock for them, so this and the one after it stay 0 there.
    pub shared_flush_nanos: u64,
    /// No Metal counterpart, the runtime's own measure: the nanoseconds of
    /// [`host_time`](crate::host_time) the `vkInvalidateMappedMemoryRanges` calls over Shared
    /// memory took, from each call to its return, in total, as
    /// [`shared_flush_nanos`](Self::shared_flush_nanos) counts the flushes'.
    pub shared_invalidate_nanos: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) those calls took, from each call to
    /// its return, in total: the time inside the driver, which a driver may spend holding the call
    /// while another thread is inside a memory call
    /// ([`submissions_during_frees`](Self::submissions_during_frees)). The wait for the queue's
    /// lock before them is [`queue_lock_wait_nanos`](Self::queue_lock_wait_nanos).
    pub submit_call_nanos: u64,
    /// The longest such call, in nanoseconds; a maximum since the device was made, so the
    /// difference of two reads does not apply to it.
    pub submit_call_max_nanos: u64,
    /// Those calls longer than 100 ms.
    pub submit_calls_over_100_ms: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the submit thread waited for the
    /// runtime's queue lock before a submission's `vkQueueSubmit2` calls, in total: one wait a
    /// submission, whose calls then hold the lock. A sparse bind of an import takes the lock too.
    /// The lock is also [`Device::with_present_queue`](crate::Device::with_present_queue)'s, on
    /// every device, so a wait here is also the submit thread's wait behind the consumer's
    /// presents.
    pub queue_lock_wait_nanos: u64,
    /// The longest such wait, in nanoseconds; a maximum since the device was made, so the
    /// difference of two reads does not apply to it.
    pub queue_lock_wait_max_nanos: u64,
    /// Command buffers by the span from their commit to their scheduling, in nanoseconds of
    /// [`host_time`](crate::host_time), in 23 buckets of powers of two: bucket 0 counts spans
    /// under 2 us, bucket `i` from 1 to 21 spans from 2^i us to under 2^(i+1) us, and bucket 22
    /// spans of 2^22 us (about 4.19 s) or more. The span runs from the host time at the commit to
    /// the [`kernel_end_time`](crate::CommandBuffer::kernel_end_time): its last segment joining a
    /// submission, passed to `vkQueueSubmit2` at once or held in its queue's group, or for one
    /// that presents a drawable, just before that call. Counted as each is scheduled; one that ends
    /// unscheduled counts none.
    pub commit_to_scheduled: [u64; STAGE_BUCKETS],
    /// The spans [`commit_to_scheduled`](Self::commit_to_scheduled) counts, summed, in
    /// nanoseconds.
    pub commit_to_scheduled_nanos: u64,
    /// Command buffers with GPU times, those that completed and those that ended with an error,
    /// by the span from their
    /// [`kernel_end_time`](crate::CommandBuffer::kernel_end_time) to their
    /// [`gpu_start_time`](crate::CommandBuffer::gpu_start_time), in the buckets of
    /// [`commit_to_scheduled`](Self::commit_to_scheduled); 0 where the GPU start is placed before
    /// the kernel end, as for one whose first commands went before an event wait among them. For
    /// one that presents, the span holds its `vkQueueSubmit2` calls. Counted on the
    /// completion thread as each retires, before its handlers run; one without GPU times counts
    /// none here or in the two below, and nor does one with nothing for the GPU whose submission
    /// is a Managed buffer's copy-in: the copy's GPU run is the runtime's own
    /// ([`runtime_command_buffers`](Self::runtime_command_buffers)), and its handlers wait for it.
    pub scheduled_to_gpu_start: [u64; STAGE_BUCKETS],
    /// The spans [`scheduled_to_gpu_start`](Self::scheduled_to_gpu_start) counts, summed, in
    /// nanoseconds.
    pub scheduled_to_gpu_start_nanos: u64,
    /// Of [`scheduled_to_gpu_start_nanos`](Self::scheduled_to_gpu_start_nanos), the nanoseconds
    /// under the GPU span of another of the program's command buffers the completion thread
    /// retired before this one, among the latest 128 retired with both timestamps, each placed on
    /// the host clock and merged where they overlap. The rest of the span lies under none of them;
    /// the time the GPU ran the runtime's own command buffers in it (the uploads and copy-ins of
    /// [`runtime_command_buffers`](Self::runtime_command_buffers), which are not timed) is there.
    pub scheduled_to_gpu_start_behind_nanos: u64,
    /// The same command buffers by their GPU run: the span from their
    /// [`gpu_start_time`](crate::CommandBuffer::gpu_start_time) to their
    /// [`gpu_end_time`](crate::CommandBuffer::gpu_end_time), their two timestamps' own span, in
    /// the buckets of [`commit_to_scheduled`](Self::commit_to_scheduled); 0 for one with nothing
    /// for the GPU.
    pub gpu_run: [u64; STAGE_BUCKETS],
    /// The spans [`gpu_run`](Self::gpu_run) counts, summed, in nanoseconds.
    pub gpu_run_nanos: u64,
    /// The same command buffers by the span from their
    /// [`gpu_end_time`](crate::CommandBuffer::gpu_end_time) to the host time their handlers
    /// begin, whether they have any or not, in the buckets of
    /// [`commit_to_scheduled`](Self::commit_to_scheduled). The completion thread retires a
    /// round's command buffers in order, so the span holds the earlier ones' retirements and
    /// handlers in the round.
    pub gpu_end_to_handler: [u64; STAGE_BUCKETS],
    /// The spans [`gpu_end_to_handler`](Self::gpu_end_to_handler) counts, summed, in
    /// nanoseconds.
    pub gpu_end_to_handler_nanos: u64,
    /// Those spans split at the completion thread's steps, summed, in nanoseconds: 0, from the
    /// GPU end to the host time the thread saw the completion (its wait's return and its read of
    /// the progress semaphore); 1, from then to its read of the round's timestamps (the submit
    /// thread told of the completion); 2, that read; 3, a calibration, where the round read one
    /// ([`calibrations`](Self::calibrations)); 4, the retirements before this one in the round,
    /// the command buffers', uploads' and copy-ins', their handlers included; 5, its own
    /// retirement until its handlers begin. Each step is the span between its two host times, 0
    /// where the later comes first, so the six add up to the span wherever the GPU end is no
    /// later than the time the thread saw it.
    pub gpu_end_to_handler_steps_nanos: [u64; HANDLER_STEPS],
    /// Of the command buffers [`gpu_end_to_handler`](Self::gpu_end_to_handler) counts, those whose
    /// span is 1,024 us or more (its buckets 10 and above).
    pub gpu_end_to_handler_tail: u64,
    /// Their spans split at the steps of
    /// [`gpu_end_to_handler_steps_nanos`](Self::gpu_end_to_handler_steps_nanos), summed, in
    /// nanoseconds.
    pub gpu_end_to_handler_tail_steps_nanos: [u64; HANDLER_STEPS],
    /// Calibrations of the GPU's clock against the host's, on a device with clock calibration
    /// (`vkGetCalibratedTimestampsKHR` calls, or the EXT's): one as the device starts, then one
    /// at a completion once 100 ms have passed since the last. 0 on a device without it.
    pub calibrations: u64,
    /// Those calls' time, summed, in nanoseconds of [`host_time`](crate::host_time).
    pub calibration_nanos: u64,
    /// Pairings of the GPU's clock with the host's taken at a completion, on a device without
    /// clock calibration: the latest end timestamp of the command buffers the completion thread
    /// saw complete together, with the host time it saw them, taken at the first completion, then
    /// at a completion once 100 ms have passed since the last
    /// ([`CommandBuffer::gpu_start_time`](crate::CommandBuffer::gpu_start_time)). 0 on a device
    /// with it.
    pub completion_pairings: u64,
    /// Segments the submit thread held for an event's value that neither the host had set nor a
    /// signal submitted to the driver promised: a value the host sets later, or one a command
    /// buffer not yet submitted signals. A wait whose signal is submitted is not held: it goes to
    /// the driver with its segment's submission. By the span from when the submit thread, with
    /// nothing left to stage, found the segment waiting, to its staging once the value was set or
    /// its signal submitted, in the buckets of
    /// [`commit_to_scheduled`](Self::commit_to_scheduled). Counted as each is staged; one that
    /// ends unstaged counts none.
    pub event_holds: [u64; STAGE_BUCKETS],
    /// Submissions of a group that a queue held, without room for it on the device's `VkQueue` as
    /// the submit thread finished a pass (the README's "Queues, command buffers and events"), and
    /// that went once a completion left room: counted as each goes, before its `vkQueueSubmit2`
    /// calls. A group that goes without room (at an event's signal, a host wait or
    /// [`CommandQueue::send_now`](crate::CommandQueue::send_now)) counts none, and so does a
    /// command buffer sent at once.
    pub held_starts: u64,
    /// The GPU's nanoseconds, in total, from the latest end of the command buffers submitted
    /// before each of those submissions to the start of its own first, where the start is the
    /// later: on their timestamps as the GPU wrote them, the end of every command buffer that
    /// completed with both and the start of the first of the submission's that did, their span
    /// in `timestampPeriod`s. It holds the run of the uploads the submission carries ahead of its
    /// command buffers. Counted on the completion thread as that command buffer retires, before
    /// its handlers run; a submission with no such command buffer, or with none before it,
    /// counts none.
    pub held_start_gap_nanos: u64,
    /// Command buffers scheduled while their queue held them, not yet in a group, for room on the
    /// device's `VkQueue`: behind a group held that they could not join, so a command buffer of
    /// another queue committed after them could go first. Counted as each is scheduled, its
    /// scheduled handlers run as in a group. No Metal counterpart: Metal keeps no such room.
    pub held_for_room: u64,
    /// Encoders recorded: compute, blit and render.
    pub passes: u64,
    /// Pipeline-barrier commands recorded into command buffers' work: one at the end of each
    /// segment with commands and of each upload, one before a dispatch at a hazard, one owed by an
    /// encoder that wrote or a memory barrier call, recorded before the next command, two around
    /// each blit copy, fill and synchronize copy, and two around each render pass, the first of
    /// each pair paying what is owed, with one inside a render pass at a memory barrier after a
    /// draw that wrote memory, one at a draw that moves an attachment's image to the feedback
    /// layout, one at a draw that reads an attachment after a memory barrier owed to it, and two
    /// around the copies a draw that reads an attachment makes into its image's shadow
    /// ([`attachment_read_copies`](Self::attachment_read_copies)), or the clear of the shadow that
    /// stands for a copy of what its pass cleared, and one inside the rendering before a draw that
    /// reads a colour attachment in place, or through the feedback loop at its fragments' own
    /// pixels, after draws Metal orders before it, or in place after the clear its rendering began
    /// with, or that writes a colour a draw which wrote none read so
    /// ([`in_pass_barriers`](Self::in_pass_barriers)). Any other draw takes none. The
    /// hand-overs of memory another API shares are the runtime's own command buffers' barriers
    /// ([`external_acquires`](Self::external_acquires),
    /// [`external_releases`](Self::external_releases)). An upload adds one where it moves new
    /// textures' images to their home layouts, one more after the zeroing of those it zeroes
    /// ([`texture_clear_barriers`](Self::texture_clear_barriers)), two around each copy between a
    /// texture's image and a staging region or a named buffer (`replaceRegion` and `getBytes`), and
    /// one before a zero fill of bytes an earlier fill of the upload wrote (a new buffer's zeroed
    /// bytes, or a range [`Device::zero_block_range`](crate::Device::zero_block_range) zeroes).
    /// Each counts in one of the seven causes below, whose sum this is.
    pub barriers: u64,
    /// Of [`barriers`](Self::barriers), the first barrier of each render pass, before it: it pays
    /// what is owed and moves the attachments from their home layouts to the pass's (none where the
    /// pass opens its command buffer or follows a blit, or an earlier barrier that no command came
    /// after, and moves nothing, where a copy or a move its first draw needs goes ahead of it and
    /// leaves nothing to move, or where the pass neither begins a rendering nor resolves an image
    /// directly).
    pub pass_start_barriers: u64,
    /// Of [`barriers`](Self::barriers), the barrier at a render pass's end that moves its
    /// attachments back to their home layouts. A pass that moves none home owes its barrier: the
    /// next command's own barrier pays it, counted in that command's cause, or the segment's end.
    pub pass_home_barriers: u64,
    /// Of [`barriers`](Self::barriers), those of blit commands: the two around each copy,
    /// synchronize copy and indirect command buffer reset, the two around a run of fills of one
    /// buffer that no alias or texture copy interrupts (further fills of the run record none), one
    /// between two slabs of a copy between textures, and a mipmap chain's, one a level. The first
    /// of a command's two is not recorded behind the second of the command before it, nor where it
    /// opens its command buffer, unless it moves an image: N in a row record N + 1.
    pub blit_barriers: u64,
    /// Of [`barriers`](Self::barriers), those a dispatch records before it: at a hazard with an
    /// earlier dispatch of its encoder, or paying one an earlier command owed (an encoder that
    /// wrote, a memory barrier call, a write through an address outside a dispatch's resources, a
    /// render pass that moved nothing home, a release to another API). Each counts in one of the
    /// nine sources below, whose sum this is: where it has several, in the dependency on a write
    /// or on a read where the dispatch has one at its resources' level, and otherwise in the first
    /// of the other seven, in their order.
    pub dispatch_hazard_barriers: u64,
    /// Of [`dispatch_hazard_barriers`](Self::dispatch_hazard_barriers), those where the dispatch
    /// reads or writes a resource of its own (not through a heap's or a surface's one id) that a
    /// command since the last barrier wrote.
    pub dispatch_after_write_barriers: u64,
    /// Of those, the ones where the dispatch writes such a resource that a command since the last
    /// barrier read, and none wrote.
    pub dispatch_write_after_read_barriers: u64,
    /// Of those, the ones owed by an encoder that wrote anything, paid by the next encoder's first
    /// dispatch, which has neither dependency.
    pub dispatch_encoder_end_barriers: u64,
    /// Of those, the ones owed by a render pass that moved nothing home, or that copied a resolve
    /// into a buffer, paid by a dispatch with neither dependency.
    pub dispatch_pass_end_barriers: u64,
    /// Of those, the ones before an indirect dispatch whose arguments buffer, or its heap, a
    /// dispatch wrote since the last barrier that reached indirect argument reads, or may have
    /// through an address outside every resource or, before a barrier owed to every write
    /// ([`ComputeCommandEncoder::memory_barrier`](crate::ComputeCommandEncoder::memory_barrier), an
    /// encoder's end) that a direct dispatch paid, through another buffer over the same bytes.
    pub dispatch_indirect_barriers: u64,
    /// Of those, the ones for an access through an address outside every resource: a read after
    /// a write, a write after any access, a write of a resource after such a read, or the barrier
    /// such a write owes the next dispatch.
    pub dispatch_unbound_barriers: u64,
    /// Of those, the ones before each piece of a dispatch split for its Private-arena slots but
    /// the first in a block taken new: the piece reuses slots an earlier command may have used.
    pub dispatch_arena_piece_barriers: u64,
    /// Of those, the ones at a conflict between two resources of one heap whose bytes meet, or
    /// whose bytes the hazard sets no longer tell apart as more than 32 accesses of heap resources
    /// went before them since the last barrier; or between an exported surface's buffer and
    /// planes.
    pub dispatch_heap_barriers: u64,
    /// Of those, the rest: owed by a memory barrier call, a release to another API, or a
    /// concurrent encoder after commands that touched resources, and paid by a dispatch with
    /// neither dependency.
    pub dispatch_other_barriers: u64,
    /// Of [`barriers`](Self::barriers), the one that ends each segment with commands of a command
    /// buffer, paying what is owed.
    pub segment_end_barriers: u64,
    /// Of [`barriers`](Self::barriers), those in the device's uploads and in Managed buffers'
    /// copy-ins: new textures' moves home and those after their zeroing
    /// ([`texture_clear_barriers`](Self::texture_clear_barriers)), the two around each staging copy
    /// (`replaceRegion` and `getBytes`), a heap texture's move before a host write, the acquires of
    /// exported blocks and surfaces, an exported surface's planes' moves at its making, before its
    /// release, Direct3D 11 planes' hand-overs, those between zero fills that
    /// meet, a new indirect command buffer's, the two around each side of the copies of textures
    /// over a buffer an upload or a copy-in carries, each upload's end, and a copy-in's where it
    /// copies no texture.
    pub upload_barriers: u64,
    /// Of [`barriers`](Self::barriers), the rest: those inside a render pass (a memory barrier
    /// after a draw that wrote memory, a move to the feedback layout, the two around an attachment
    /// read's shadow copies or the clear of its shadow, an execution count's, heap textures'
    /// moves), the two around each side of the copies between a texture over a buffer and its
    /// image of its own in a command buffer, heap textures' moves before a command or ahead of a
    /// segment, a drawable's move home recorded by
    /// [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable), each release
    /// of a block or a surface to another API, the move of a pass's
    /// plane stand-ins to the attachment layout after their copies in
    /// ([`plane_copies_in`](Self::plane_copies_in)), the in-pass barriers of in-place reads and
    /// of reads through the feedback loop at the fragments' own pixels
    /// ([`in_pass_barriers`](Self::in_pass_barriers)), and a two-plane RGB or converted
    /// attachment's (`RGB8_444_2P`, `RGB8_420_2P`, `YCBCR8_420_2P`, `YCBCR8_444_2P` or
    /// `YCBCR10_420_2P` held as its planes): the one after its load's draw into its image of
    /// floats ([`ycbcr_load_draws`](Self::ycbcr_load_draws)) or after the clear of the band past a
    /// smaller attachment of the pass, each before the pass's rendering, the two that move a
    /// two-plane RGB attachment's planes to the attachment layout and back around its store's
    /// draws ([`ycbcr_store_draws`](Self::ycbcr_store_draws)), where a plane's home is
    /// shader-read-only. A converted attachment's planes are at home in the general layout, where
    /// its store's dispatch writes them, and take none.
    pub other_barriers: u64,
    /// Of [`upload_barriers`](Self::upload_barriers), those the submit thread records as it
    /// sends a submission: the moves home of the textures its uploads keep (with the saves and
    /// write-backs around those in place over host memory's import), a barrier between two of its
    /// uploads whose zero fills meet, the two around each side of the copies of textures over a
    /// buffer its leading upload carries, the end of its last upload, and in uploads of their own,
    /// the hand-overs of memory another API shares and the moves of a command buffer withdrawn
    /// from it. The barrier after the zeroing of the textures it moves home counts in
    /// [`texture_clear_barriers`](Self::texture_clear_barriers) and not here. Which submission
    /// takes an upload follows the grouping of command buffers into submissions, which depends on
    /// completions, so two runs of one program may count these differently; the rest of
    /// [`barriers`](Self::barriers), less `texture_clear_barriers`, are those recorded at the
    /// program's calls.
    pub submit_barriers: u64,
    /// Bytes the runtime copied for a call: `replace_region` and `get_bytes` staging, the copies
    /// between a texture over a buffer and its image of its own
    /// ([`over_copy_bytes`](Self::over_copy_bytes)), the copies of attachments' images into their
    /// shadows ([`attachment_read_copy_bytes`](Self::attachment_read_copy_bytes)), the copies of
    /// resolve images into buffers ([`resolve_copy_bytes`](Self::resolve_copy_bytes)), and the
    /// copies between marked surface planes and their stand-ins
    /// ([`plane_copy_in_bytes`](Self::plane_copy_in_bytes),
    /// [`plane_copy_out_bytes`](Self::plane_copy_out_bytes)). A blit's own copy, and a
    /// synchronize's, is the program's and is not counted.
    pub bytes_copied: u64,
    /// Bytes of new buffers zeroed: [`Device::new_buffer`](crate::Device::new_buffer)'s from its
    /// `zero_from` to the buffer's end, and a Managed buffer's device copy's past its copied bytes
    /// ([`Device::new_managed_buffer`](crate::Device::new_managed_buffer)).
    pub bytes_zeroed: u64,
    /// Takes carved from a free range of an allocation already made: under the pool's lock, with
    /// no Vulkan call and no call to the consumer's hook. A take that no free range fits makes an
    /// allocation instead ([`consumer_allocations`](Self::consumer_allocations),
    /// [`allocations_mapped_on_takes`](Self::allocations_mapped_on_takes)).
    pub takes_from_free_ranges: u64,
    /// Zero fills the consumer asked of Private blocks
    /// ([`Device::zero_block_range`](crate::Device::zero_block_range)).
    pub block_zero_fills: u64,
    /// The bytes of those fills.
    pub block_zero_fill_bytes: u64,
    /// New textures' images zeroed in their moves home, as a texture the runtime places reads
    /// zero until written ([`Device::new_texture`](crate::Device::new_texture) and
    /// [`Device::new_texture_for_views`](crate::Device::new_texture_for_views)): each image's one
    /// clear of every subresource, or its copies from the zero source where its format takes no
    /// clear, on every device.
    pub texture_clears: u64,
    /// The bytes of memory of those images.
    pub texture_clear_bytes: u64,
    /// The barriers that move new textures' images home after their zeroing: one for each upload
    /// that zeroed any ([`texture_clears`](Self::texture_clears)), however many it zeroed, also
    /// counted in [`barriers`](Self::barriers).
    pub texture_clear_barriers: u64,
    /// `VkPipeline`s created, each counted as its `vkCreateComputePipelines` or
    /// `vkCreateGraphicsPipelines` call returns it: a state's main pipeline, which its
    /// `finish_pipeline` makes for a content the device does not hold
    /// ([`finished_pipelines`](Self::finished_pipelines)), or its creation for a kernel past the
    /// stage bound, one a `prepare_dispatch` call makes, or one a first use makes
    /// ([`first_use_waits`](Self::first_use_waits)). A state of a content the device holds makes
    /// none, a call still inside the driver is not counted yet, and one that failed is not counted.
    pub pipelines_created: u64,
    /// No Metal counterpart: of the [`pipelines_created`](Self::pipelines_created), the render
    /// contents' `VkPipeline`s linked from graphics pipeline libraries
    /// ([`libraries_made`](Self::libraries_made)), each with no link-time optimization: every
    /// render content's `VkPipeline` on a device with the libraries
    /// (`floor::Capabilities::pipeline_libraries`), none elsewhere.
    pub pipelines_linked: u64,
    /// No Metal counterpart: graphics pipeline libraries made, each a front (a render content's
    /// vertex input interface and pre-rasterization shaders for one topology class under one depth
    /// clip and fill mode) or a back (its fragment shader and fragment output interface) that the
    /// content's linked `VkPipeline`s share ([`Gauges::libraries`]). Not counted in
    /// [`pipelines_created`](Self::pipelines_created); each make's time is in
    /// [`pipeline_creation_nanos`](Self::pipeline_creation_nanos), and again by its part's
    /// ([`front_library_nanos`](Self::front_library_nanos),
    /// [`back_library_nanos`](Self::back_library_nanos)).
    pub libraries_made: u64,
    /// No Metal counterpart: of the [`libraries_made`](Self::libraries_made), the fronts: a render
    /// content's vertex input interface and pre-rasterization shaders, which a `VkPipeline`'s make
    /// made because the content held none of its class, depth clip mode and fill mode (a content
    /// without a fragment function holds its fragment shader state there too).
    pub front_libraries_made: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`front_libraries_made`](Self::front_libraries_made) took, in total, each from its create
    /// info's building to its `vkCreateGraphicsPipelines` call's return, the take of the device's
    /// pipeline cache between them (which waits only while the device's start makes the cache); a
    /// create that failed is not counted here.
    pub front_library_nanos: u64,
    /// The longest of the [`front_libraries_made`](Self::front_libraries_made), in nanoseconds; a
    /// maximum since the device was made, so the difference of two reads does not apply to it.
    pub front_library_max_nanos: u64,
    /// No Metal counterpart: the makes of a linked `VkPipeline` that took their front made: by an
    /// earlier make, or by a make in flight on another thread that this one waited for. A
    /// `VkPipeline`'s make takes its front first, then its back, so each make counts its front
    /// once, in [`front_libraries_made`](Self::front_libraries_made) or here, where the front's
    /// make did not fail.
    pub front_libraries_found: u64,
    /// No Metal counterpart: of the [`libraries_made`](Self::libraries_made), the backs: a render
    /// content's fragment shader and fragment output interface (its output interface alone for a
    /// content without a fragment function), which a `VkPipeline`'s make made because the content
    /// held none for its sample positions.
    pub back_libraries_made: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`back_libraries_made`](Self::back_libraries_made) took, in total, as
    /// [`front_library_nanos`](Self::front_library_nanos) counts the fronts'.
    pub back_library_nanos: u64,
    /// The longest of the [`back_libraries_made`](Self::back_libraries_made), in nanoseconds; a
    /// maximum since the device was made.
    pub back_library_max_nanos: u64,
    /// No Metal counterpart: the makes of a linked `VkPipeline` that took their back made, as
    /// [`front_libraries_found`](Self::front_libraries_found) counts the fronts: each make whose
    /// front it took counts its back once, here or in
    /// [`back_libraries_made`](Self::back_libraries_made), where the back's make did not fail.
    pub back_libraries_found: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`pipelines_linked`](Self::pipelines_linked) took, in total, each its take of the device's
    /// pipeline cache and its `vkCreateGraphicsPipelines` call; a link that failed is not counted
    /// here.
    pub pipeline_link_nanos: u64,
    /// The longest of the [`pipelines_linked`](Self::pipelines_linked), in nanoseconds; a maximum
    /// since the device was made.
    pub pipeline_link_max_nanos: u64,
    /// No Metal counterpart: the makes of render contents the device's map of contents did not
    /// hold, made or refused: a render pipeline state's creation's
    /// ([`Device::new_render_pipeline_state`](crate::Device::new_render_pipeline_state)), a
    /// content made at encode ([`translations_at_encode`](Self::translations_at_encode)), a
    /// depth range, viewport or pulled twin ([`depth_range_twins`](Self::depth_range_twins),
    /// [`viewport_twins`](Self::viewport_twins), [`pulled_twins`](Self::pulled_twins)), and a mesh render
    /// pipeline state's at each creation
    /// ([`Device::new_mesh_render_pipeline_state`](crate::Device::new_mesh_render_pipeline_state)).
    /// A content's make is everything before its first `VkPipeline`: the translator's calls (also
    /// in [`translation_nanos`](Self::translation_nanos)), the cache directory's lookups
    /// (in [`cache_lookup_nanos`](Self::cache_lookup_nanos)), the
    /// specialization of its stages and their shader modules.
    pub render_content_makes: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`render_content_makes`](Self::render_content_makes) took, in total, each on the thread that
    /// made it.
    pub render_content_make_nanos: u64,
    /// The longest of the [`render_content_makes`](Self::render_content_makes), in nanoseconds; a
    /// maximum since the device was made.
    pub render_content_make_max_nanos: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the `vkCreateComputePipelines` and
    /// `vkCreateGraphicsPipelines` calls took, from each call to its return, in total, those that
    /// failed among them: the driver's side of a pipeline's make. Calls on several threads at once
    /// each count their own time, so where they overlap the total passes the time that went by.
    pub pipeline_creation_nanos: u64,
    /// No Metal counterpart: the longest of those calls, in nanoseconds, a compute or a graphics
    /// pipeline's, a graphics pipeline library's and a link's included, one that failed too: the
    /// driver's longest single pipeline make. A maximum since the device was made, so the
    /// difference of two reads does not apply to it.
    pub pipeline_creation_max_nanos: u64,
    /// No Metal counterpart: of those calls, the ones that made their pipeline and whose creation
    /// feedback (`VkPipelineCreationFeedbackCreateInfo`, which each call chains, Vulkan 1.3's)
    /// the driver marked valid and set
    /// `VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT` in: the driver found the
    /// pipeline in the cache the call named (the device's one `VkPipelineCache`, or for a kernel
    /// past the stage bound the cache of its own entry) and skipped most of the make's work. A
    /// call whose feedback the driver left invalid counts here and in
    /// [`pipeline_cache_misses`](Self::pipeline_cache_misses) not at all, so the two may sum to
    /// fewer than the pipelines and libraries made; and Vulkan asks a driver to set the bit only
    /// where it can ("should"), so a driver may count every call as a miss.
    pub pipeline_cache_hits: u64,
    /// No Metal counterpart: of those calls, the ones that made their pipeline and whose creation
    /// feedback the driver marked valid without the cache-hit bit: makes the driver did not take
    /// from the cache the call named, as [`pipeline_cache_hits`](Self::pipeline_cache_hits)
    /// counts the ones it took.
    pub pipeline_cache_misses: u64,
    /// First-use waits: encoding calls that waited while the `VkPipeline` they needed was made,
    /// for a workgroup size (a threadgroup size, or the tile of an image-only kernel's grid more
    /// than one deep) or threadgroup memory lengths no state of the kernel's content had run with
    /// before, for a render content's first draw of lines or of points, or under the depth
    /// clip mode `Clamp` or the triangle fill mode `Lines`, for a state's main pipeline
    /// before its `finish_pipeline` had made it
    /// ([`first_use_unfinished_waits`](Self::first_use_unfinished_waits)), or for a kernel or a
    /// draw of the runtime's own ([`first_use_own_waits`](Self::first_use_own_waits)).
    pub first_use_waits: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the first-use waits took, in total.
    pub first_use_wait_nanos: u64,
    /// The longest first-use wait, in nanoseconds; a maximum since the device was made, so the
    /// difference of two reads does not apply to it.
    pub first_use_wait_max_nanos: u64,
    /// Of the [`first_use_waits`](Self::first_use_waits), those for a compute kernel's pipeline
    /// made on the encoding thread for a workgroup size, threadgroup memory lengths or tiles none
    /// of its states had run with (`vkCreateComputePipelines`).
    pub first_use_variant_waits: u64,
    /// The nanoseconds of the [`first_use_variant_waits`](Self::first_use_variant_waits), in
    /// total.
    pub first_use_variant_wait_nanos: u64,
    /// The longest of the [`first_use_variant_waits`](Self::first_use_variant_waits), in
    /// nanoseconds; a maximum since the device was made.
    pub first_use_variant_wait_max_nanos: u64,
    /// Of the [`first_use_waits`](Self::first_use_waits), those for a render content's
    /// line-class pipeline: its first draw of lines, which made it, and each draw of lines that
    /// met that make in flight on another thread and waited for it.
    pub first_use_line_waits: u64,
    /// The nanoseconds of the [`first_use_line_waits`](Self::first_use_line_waits), in total.
    pub first_use_line_wait_nanos: u64,
    /// The longest of the [`first_use_line_waits`](Self::first_use_line_waits), in nanoseconds;
    /// a maximum since the device was made.
    pub first_use_line_wait_max_nanos: u64,
    /// Of the [`first_use_waits`](Self::first_use_waits), those for a render content's
    /// point-class pipeline: its first draw of points, which made it, and each draw of points that
    /// met that make in flight on another thread and waited for it.
    pub first_use_point_waits: u64,
    /// The nanoseconds of the [`first_use_point_waits`](Self::first_use_point_waits), in total.
    pub first_use_point_wait_nanos: u64,
    /// The longest of the [`first_use_point_waits`](Self::first_use_point_waits), in
    /// nanoseconds; a maximum since the device was made.
    pub first_use_point_wait_max_nanos: u64,
    /// Of the [`first_use_waits`](Self::first_use_waits), those for a render content's pipeline
    /// under the depth clip mode `Clamp` or the triangle fill mode `Lines`: its first draw under
    /// them, which made it, and each draw under them that met that make in flight on another
    /// thread and waited for it.
    pub first_use_raster_waits: u64,
    /// The nanoseconds of the [`first_use_raster_waits`](Self::first_use_raster_waits), in total.
    pub first_use_raster_wait_nanos: u64,
    /// The longest of the [`first_use_raster_waits`](Self::first_use_raster_waits), in
    /// nanoseconds; a maximum since the device was made.
    pub first_use_raster_wait_max_nanos: u64,
    /// Of the [`first_use_waits`](Self::first_use_waits), those for a state's main pipeline (the
    /// one its `finish_pipeline` makes:
    /// [`ComputePipelineState::finish_pipeline`](crate::ComputePipelineState::finish_pipeline),
    /// [`RenderPipelineState::finish_pipeline`](crate::RenderPipelineState::finish_pipeline)),
    /// met by a dispatch or a draw before a make of it had ended: one that waited for a
    /// `finish_pipeline` call still in the driver, or that made the pipeline itself where no call
    /// had made it, or where the call's make had failed.
    pub first_use_unfinished_waits: u64,
    /// The nanoseconds of the [`first_use_unfinished_waits`](Self::first_use_unfinished_waits),
    /// in total.
    pub first_use_unfinished_wait_nanos: u64,
    /// The longest of the [`first_use_unfinished_waits`](Self::first_use_unfinished_waits), in
    /// nanoseconds; a maximum since the device was made.
    pub first_use_unfinished_wait_max_nanos: u64,
    /// Of the [`first_use_waits`](Self::first_use_waits), those for a kernel or a draw of the
    /// runtime's own, which no state of the program names: the sums of visibility results, a
    /// two-plane or converted YCbCr attachment's loads and stores, and copies between multisample
    /// textures and buffers. The first call on the device that needs one translates it and makes
    /// its pipeline, as it encodes. A call that waits while another thread makes one is not
    /// counted.
    pub first_use_own_waits: u64,
    /// The nanoseconds of the [`first_use_own_waits`](Self::first_use_own_waits), in total.
    pub first_use_own_wait_nanos: u64,
    /// The longest of the [`first_use_own_waits`](Self::first_use_own_waits), in nanoseconds; a
    /// maximum since the device was made.
    pub first_use_own_wait_max_nanos: u64,
    /// The compute kernels' pipelines that
    /// [`prepare_dispatch`](crate::ComputePipelineState::prepare_dispatch) made on its caller's
    /// thread, ahead of the dispatches that run them (`vkCreateComputePipelines`).
    pub made_ahead_variants: u64,
    /// The nanoseconds of the [`made_ahead_variants`](Self::made_ahead_variants), in total.
    pub made_ahead_variant_nanos: u64,
    /// Words twins made ([`Gauges::word_pipelines`]): the second `VkPipeline` of each make of a
    /// module that declares `SpecKey::TexelBufferWords`, also counted in
    /// [`pipelines_created`](Self::pipelines_created). Only a device that holds some format's
    /// texture buffer as words makes them.
    pub word_pipelines_created: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`word_pipelines_created`](Self::word_pipelines_created) took, in total, each its
    /// specialization and its driver's create: also counted in
    /// [`pipeline_creation_nanos`](Self::pipeline_creation_nanos) and in the time of the make
    /// that made it.
    pub word_pipeline_nanos: u64,
    /// The states' main pipelines that `finish_pipeline` calls made on their callers' threads,
    /// after the state's creation answered
    /// ([`ComputePipelineState::finish_pipeline`](crate::ComputePipelineState::finish_pipeline),
    /// [`RenderPipelineState::finish_pipeline`](crate::RenderPipelineState::finish_pipeline)):
    /// the driver's side of a state's make, which a consumer reads beside the creation's own time
    /// (the translation's is [`translation_nanos`](Self::translation_nanos)).
    pub finished_pipelines: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`finished_pipelines`](Self::finished_pipelines) took, in total, each from its entry as
    /// being made to its end, its `vkCreateComputePipelines` or `vkCreateGraphicsPipelines` call
    /// within it.
    pub finished_pipeline_nanos: u64,
    /// `finish_pipeline` calls whose make failed: a driver's create that failed after the state's
    /// creation answered. The pipeline is not kept; the first dispatch or draw that needs it makes
    /// it again, a first-use wait
    /// ([`first_use_unfinished_waits`](Self::first_use_unfinished_waits)), and reports the
    /// driver's error where that make fails too.
    pub failed_finishes: u64,
    /// `VkDeviceMemory` allocations made: the allocations blocks are ranges of (the texture
    /// blocks among them), the zero source and the parameter ring's blocks.
    pub blocks_made: u64,
    /// Bytes of the allocations blocks are ranges of, made: what the device allocated for
    /// blocks, by the block-maker thread or in a take. The difference of two reads is what a
    /// frame allocated.
    pub block_bytes_made: u64,
    /// `vkAllocateMemory` calls made on the consumer's threads, inside its calls: takes that no
    /// free range fits, textures' allocations of their own and the staging regions; and the
    /// runtime's other fixed-size internals (the zero source and the parameter ring's blocks)
    /// only where the block-maker thread's make of one failed. A driver may hold the device's
    /// other calls for an allocation's whole length.
    pub consumer_allocations: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) those calls took, in total.
    pub consumer_allocation_nanos: u64,
    /// The longest of those calls, in nanoseconds; a maximum since the device was made, so the
    /// difference of two reads does not apply to it.
    pub consumer_allocation_max_nanos: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the allocations made ahead of need
    /// took, in total: the block-maker thread's, off the consumer's threads (the runtime's
    /// fixed-size internals among them), and each class's first allocation in the device's
    /// making.
    pub maker_allocation_nanos: u64,
    /// Of [`consumer_allocations`](Self::consumer_allocations), those of textures' images that
    /// took an allocation of their own, not a place in a texture block: an image the device
    /// requires an allocation of its own for or whose memory types leave out the Private type,
    /// and one made where device-local memory had no texture block left. A texture's shadow and
    /// a counted copy's image are among them, and so are the Private blocks textures in place over
    /// host memory's import save their bytes in at their move home where no free range of the
    /// pool fit one.
    pub texture_allocations: SiteAllocations,
    /// Those of texture blocks: a texture's place that no texture block had room for took a
    /// Private block, and no free range of the pool, which the block-maker thread keeps a wholly
    /// free 16 MiB unit of ahead per class, fit it, so the take allocated. Its
    /// [`takes_ahead`](SiteAllocations::takes_ahead) are the texture blocks that landed in such a
    /// unit instead.
    pub texture_block_allocations: SiteAllocations,
    /// Those of the parameter ring's 2 MiB blocks: a write into the ring that found no chunk free
    /// where the block-maker thread, which makes each block ahead of need, made none (its make
    /// failed, or it had stopped); and those of the blocks of their own that `set_bytes` data
    /// longer than a ring chunk (64 KiB) takes, one each.
    pub ring_block_allocations: SiteAllocations,
    /// Those of the staging regions, 16 MiB each: the first made by the device's first
    /// `replace_region` or `get_bytes` copy, and by the first copy after each time the device was
    /// quiet (nothing in flight and no take, copy or commit for a second) with no block of the pool
    /// held, which gives the regions back (with a block held, it keeps the first); a further one by
    /// a copy that found no room in those made, while fewer than four are, given back once no copy
    /// has used it for a second, whether or not the device is in use. A copy of any length goes
    /// through them, past 4 MiB in bands of 4 MiB at most, so no other copy allocates.
    pub staging_region_allocations: SiteAllocations,
    /// Those of the zero source, the buffer of zeros that Private fills and new block-compressed
    /// textures copy from, which the block-maker thread makes as its first work: made by the
    /// first such fill or texture only where that make failed.
    pub zero_source_allocations: SiteAllocations,
    /// Those of the consumer's takes of Shared blocks
    /// ([`Device::take_block`](crate::Device::take_block)) that no free range fit; its
    /// [`takes_ahead`](SiteAllocations::takes_ahead) are those that landed in a unit the
    /// block-maker thread made ahead instead.
    pub shared_take_allocations: SiteAllocations,
    /// As [`shared_take_allocations`](Self::shared_take_allocations), of the consumer's takes of
    /// Private blocks. Texture blocks' are
    /// [`texture_block_allocations`](Self::texture_block_allocations).
    pub private_take_allocations: SiteAllocations,
    /// As [`private_take_allocations`](Self::private_take_allocations), of the private arena's
    /// takes ([`private_arena_blocks`](Self::private_arena_blocks)) that no free range fit, on the
    /// thread of the dispatch that needed one.
    pub private_arena_allocations: SiteAllocations,
    /// Calls that waited for the block-maker thread's make of one of the runtime's fixed-size
    /// internals they need, which it makes off every caller's thread: the zero source or a
    /// parameter ring block (the sites above). Such a
    /// wait is a stall of the call as an allocation on its thread would be, made only while the
    /// make runs: in the first moments of the device's life, or where the ring's writes outrun
    /// its next block.
    pub maker_waits: u64,
    /// The longest of those waits, in nanoseconds of [`host_time`](crate::host_time); a maximum
    /// since the device was made, so the difference of two reads does not apply to it.
    pub maker_wait_max_nanos: u64,
    /// Translations made at encode, on the encoding thread, which the draw or dispatch that needs
    /// one waits for: each the make of a module or content the state's creation did not make,
    /// whether the translator lowers it or the cache directory holds its lowering, and whether it
    /// is made or refused. Six makes count: an observing kernel's partial-threadgroups variant
    /// on emulated SIMD groups (`KernelVariant::EmulatedPartialThreadgroups`) that a dispatch
    /// lowers because no
    /// [`ComputePipelineState::prepare_dispatch`](crate::ComputePipelineState::prepare_dispatch)
    /// of its shape lowered it first; a compute state's content for a dispatch's buffers bound
    /// at a multiple of 4 below their alignment or its textures written through their storage
    /// alias; a render state's content for a draw's buffers bound at a multiple of 4 below their
    /// alignment or its textures written through their storage alias; a render state's content
    /// for a pass it
    /// does not render into as made (a colour attachment the pass lacks, a pass of other formats or
    /// samples for a state whose rasterization is disabled, or a fetched colour in a 2D array); a
    /// compute or render state's content for the 4:2:2 textures a dispatch or draw reaches ([`chroma_contents`](Self::chroma_contents)), for those held in two planes
    /// ([`two_plane_contents`](Self::two_plane_contents)), or for those of `BGR10_XR_sRGB`; and a
    /// render content's twin, for a draw under a viewport depth range past `[0, 1]` that reads the
    /// depth ([`depth_range_twins`](Self::depth_range_twins)), through a viewport Vulkan takes
    /// no form of ([`viewport_twins`](Self::viewport_twins)), or at a stride Vulkan's vertex input
    /// does not fetch at ([`pulled_twins`](Self::pulled_twins)). Each is made once and kept in the
    /// device's map of contents, so a reuse counts nothing; a content the map
    /// forgot counts again when it is made again. A consumer whose pre-pass prepares every
    /// dispatch reads none of the first kind; the other five have no pre-pass.
    /// No Metal counterpart: Metal compiles a state whole when it is made.
    pub translations_at_encode: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`translations_at_encode`](Self::translations_at_encode) took, in total, each from its
    /// start to its end on the encoding thread that made it, made or refused. A sum, so unlike
    /// [`translation_at_encode_max_nanos`](Self::translation_at_encode_max_nanos) the difference
    /// of two reads is the time of the makes between them. No Metal counterpart: Metal compiles a
    /// state whole when it is made.
    pub translation_at_encode_nanos: u64,
    /// The longest of the [`translations_at_encode`](Self::translations_at_encode), in nanoseconds
    /// of [`host_time`](crate::host_time); a maximum since the device was made, so the difference
    /// of two reads does not apply to it.
    pub translation_at_encode_max_nanos: u64,
    /// The encoders' lookups of the device's map of contents for a content of what a pass, a
    /// draw's or a dispatch's bindings, or the textures alive on the device ask of the state set:
    /// a render state's content for a pass it does not render into as made, or that fetches a 2D
    /// array attachment, and for its draws' buffers bound below their alignment, its textures
    /// written through their storage aliases, the 4:2:2 textures and those held in two planes
    /// its draws reach, and a viewport or a vertex stride its draws take through a twin
    /// ([`viewport_twins`](Self::viewport_twins)); and a compute state's content for its dispatches' likewise. Each takes
    /// the map's lock, and a render state's a key of its descriptor too, found or made (a make
    /// counts in [`translations_at_encode`](Self::translations_at_encode) as well). A state keeps
    /// the last two such contents it took, and a render state's content for a pass the last two it
    /// took for its draws, so a set, draw or dispatch that asks one of them again looks nothing up.
    /// No Metal counterpart: Metal compiles a state whole when it is made.
    pub content_lookups_at_encode: u64,
    /// `vkAllocateMemory` and `vkFreeMemory` calls made ahead of need, off the consumer's calls:
    /// the block-maker thread's (the runtime's fixed-size internals, the pool's units, and the
    /// frees of idle allocations and of the imported and exported blocks given back), and each
    /// class's first allocation in the device's making; and the frees of idle memory that an
    /// allocation whose first call failed for want of memory makes in its own pass, on the
    /// consumer's thread too ([`allocation_retries`](Self::allocation_retries)). A driver may hold
    /// a submit made during such a call until it returns, and through calls made back to back, so
    /// each one starts once every one of the runtime's `vkQueueSubmit2` calls that was inside the
    /// driver as the previous one returned has returned: a submit waits out at most one of these
    /// calls.
    pub maker_memory_calls: u64,
    /// Of [`maker_memory_calls`](Self::maker_memory_calls), those that waited before they started
    /// for a `vkQueueSubmit2` call the previous one met; the others started at once.
    pub maker_yields: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) those waits took, in total.
    pub maker_yield_nanos: u64,
    /// No Metal counterpart: the most bytes [`Gauges::unfreed_bytes`] has counted at once, of
    /// memory let go of and handed to the block-maker thread to free and not yet freed. It rises
    /// at a give-back that takes the gauge past it, to the gauge's value just after that
    /// give-back, so a burst of give-backs that thread frees between two reads of the gauge still
    /// shows here. A maximum since the device was made, never reset, so the difference of two
    /// reads does not apply to it.
    pub unfreed_bytes_max: u64,
    /// Shared takes carved from a long allocation, one a take longer than the 16 MiB unit made for
    /// itself, after that take: a take of the same length, which a long allocation alone serves.
    pub shared_long_reuses: u64,
    /// As [`shared_long_reuses`](Self::shared_long_reuses), of Private takes.
    pub private_long_reuses: u64,
    /// Allocations of the pool the consumer's
    /// [`BlockMappings::map`](crate::BlockMappings::map) mapped ahead of need: on the block-maker
    /// thread, and each class's first in the device's making, off every take's path.
    pub allocations_mapped: u64,
    /// Allocations of the pool the consumer's hook mapped inside a take, on the consumer's thread:
    /// a take that no free range fits.
    pub allocations_mapped_on_takes: u64,
    /// Allocations the consumer's hook did not map, which the runtime freed with none of their
    /// blocks handed out.
    pub allocation_map_refusals: u64,
    /// Dispatches of a kernel that writes no memory (`PipelineInterface::writes_memory`),
    /// direct and indirect: each was checked as Metal checks it, and nothing was recorded, bound
    /// or read for it, as it has no effect a program can observe.
    pub dispatches_without_effects: u64,
    /// Direct dispatches of a kernel whose private memory is in the runtime's arena, past the
    /// translator's floor (`crate::arena`). No Metal counterpart: Metal holds such a kernel's
    /// private memory itself.
    pub private_arena_dispatches: u64,
    /// Dispatches that ran a kernel's emulated-SIMD-group module: a threadgroup not whole groups
    /// of the width its own module runs, as 80 threads, or 32 on 64-lane subgroups. No Metal
    /// counterpart: Metal runs any threadgroup size at its own SIMD width.
    pub emulated_simdgroup_dispatches: u64,
    /// The `vkCmdDispatch`es those recorded: one each, and one more for each piece past the first
    /// of a dispatch whose slots passed the arena's budget.
    pub private_arena_pieces: u64,
    /// The arena's blocks taken from the pool: one for the first such dispatch, and one more each
    /// time a dispatch needed more than the last block held, or no command buffer kept it. A
    /// dispatch that reaches the last block takes none.
    pub private_arena_blocks: u64,
    /// Dispatches of whole threadgroups, `dispatchThreads` of a whole grid, `dispatchThreadgroups`
    /// or `dispatchThreadgroupsWithIndirectBuffer`, that ran a kernel's partial-threadgroups
    /// variant: none, as a kernel that observes its threadgroup partition runs them on its plain
    /// module and only its ragged grids on the variant. No Metal counterpart: Metal compiles one
    /// function.
    pub partial_variant_whole_grids: u64,
    /// Dispatches of a grid that ends in partial threadgroups, `dispatchThreads` of a grid that is
    /// not a whole number of threadgroups, that ran a kernel's partial-threadgroups variant: a
    /// kernel that observes its threadgroup partition runs such a grid only on that module, its
    /// regions flagged so each threadgroup runs only the grid's threads. A ragged grid the
    /// variant cannot take is refused, and counted nowhere. No Metal counterpart: Metal runs the
    /// grid on the one function it compiled.
    pub partial_variant_ragged_grids: u64,
    /// Dispatches whose kernel writes, at one of its texture slots, a view through the storage
    /// usage its texture's image took for that view's format alone: a texture made for shader
    /// writes whose own format the device does not store, made with
    /// `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` for a format it lists that the device stores (an 8-bit
    /// sRGB texture's unorm view). No Metal counterpart: Metal writes any view of such a texture.
    pub extended_view_dispatches: u64,
    /// Dispatches and draws whose push carried a storage texture's level fields: the level
    /// count of a `write` or `read_write` texture a function asks `get_num_mip_levels` of or
    /// writes or reads at a level other than the constant 0, and for such a write or read the
    /// first of the texture's level elements, the single-level storage views the runtime keeps
    /// for each of its levels in the storage array of the identity domains
    /// (`docs/RESOURCE-ID.md`). No Metal counterpart: Metal reads a texture's levels from the
    /// texture.
    pub level_field_commands: u64,
    /// Functions the translator lowered, each a module of a pipeline content the device did not
    /// hold compiled: of a compute content, one for its partial-threadgroups variant, one more for
    /// the plain module of an observing kernel, which its state keeps beside the variant, and one
    /// more for an emulated-SIMD-group variant the state lowers; of a render content, one for each
    /// of its functions that the cache directory did not hold. A state of a content the device
    /// holds lowers nothing.
    pub translations: u64,
    /// Lowered kernels a pipeline state took from the cache directory in place of a lowering.
    pub translations_loaded: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the runtime's calls into the translator
    /// took, in total, those refused among them: the translation's side of a pipeline's make.
    /// They are the reads of a kernel's inputs and of a render descriptor's variant, which decode
    /// their functions, the lowerings of functions from AIR to SPIR-V
    /// ([`translations`](Self::translations)), and the links and plans of a pipeline's lowered
    /// functions. The digests that key the device's caches count none, and so does a lowering
    /// taken from the cache directory. Calls on several threads at once each count their own
    /// time.
    pub translation_nanos: u64,
    /// Of the [`translation_nanos`](Self::translation_nanos), the calls made for render
    /// contents: a render or mesh descriptor's variant key, its functions' lowerings and its
    /// compile, and a depth range twin's. The difference of two reads around a render pipeline
    /// state's creation is its translation, apart from compute states' translator calls on other
    /// threads; calls of several render makes at once each count their own time.
    pub render_translation_nanos: u64,
    /// No Metal counterpart: of the [`translations`](Self::translations), the fragment functions
    /// of render pipeline descriptors lowered for a content (a state's, one made at encode, a no
    /// inputs form's second translation or a depth range twin's), each counted where the
    /// translator lowered it, and not where the cache directory held its lowering. A mesh
    /// descriptor's compile, which lowers its stages within one call, counts none.
    pub fragment_lowerings: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`fragment_lowerings`](Self::fragment_lowerings) took in the translator, in total, also
    /// counted in [`render_translation_nanos`](Self::render_translation_nanos).
    pub fragment_lowering_nanos: u64,
    /// Render contents a state took by their record in the cache directory
    /// ([`DeviceOptions::pipeline_cache_dir`]): the keys of the content's lowerings, kept under the
    /// translator's key of its descriptor, which reads no function, so the state read the
    /// lowerings with no decode or specialization of either function. Each lowering it read is in
    /// [`translations_loaded`](Self::translations_loaded) too.
    ///
    /// [`DeviceOptions::pipeline_cache_dir`]: crate::DeviceOptions::pipeline_cache_dir
    pub render_records_read: u64,
    /// Render contents whose record in the cache directory named a lowering the directory no
    /// longer held (a removed generation took it, or it was not written): each took the path of
    /// a content with no record, decoding and specializing its functions, and kept the record
    /// again.
    pub render_records_stale: u64,
    /// Contents made, compute and render, one of whose modules declares
    /// `SpecKey::TexelBufferWords`: each makes a words twin of every `VkPipeline` it makes
    /// ([`Gauges::word_pipelines`]). Only a device that holds some format's texture buffer as words
    /// makes them.
    pub word_contents: u64,
    /// Draws and dispatches whose encoder had declared a heap (`use_heap`) in which a texture
    /// buffer held as words may be made before they run, and nothing else to run their words twin
    /// ([`Gauges::word_pipelines`]) for: no such texture buffer was bound where they reach one, and
    /// none lived on the device ([`Gauges::word_texture_buffers`]). One that states its counts is
    /// recorded with its plain pipeline and with the twin, two indirect commands of which its
    /// submission leaves one its counts; [`tested_word_runs`](Self::tested_word_runs) are those
    /// that ran the twin. An execution of an indirect command buffer counts as one. Added once the
    /// encoder ends.
    pub heap_word_runs: u64,
    /// The [`heap_word_runs`](Self::heap_word_runs) that ran their words twin, which tests at
    /// each access whether the texture buffer is held as words: those recorded with both pipelines
    /// and submitted while a texture buffer held so lived, added as they are submitted, and those
    /// whose counts lie in a buffer, the mesh draws, the draws by stencil bits, the draws of patches
    /// in more than one instance and the executions of an indirect command buffer, recorded with the
    /// twin alone and added once the encoder ends.
    pub tested_word_runs: u64,
    /// Depth range twins made: render contents lowered again with the vertex function folding
    /// the viewport's depth range into its position, for draws under a range past `[0, 1]` that
    /// reads the depth (`RenderCommandEncoder::set_viewport`), each at the first such draw of
    /// its content, its time in [`translations_at_encode`](Self::translations_at_encode).
    pub depth_range_twins: u64,
    /// Viewport twins made: render contents lowered again with the vertex function folding the
    /// viewport's map into its position, for draws through a viewport Vulkan takes no form of
    /// (`RenderCommandEncoder::set_viewport`), each at the first such draw of its content, its
    /// time in [`translations_at_encode`](Self::translations_at_encode). A content lowered for
    /// both folds counts here and in [`depth_range_twins`](Self::depth_range_twins).
    pub viewport_twins: u64,
    /// Pulled twins made: render contents lowered again with the vertex function fetching its
    /// attributes in the shader, for draws at a stride their bind set that Vulkan's vertex input
    /// does not fetch at
    /// (`RenderCommandEncoder::set_vertex_buffer_with_attribute_stride`), each at the first such
    /// draw of its content, its time in [`translations_at_encode`](Self::translations_at_encode).
    /// One that folds the viewport too counts there as well.
    pub pulled_twins: u64,
    /// `VkPipeline` creations that went through the device's empty pipeline cache while the
    /// reaper read and took in the device's blob ([`DeviceOptions::pipeline_cache_dir`]): each
    /// compiled without the blob's data, and those pipelines are not in this run's blob, so a
    /// later run compiles them again, once. Zero with no directory, or where the device's first
    /// creation came after the seed.
    ///
    /// [`DeviceOptions::pipeline_cache_dir`]: crate::DeviceOptions::pipeline_cache_dir
    pub creations_before_seed: u64,
    /// The reaper's looks at the pipeline cache skipped because a creation began after creation
    /// was quiet: a look reads the cache's size and data only while no creation runs, and never
    /// waits for one, so it looks again once creation is quiet again.
    pub pipeline_cache_looks_skipped: u64,
    /// Creations through the pipeline cache that waited for a look of the reaper's at it, or for
    /// the process's first creation, which runs alone: a creation that begins during a look waits
    /// for that look's reads alone. Their time is in
    /// [`pipeline_cache_lock_wait_nanos`](Self::pipeline_cache_lock_wait_nanos), the longest in
    /// [`pipeline_cache_lock_wait_max_nanos`](Self::pipeline_cache_lock_wait_max_nanos).
    pub pipeline_cache_lock_waits: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) creations through the pipeline cache
    /// waited for the reaper's looks at it or for the process's first creation, in total
    /// ([`pipeline_cache_lock_waits`](Self::pipeline_cache_lock_waits) counts the waits).
    pub pipeline_cache_lock_wait_nanos: u64,
    /// The longest such wait, in nanoseconds; a maximum since the device was made, so the
    /// difference of two reads does not apply to it.
    pub pipeline_cache_lock_wait_max_nanos: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) threads that made states spent looking
    /// for lowerings, refusals and render contents' records in the cache directory
    /// ([`DeviceOptions::pipeline_cache_dir`](crate::DeviceOptions::pipeline_cache_dir)), in
    /// total, each lookup from its start to its answer: a miss's, which asks the disk only until
    /// the device has read the directory's file names, and a hit's, with its read, its decoding and
    /// its move into the young generation. Not in
    /// [`translation_nanos`](Self::translation_nanos). Metal has no counterpart: Metal's compiler
    /// service keeps its own cache.
    pub cache_lookup_nanos: u64,
    /// The longest such lookup, in nanoseconds; a maximum since the device was made, so the
    /// difference of two reads does not apply to it.
    pub cache_lookup_max_nanos: u64,
    /// Lowerings, refusals and render contents' records not kept in the cache directory: each was
    /// handed to the reaper, which writes them off every guest thread, where it would have taken
    /// the ones waiting for it past 8 MiB, and was dropped rather than waited for (one larger than
    /// 8 MiB alone is kept where none waits). A later device lowers it again. Metal has no
    /// counterpart: Metal's compiler service keeps its own cache.
    pub cache_writes_dropped: u64,
    /// The reaper's replacements of the device's `VkPipelineCache` by a fresh, empty one, at a
    /// look that found the cache past its bound of 256 MiB: creations take the fresh one from then
    /// on, so the pipelines the old one held compile again where made again. Metal has no
    /// counterpart: Metal's compiler service keeps its own cache.
    pub pipeline_caches_replaced: u64,
    /// Compiled contents, compute or render, a state's make dropped because an equal one landed
    /// in the device's map of contents first; the state takes the map's. No Metal counterpart.
    pub kernel_makes_dropped: u64,
    /// Writes of the pipeline cache's data over the device's blob skipped: because the data was
    /// past the bound of 256 MiB, as at the device's teardown where the cache grew past it after
    /// the reaper's last look, or because a quiesce's deadline passed before the reaper's last
    /// write began: a creation still ran, which that write waits for until the deadline, or the
    /// quiesce's earlier waits took the time ([`Device::quiesce`](crate::Device::quiesce)). Past the
    /// deadline before it takes the pipeline cache's lock, the write is counted without the
    /// cache's size read, so whether or not the cache changed. The blob keeps what it held, and a
    /// later device seeds from that. Metal has no counterpart.
    pub pipeline_cache_writes_skipped: u64,
    /// Bytes written to the cache directory ([`DeviceOptions::pipeline_cache_dir`]): lowered
    /// kernels, and the device's pipeline cache blob each time it is written: once creation is
    /// quiet where the cache's size at least doubled since the last write, and at the
    /// device's drop where it changed.
    ///
    /// [`DeviceOptions::pipeline_cache_dir`]: crate::DeviceOptions::pipeline_cache_dir
    pub cache_bytes_written: u64,
    /// Writes into the parameter ring: a dispatch's parameter block, its fields past the push
    /// window (`DeviceProfile::push_window`: a kernel with more than 24 buffer addresses beside
    /// its dispatch region at 256 bytes, more than 8 at 128), where the encoder's last dispatch
    /// did not write the same, each `set_bytes` copy, a render encoder's too, and each page of a
    /// render pass's summed visibility results.
    pub ring_writes: u64,
    /// `vkCmdPushConstants` recorded: a draw's or a dispatch's push bytes, where the command
    /// buffer did not already hold them.
    pub pushes: u64,
    /// Draws and dispatches whose push bytes the command buffer already held, which recorded no
    /// push: every pipeline shares the device's one layout and push range, so a push stays for the
    /// draws and dispatches after it.
    pub pushes_held: u64,
    /// Dispatches recorded whose kernel reaches its buffer arguments through storage buffers of
    /// set 0, each bound over its buffer and contained by its pipeline's robust buffer access 2:
    /// the form a device whose translator profile binds a kernel's buffers
    /// (`DeviceProfile::binds_kernel_buffers`) gives a kernel that reaches one through its
    /// storage view. A dispatch split into pieces counts once a piece.
    pub bound_dispatches: u64,
    /// Dispatches recorded whose kernel reaches every buffer argument at its device address, each
    /// access at a run-time offset checked in the shader: every kernel's on a device that does
    /// not bind them, and on one that does, a kernel whose every argument a wide pointer, a typed
    /// atomic or its stage-in fetch reaches. A dispatch split into pieces counts once a piece.
    pub address_dispatches: u64,
    /// Sets of set 0 written for [`bound_dispatches`](Self::bound_dispatches): a dispatch whose
    /// buffer slots' descriptors differ from those of the set its command buffer wrote last takes
    /// the next set of its command buffer's pools, writes it and binds it. A changed bind offset
    /// alone writes none.
    pub buffer_sets_written: u64,
    /// [`bound_dispatches`](Self::bound_dispatches) whose descriptors begin the set their command
    /// buffer wrote last: none is written, and that set is bound only where the Vulkan command
    /// buffer does not hold it.
    pub buffer_sets_held: u64,
    /// Calls that waited for an upload to complete before they recorded: the upload at its
    /// bound of calls or bytes, or the staging regions, all four made, with no room for a copy.
    pub upload_waits: u64,
    /// Sleeps of `replace_region` and `get_bytes` calls whose copy found the staging regions, all
    /// four made, with no room while each one's oldest span was another call's, still writing its
    /// bytes or holding them for a `get_bytes` to read: each a sleep, with no spin, until a call
    /// released such a span.
    pub staging_sleeps: u64,
    /// `synchronizeResource:` calls: each a copy into the host's bytes of a Managed buffer with a
    /// device copy or of a texture over one, and nothing for any other resource; none a
    /// submission of its own.
    pub synchronizations: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) commits waited to take the submission
    /// lock, which every queue's commits and the submit thread take, in total.
    pub commit_lock_wait_nanos: u64,
    /// The longest such wait, in nanoseconds; a maximum since the device was made, so the
    /// difference of two reads does not apply to it.
    pub commit_lock_wait_max_nanos: u64,
    /// The longest a command buffer stayed committed and not yet scheduled
    /// ([`Gauges::unsubmitted_command_buffers`](crate::Gauges::unsubmitted_command_buffers)), in
    /// nanoseconds of [`host_time`](crate::host_time): from its commit to its scheduling, and, for
    /// one still waiting, to the submit thread's last look. A maximum since the device was made,
    /// so the difference of two reads does not apply to it. Metal has no counterpart.
    pub longest_unsubmitted_nanos: u64,
    /// The host time ([`host_time`](crate::host_time)) of the commit of the command buffer whose
    /// wait [`longest_unsubmitted_nanos`](Self::longest_unsubmitted_nanos) is: that wait began
    /// there and lasted those nanoseconds. Read with it, a pair of the same wait; 0 where no wait
    /// was recorded. Metal has no counterpart.
    pub longest_unsubmitted_at: u64,
    /// What took the most of the wait
    /// [`longest_unsubmitted_nanos`](Self::longest_unsubmitted_nanos) is, read with it;
    /// [`UnsubmittedCause::None`] where no wait was recorded. Metal has no counterpart.
    pub longest_unsubmitted_cause: UnsubmittedCause,
    /// Copies a draw that reads an attachment of its own pass through a texture makes into the
    /// image's shadow first, which Metal does not make: on a device without the attachment feedback
    /// loop, and on every device for a surface plane or a texture in place over a buffer whose
    /// linear image took no feedback usage ([`Gauges::shadows`]). One for each area of a level, a
    /// range of its layers and a rectangle, no two of a draw's sharing a texel: at the pass's first
    /// draw that reads the image, of what the draw reads; at a later draw, of what it reads that
    /// the shadow does not hold yet, and of what it reads that the draws before a memory barrier
    /// rendered (each draw's scissors' bounds) after the shadow's copy there; and at a draw after
    /// a memory barrier after a draw that may have written the image other than as its attachment,
    /// of what it reads. What the pass's first draw reads of the level and layer the pass cleared,
    /// inside Metal's render area, is no copy: the shadow's is cleared to the pass's clear colour.
    pub attachment_read_copies: u64,
    /// The bytes of those copies, which count in [`bytes_copied`](Self::bytes_copied) too.
    pub attachment_read_copy_bytes: u64,
    /// No Metal counterpart, as Metal makes no such copy (a cost of the copy form a device
    /// without the attachment feedback loop takes): the part of
    /// [`attachment_read_copy_bytes`](Self::attachment_read_copy_bytes) copied for reads at the
    /// fragment's own pixel, through a slot the fragment function reads only there or a colour
    /// attachment it fetches (`[[color(n)]]`), each the draw's scissor a pixel wider each way.
    /// With [`attachment_read_copy_bytes_whole_texture`](Self::attachment_read_copy_bytes_whole_texture)
    /// it sums to `attachment_read_copy_bytes`.
    pub attachment_read_copy_bytes_own_pixel: u64,
    /// No Metal counterpart, likewise: the part of
    /// [`attachment_read_copy_bytes`](Self::attachment_read_copy_bytes) copied for reads through
    /// any other slot, each of every level and layer its texture reaches.
    pub attachment_read_copy_bytes_whole_texture: u64,
    /// No Metal counterpart, likewise: the part of
    /// [`attachment_read_copy_bytes`](Self::attachment_read_copy_bytes) a draw copied into a
    /// shadow that had held nothing since its pass began: the pass's first copy into it. With
    /// [`attachment_read_copy_bytes_after_barrier`](Self::attachment_read_copy_bytes_after_barrier)
    /// and [`attachment_read_copy_bytes_beyond_held`](Self::attachment_read_copy_bytes_beyond_held)
    /// it sums to `attachment_read_copy_bytes`.
    pub attachment_read_copy_bytes_first_in_pass: u64,
    /// No Metal counterpart, likewise: the part a draw copied into a shadow of what a memory
    /// barrier after draws, or a draw that reads a colour attachment at its own pixel after draws,
    /// left out of date in what it holds, where the draws before rendered; or, where such a
    /// barrier left it holding nothing after a draw that may have written the image other than as
    /// its attachment, all the draw reads of its image. A copy that would share a texel with one
    /// of those counts here as the one area bounding both.
    pub attachment_read_copy_bytes_after_barrier: u64,
    /// No Metal counterpart, likewise: the part a draw copied into a shadow that held something,
    /// of what it reads that the shadow did not hold.
    pub attachment_read_copy_bytes_beyond_held: u64,
    /// Copies of what a pass resolved into a texture's resolve image, which Metal does not make:
    /// one for each resolve into a texture in place over a buffer whose linear image takes no
    /// attachment usage, of the pass's render area into the buffer's bytes at the texture's pitch
    /// as the pass ends. The images are [`Gauges::resolve_images`].
    pub resolve_copies: u64,
    /// The bytes of those copies, which count in [`bytes_copied`](Self::bytes_copied) too.
    pub resolve_copy_bytes: u64,
    /// Copies of a marked surface plane into its stand-in, which Metal does not make: one for each
    /// colour attachment of a pass that mixes a plane whose `LINEAR` tiling renders only through
    /// `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` with another attachment and loads it
    /// (`LoadAction::Load`), of the pass's render area as the pass begins. The stand-ins are
    /// [`Gauges::plane_stand_ins`]; a device whose `LINEAR` tiling renders the plane's format
    /// makes none.
    pub plane_copies_in: u64,
    /// The bytes of those copies, which count in [`bytes_copied`](Self::bytes_copied) too.
    pub plane_copy_in_bytes: u64,
    /// Copies of a marked surface plane's stand-in into the plane, which Metal does not make: one
    /// for each colour attachment of such a pass whose store action stores (all but `DontCare`),
    /// and for each resolve of such a pass into a plane, of the pass's render area as the pass
    /// ends.
    pub plane_copies_out: u64,
    /// The bytes of those copies, which count in [`bytes_copied`](Self::bytes_copied) too.
    pub plane_copy_out_bytes: u64,
    /// Draws that read an attachment of their own pass through the attachment feedback loop, a
    /// fragment function's colour read (`[[color(n)]]`) or a texture argument over the
    /// attachment: each with the image in the feedback layout, after the barrier that moved it
    /// there or the barrier an earlier draw owed it, counted in [`barriers`](Self::barriers), by
    /// region inside the rendering where the draw reads at its fragments' own pixels alone
    /// ([`in_pass_barriers`](Self::in_pass_barriers)). A
    /// count, no bytes. Metal records no barrier for such a draw. On a device without the loop
    /// such a draw reads the image's shadow instead, its copies in
    /// [`attachment_read_copies`](Self::attachment_read_copies).
    pub attachment_loop_reads: u64,
    /// Draws that read a colour attachment of their own pass in place, on a device without the
    /// attachment feedback loop: a fragment function's colour read (`[[color(n)]]`) or a texture
    /// argument read only at the fragment's own pixel, of a colour the pass renders as its own
    /// input attachment, through that input attachment (`crate::render_pass`), with nothing copied.
    /// A count, no bytes. A read of such a draw after an earlier draw of the pass that Metal orders
    /// before it, or after the clear its rendering began with, waits on an in-pass barrier
    /// ([`in_pass_barriers`](Self::in_pass_barriers)). Metal records no barrier for such a draw.
    pub attachment_in_place_reads: u64,
    /// Draws that read a colour attachment of their own pass at their fragments' own pixels, by a
    /// colour read (`[[color(n)]]`) or through a texture, with nothing copied, and write no colour:
    /// their fragment function has no colour output, or the write mask of each is none. Of
    /// [`attachment_loop_reads`](Self::attachment_loop_reads) and
    /// [`attachment_in_place_reads`](Self::attachment_in_place_reads). A count, no bytes. The next
    /// draw that writes such a colour waits on a barrier
    /// ([`in_pass_barriers`](Self::in_pass_barriers)), after a texture's read where a memory
    /// barrier stands between the two, but for a read through a tile image. An execution of an
    /// indirect command buffer is not counted: each of its commands may set a pipeline of its own.
    pub colorless_attachment_reads: u64,
    /// Of [`other_barriers`](Self::other_barriers), those recorded inside a pass's rendering
    /// before a draw that reads a colour attachment at its fragments' own pixels after earlier
    /// draws of the pass that Metal orders before it (a memory barrier between them, or a colour
    /// read), or, in place, after the clear of a colour the rendering began with: one by-region
    /// barrier from the colour writes to the reads; and before a draw that writes a colour an
    /// earlier draw which wrote none read so
    /// ([`colorless_attachment_reads`](Self::colorless_attachment_reads)): one from the fragment
    /// shader to the colour writes, an execution dependency alone. The first, in place
    /// ([`attachment_in_place_reads`](Self::attachment_in_place_reads)), to the input attachment
    /// reads, which a render pass object's subpass's dependency on itself allows; through the
    /// attachment feedback loop ([`attachment_loop_reads`](Self::attachment_loop_reads)), in a
    /// pass of one layer and one sample, or for a colour read (`[[color(n)]]`) in a layered pass
    /// of one sample, to the fragment shader's sampled reads, a global memory barrier, which
    /// `dynamicRenderingLocalRead` allows in a dynamic rendering. The rendering goes on: no such
    /// read, and no such write in a pass of one layer and one sample, ends it.
    pub in_pass_barriers: u64,
    /// Draws whose functions may read a texture beyond their slots (an argument buffer's
    /// texture, a resource ID) while a [`use_resource`](crate::RenderCommandEncoder::use_resource)
    /// read or a [`use_heap`](crate::RenderCommandEncoder::use_heap) of the encoder covers a
    /// texture that is an attachment of the draw's pass held in a layout other than its home
    /// one: the attachment layout of a shader-read render target, or the feedback layout once a
    /// draw of the pass read it through a slot. Such a read reaches the texture's own element,
    /// which names the home layout, so Vulkan leaves what it reads undefined. A count of draws
    /// that may read so, not of reads made: a draw whose functions read other textures beyond
    /// their slots counts too. The image is back in its home layout once the pass ends.
    pub unslotted_attachment_reads: u64,
    /// Declarations ([`use_resource`](crate::ComputeCommandEncoder::use_resource) of either
    /// encoder) of a read of a texture made without `ShaderRead` usage, whose sampled element is
    /// null: a function that reads it through an argument buffer or a resource ID reads zeros,
    /// with nothing refused, where plain Metal reads its texels. A declaration of a write beside
    /// the read, of a texture made for shader writes, does not count, as such a texture may be
    /// declared so and only written. A count of declarations, not of reads made; a program that
    /// declares nothing, as Metal asks it to, is not seen.
    pub unread_texture_declarations: u64,
    /// Copies of a tiled texture's buffer into its image of its own
    /// ([`Buffer::new_tiled_texture`](crate::Buffer::new_tiled_texture)): one at the texture's
    /// first use in the command stream, and one after each
    /// [`Texture::did_modify_data`](crate::Texture::did_modify_data) or
    /// [`Texture::replace_region`](crate::Texture::replace_region) that follows it. Metal's tiled
    /// texture takes the same copies (`probes/linear_texture_pitches.m` in the conformance crate),
    /// so they are not [`over_copies`](Self::over_copies).
    pub tiled_fills: u64,
    /// The bytes of [`tiled_fills`](Self::tiled_fills), which count in
    /// [`bytes_copied`](Self::bytes_copied) too.
    pub tiled_fill_bytes: u64,
    /// Copies between a texture over a buffer the device's linear image does not hold in place
    /// and its image of its own ([`Buffer::new_texture`](crate::Buffer::new_texture)): the
    /// buffer's bytes into the image, in the upload that leads a submission or after a command
    /// wrote the buffer, and the image back into the buffer after a command wrote the texture.
    /// The textures held so are [`Gauges::textures_copied_over`].
    pub over_copies: u64,
    /// The batches of [`over_copies`](Self::over_copies): each run of them, in or back, that one
    /// command buffer records together between one pair of barriers, which move each image out of
    /// its home layout and back. A command that reaches a texture over a buffer, a submission's
    /// upload (the copies back owed and the copies in), a copy-in's copies into the textures over
    /// its ranges, and a copy back after a command wrote a texture each record one, whatever its
    /// count of copies. No Metal counterpart: Metal reads such a texture in place.
    pub over_copy_batches: u64,
    /// The images of textures over a buffer made in an image of their own, which
    /// [`over_copies`](Self::over_copies) copy, counted as each is made: a texture whose view
    /// shares its parent's image counts once. No Metal counterpart: Metal reads such a texture in
    /// place.
    pub textures_copied_over_made: u64,
    /// Of [`textures_copied_over_made`](Self::textures_copied_over_made), the images gone,
    /// counted as each goes by the copies made of it in its life, in and back, each one of
    /// [`over_copies`](Self::over_copies): those of none or one copy.
    pub textures_copied_over_gone_copied_at_most_once: u64,
    /// As [`textures_copied_over_gone_copied_at_most_once`], those of 2 to 10 copies.
    ///
    /// [`textures_copied_over_gone_copied_at_most_once`]:
    ///     Self::textures_copied_over_gone_copied_at_most_once
    pub textures_copied_over_gone_copied_2_to_10: u64,
    /// As [`textures_copied_over_gone_copied_at_most_once`], those of more than 10 copies.
    ///
    /// [`textures_copied_over_gone_copied_at_most_once`]:
    ///     Self::textures_copied_over_gone_copied_at_most_once
    pub textures_copied_over_gone_copied_over_10: u64,
    /// The bytes of those copies, which count in [`bytes_copied`](Self::bytes_copied) too.
    pub over_copy_bytes: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture whose buffer's bytes are in an
    /// imported block ([`Device::import_host_memory`](crate::Device::import_host_memory),
    /// `Device::import_dma_buf` on Unix); the rest are over a buffer in a
    /// block of the runtime's own, where the device's linear image does not take the texture.
    pub over_copies_imported: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_imported: u64,
    /// Of [`over_copy_bytes`](Self::over_copy_bytes), those of a texture whose buffer's bytes
    /// shaders reach are in Private memory ([`MemoryClass::Private`], `MTLStorageModePrivate`),
    /// which no host write reaches: an exported block's
    /// ([`Device::new_exported_block`](crate::Device::new_exported_block)) among them.
    pub over_copy_bytes_private: u64,
    /// Of [`over_copy_bytes`](Self::over_copy_bytes), those of a texture whose buffer's bytes
    /// shaders reach are in Shared memory ([`MemoryClass::Shared`], `MTLStorageModeShared`), an
    /// imported block's among them; the rest are over a Managed buffer's device copy.
    pub over_copy_bytes_shared: u64,
    /// Textures over a Managed buffer's device copy, each in an image of its own
    /// ([`Buffer::new_texture`](crate::Buffer::new_texture) on a device without unified memory),
    /// released owing the copy back of texels a command wrote, counted at each such release: the
    /// upload that leads the next submission makes the copy
    /// ([`managed_over_release_copies`](Self::managed_over_release_copies)), and a buffer
    /// released first drops its own uncopied ([`Gauges::managed_overs_released`]). Metal has no
    /// counterpart: its texture over a buffer shares the buffer's storage.
    pub managed_over_releases: u64,
    /// The copies back taken into the upload that leads a submission for textures released owing
    /// one ([`managed_over_releases`](Self::managed_over_releases)): one for each such texture
    /// whose buffer still lived. That upload makes each, counted in
    /// [`over_copies`](Self::over_copies) too.
    pub managed_over_release_copies: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer in host memory's
    /// import ([`Device::import_host_memory`](crate::Device::import_host_memory)) at its uses: on a
    /// discrete or virtual device
    /// ([`Device::has_unified_memory`](crate::Device::has_unified_memory) false), and where the
    /// device's external image query offers no linear image of the texture's format and usage for
    /// host memory's handle, the texture's copies in and back.
    pub over_copies_host_memory: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_host_memory: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture in place over a buffer in host
    /// memory's import, on an integrated or CPU device: two in the texture's life, inside its
    /// make, which has them go in the submit thread's next submission, the runtime's own or a
    /// group's, and returns once it completed.
    /// An image made for that memory starts undefined, and its move from there may discard the
    /// bytes, so the move comes between a save of the bytes under it and their write-back
    /// ([`textures_in_place_over_imports`](Self::textures_in_place_over_imports)).
    pub over_copies_host_memory_restore: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_host_memory_restore: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer in a dma-buf's one import (`Device::import_dma_buf`, on
    /// Unix) on a device without `VK_EXT_queue_family_foreign`, or whose external image query
    /// (`VkPhysicalDeviceExternalImageFormatInfo`) takes no linear image of the texture's format,
    /// usage and size for the handle, or only one dedicated to its memory.
    pub over_copies_dma_buf: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_dma_buf: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer in an import over several dma-bufs
    /// (`Device::import_dma_bufs`, on Unix), whose buffer is sparse.
    pub over_copies_dma_bufs: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_dma_bufs: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer in memory dedicated to one object, which no image of the
    /// runtime's is bound in (`VUID-vkBindImageMemory-memory-10926`): an exported block's
    /// ([`Device::new_exported_block`](crate::Device::new_exported_block)), dedicated to its
    /// buffer; a surface's planes in its copy form lie in one.
    pub over_copies_dedicated: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_dedicated: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over an exported surface's buffer
    /// ([`Surface::buffer`](crate::Surface::buffer)).
    pub over_copies_surface: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_surface: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer in a Private block that spilled: its allocation went to
    /// another memory type than the Private one, the device-local type being out of memory
    /// ([`Gauges::spilled_bytes`](crate::Gauges::spilled_bytes)).
    pub over_copies_spilled: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_spilled: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer the device makes no linear image of, for its format, usage and
    /// size (`vkGetPhysicalDeviceImageFormatProperties2` with linear tiling).
    pub over_copies_linear: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_linear: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer whose format's linear tiling lacks a feature its usage uses
    /// that the format's optimal tiling has (copies, sampling and its linear filter, a shader's
    /// reads, writes and atomics without a format, rendering and blending).
    pub over_copies_linear_features: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_linear_features: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer of `PixelFormatView`
    /// and `ShaderWrite` usage, whose own format the device does not store and which lists a format
    /// for its views that the device does, where the device makes its linear image plain but not
    /// with the storage usage for those views (`VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`): its linear
    /// image query, for the buffer's import handle where it has one, refuses that image, or a
    /// listed format's linear tiling lacks the storage features its optimal tiling has. The
    /// texture's own image is made with that usage, so a write through such a view lands.
    pub over_copies_view_storage: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_view_storage: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer whose linear image the device lays at another row pitch than
    /// the texture's `bytes_per_row`, or with its subresource past its memory's start
    /// (`vkGetImageSubresourceLayout`).
    pub over_copies_pitch: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_pitch: u64,
    /// Of [`over_copies`](Self::over_copies), those of a render target over a buffer whose linear
    /// image's subresource or required backing ends past the texture's own rows (its height
    /// times its pitch) or past the buffer's end.
    pub over_copies_render_reach: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_render_reach: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer whose place in its memory is not a multiple of its linear
    /// image's memory alignment (`VkMemoryRequirements::alignment`).
    pub over_copies_alignment: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_alignment: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer whose linear image's other memory requirements its memory does
    /// not meet: the device requires an allocation of its own for it, its memory types exclude
    /// the memory's, or it ends past the memory's end.
    pub over_copies_image_memory: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_image_memory: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer in a dma-buf's one import
    /// whose explicit `DRM_FORMAT_MOD_LINEAR` image's one plane, at the texture's place in the
    /// dma-buf and its `bytes_per_row`, ends past the dma-buf, the driver refuses
    /// (`VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT`), the driver lays elsewhere, or a
    /// driver-bug row says the driver reads elsewhere ([`OverCause::PlaneLayout`]); each copied
    /// kind's cause names which ([`PlaneLayoutCause`], [`OverCopyKind::cause`]).
    pub over_copies_plane_layout: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_plane_layout: u64,
    /// Of [`over_copies`](Self::over_copies), those of a texture over a buffer in a dma-buf's one
    /// import whose explicit `DRM_FORMAT_MOD_LINEAR` image would take its own import of the
    /// dma-buf past half the device's `maxMemoryAllocationCount` in such imports
    /// ([`Gauges::over_imports`](crate::Gauges::over_imports)) or its `maxMemoryAllocationCount`
    /// of live allocations ([`Gauges::blocks`](crate::Gauges::blocks)), or with no fd to spare
    /// for its duplicate of the dma-buf's fd ([`OverCause::Allocations`]).
    pub over_copies_allocations: u64,
    /// The bytes of those copies, which count in [`over_copy_bytes`](Self::over_copy_bytes) too.
    pub over_copy_bytes_allocations: u64,
    /// Of [`over_copies`](Self::over_copies), those of a kind
    /// [`Counters::over_copy_kinds`] does not name: first copied once it held its 256 kinds. Not
    /// 0 says the kinds are full and the copies are not all named; the
    /// `over_copies_unkept_kind_` fields say which causes those copies had, one field a cause.
    pub over_copies_unkept_kind: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::HostMemory`]: they count in [`over_copies_host_memory`](Self::over_copies_host_memory) too.
    pub over_copies_unkept_kind_host_memory: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::HostMemoryRestore`]: they count in [`over_copies_host_memory_restore`](Self::over_copies_host_memory_restore) too.
    pub over_copies_unkept_kind_host_memory_restore: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::DmaBuf`]: they count in [`over_copies_dma_buf`](Self::over_copies_dma_buf) too.
    pub over_copies_unkept_kind_dma_buf: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::DmaBufs`]: they count in [`over_copies_dma_bufs`](Self::over_copies_dma_bufs) too.
    pub over_copies_unkept_kind_dma_bufs: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::Dedicated`]: they count in [`over_copies_dedicated`](Self::over_copies_dedicated) too.
    pub over_copies_unkept_kind_dedicated: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::Surface`]: they count in [`over_copies_surface`](Self::over_copies_surface) too.
    pub over_copies_unkept_kind_surface: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::Spilled`]: they count in [`over_copies_spilled`](Self::over_copies_spilled) too.
    pub over_copies_unkept_kind_spilled: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::Linear`]: they count in [`over_copies_linear`](Self::over_copies_linear) too.
    pub over_copies_unkept_kind_linear: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::LinearFeatures`]: they count in [`over_copies_linear_features`](Self::over_copies_linear_features) too.
    pub over_copies_unkept_kind_linear_features: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::ViewStorage`]: they count in [`over_copies_view_storage`](Self::over_copies_view_storage) too.
    pub over_copies_unkept_kind_view_storage: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::Pitch`]: they count in [`over_copies_pitch`](Self::over_copies_pitch) too.
    pub over_copies_unkept_kind_pitch: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::RenderReach`]: they count in [`over_copies_render_reach`](Self::over_copies_render_reach) too.
    pub over_copies_unkept_kind_render_reach: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::Alignment`]: they count in [`over_copies_alignment`](Self::over_copies_alignment) too.
    pub over_copies_unkept_kind_alignment: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::ImageMemory`]: they count in [`over_copies_image_memory`](Self::over_copies_image_memory) too.
    pub over_copies_unkept_kind_image_memory: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::PlaneLayout`]: they count in [`over_copies_plane_layout`](Self::over_copies_plane_layout) too.
    pub over_copies_unkept_kind_plane_layout: u64,
    /// Of [`over_copies_unkept_kind`](Self::over_copies_unkept_kind), those of
    /// [`OverCause::Allocations`]: they count in [`over_copies_allocations`](Self::over_copies_allocations) too.
    pub over_copies_unkept_kind_allocations: u64,
    /// Idle allocations freed: by the block-maker thread one at a time, each once it had been idle,
    /// holding no live block, for 250 ms and for 1,024 of the device's events (its takes of blocks,
    /// its copies' spans of the staging regions and its command buffers committed), or once the
    /// device was quiet, nothing in flight and no event for a second, the reserve of a class that
    /// held no block included; and, whatever their age, by an allocation whose first call failed
    /// for want of memory, in its own pass ([`allocation_retries`](Self::allocation_retries)). By
    /// cause in [`idle_frees_by_cause`](Self::idle_frees_by_cause).
    pub allocations_freed: u64,
    /// `vkQueueSubmit2` calls that met one of the block-maker thread's `vkFreeMemory` calls, or one
    /// of an allocation's own pass of idle memory on another thread
    /// ([`maker_memory_calls`](Self::maker_memory_calls)): made while one was inside the driver, or
    /// inside the driver as one began. The block-maker thread's frees are an idle allocation's,
    /// an imported or exported block's given back, a texture's allocation of its own, a surface
    /// plane's import, and one it made and could not use. A
    /// driver may hold such a call until the free returns. A call made during a free is counted as
    /// it enters the driver, one that a free began beside as it returns.
    pub submissions_during_frees: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) those calls took, from each call to its
    /// return, in total: the time the driver may have held them behind the frees, with their own
    /// time in the driver. Each call's time is added as it returns.
    pub submit_call_nanos_during_frees: u64,
    /// Allocations of the pool's Shared class, unit or long, made within a second after an idle
    /// allocation of the class and of the same length was freed, which would have served the takes
    /// of this one: memory given back and taken again, the pool looping. Each free counts one such
    /// allocation at most. An allocation of another length, or past those freed, is the program's
    /// growth and is not counted. Each one counted costs its own `vkAllocateMemory` and, a second
    /// or more later, its free.
    pub shared_remade_after_frees: u64,
    /// As [`shared_remade_after_frees`](Self::shared_remade_after_frees), of the Private class.
    pub private_remade_after_frees: u64,
    /// The frees of [`allocations_freed`](Self::allocations_freed) by how long each allocation had
    /// been idle when its free began, in buckets of under 250 ms (a spilled allocation that
    /// emptied, freed at once, one freed for an allocation short of memory, or one over the long
    /// bound), 250 to 275 ms,
    /// 275 to 350 ms, 350 to 500 ms, 500 ms to 1 s, and 1 s or more.
    pub idle_frees_by_age: [u64; 6],
    /// The frees of [`allocations_freed`](Self::allocations_freed) by why each allocation was
    /// freed.
    pub idle_frees_by_cause: IdleFrees,
    /// Idle allocations taken again, by how long each had been idle: in buckets of under 50 ms,
    /// 50 to 100 ms, 100 to 250 ms, 250 to 500 ms, 500 ms to 1 s, 1 to 2 s, and 2 s or more. An
    /// allocation idle past 250 ms is taken again where fewer than 1,024 of the device's events
    /// came since it went idle ([`allocations_freed`](Self::allocations_freed)), and a class's
    /// reserve while the device is in use.
    pub idle_reuses_by_age: [u64; 7],
    /// The allocations of the pool's Private class made, on any thread, by length: the 16 MiB
    /// unit, then a long allocation, which a take longer than the unit makes for itself, of up to
    /// 32 MiB, 32 to 64 MiB, 64 to 128 MiB, 128 to 256 MiB, and over 256 MiB. Each bucket's
    /// [`count`](LenMakes::count) less the same bucket's at an earlier read is the makes between,
    /// and a long allocation is freed and made again where the idle rule frees it before its next
    /// take of the length.
    pub private_makes_by_len: [LenMakes; 6],
    /// Bytes the commits' copy-ins copy on the GPU from Managed buffers' bytes into their device
    /// copies: each range `didModifyRange:` named, once, at the first commit that names its buffer,
    /// on a device whose Managed buffers have device copies
    /// ([`Buffer::did_modify_range`](crate::Buffer::did_modify_range)).
    pub managed_bytes_captured: u64,
    /// Of [`over_copies`](Self::over_copies), those the commits' copy-ins make
    /// ([`managed_bytes_captured`](Self::managed_bytes_captured)): after a copy-in's copies into
    /// a device copy, one into the image of its own of each live texture over a range that meets
    /// them, whether or not a command buffer of the submission that takes the copy-in uses the
    /// texture. No Metal counterpart: Metal reads such a texture in place.
    pub over_copies_captured: u64,
    /// Of [`over_copies`](Self::over_copies), the copies into a texture's image that draws take
    /// where they reach the texture only at slots its rows would serve as they serve a kernel's
    /// slot: slots whose functions read, write or size it as a plain 2D texture and never sample
    /// it (`TextureSlot::rows`), for a use whose memory the rows take (the texture's rows are
    /// read only over device-local memory or on a device with unified memory, and never written
    /// over a Managed buffer's device copy), the texture not bound at another slot of the draw
    /// that reaches its image, not an attachment of the draw's pass and not declared through
    /// `use_resource`. Counted for a copy in at such a draw (the image stale after a write of
    /// the buffer), and for a copy in the upload that leads a submission where every use of the
    /// texture in each command buffer that leans on it was such a draw's. A draw of an indirect
    /// command buffer's commands counts none. A render pipeline's functions are not lowered for
    /// rows, so the draws take these copies. No Metal counterpart: Metal reads such a texture in
    /// place.
    pub over_copies_draw_rows: u64,
    /// Releases of a texture or a block while an upload not yet submitted held it: a texture
    /// whose last handle and last command buffer were gone, or a block given back, while a call's
    /// upload (a copy, a zero fill, a move home, an acquire of another API's writes) still held
    /// its image or its memory. Each such release has the uploads go at once, with no wait, so
    /// the memory goes back once they complete, with no later call.
    pub held_releases: u64,
    /// The bytes of the images and blocks [`held_releases`](Self::held_releases) counts.
    pub held_release_bytes: u64,
    /// Of [`held_releases`](Self::held_releases), each the first since the uploads not yet
    /// submitted came to hold the object: the sends those releases started, at most one for each
    /// upload holding a released object.
    pub held_release_starts: u64,
    /// Command buffers that ran untimed, their GPU start and end times 0
    /// ([`CommandBuffer::gpu_start_time`](crate::CommandBuffer::gpu_start_time)): at their first
    /// record, every pair of the device's timestamp pools was taken and the device made no new
    /// pool ([`Gauges::timestamp_pools`]).
    pub untimed_command_buffers: u64,
    /// Elements of set 1's sampler arrays written (`vkUpdateDescriptorSets`): a sampler state's or
    /// a constexpr sampler's placement and its going write only the elements whose sampler
    /// differs from what the index's element holds, so an equal state made at the index of one
    /// released, while work that used it is pending, writes none.
    pub sampler_element_writes: u64,
    /// Command buffers whose submission the completion thread saw signal its progress value while
    /// their timestamp pair read as not available, so their GPU start and end times stay 0
    /// ([`CommandBuffer::gpu_start_time`](crate::CommandBuffer::gpu_start_time)). A driver whose
    /// timestamps become available only after the signal it orders them before counts every such
    /// command buffer here; a submission the device cancelled at a reset, which signals having run
    /// nothing, counts too.
    pub stamps_not_available: u64,
    /// The runtime's own command buffers passed to `vkQueueSubmit2`, none of them a Metal command
    /// buffer: the uploads, each leading a submission or going alone (zero fills, moves home and
    /// the zeroing of new textures, staging copies, acquires of another API's writes, and copies
    /// between a texture over a buffer and its image of its own), and the Managed buffers'
    /// copy-ins ([`managed_bytes_captured`](Self::managed_bytes_captured)). Counted before the
    /// call, as [`submissions`](Self::submissions) is. They write no timestamps, and no command
    /// buffer's GPU times hold their run.
    pub runtime_command_buffers: u64,
    /// Rounds of the completion thread in which the progress semaphore's counter read a value
    /// that a host wait on it with a timeout of 0 then reported not reached, so nothing retired in
    /// that round. A command buffer retires only once a host wait has seen its submission's
    /// value, the order Vulkan defines for what the guest then reads; this counts a driver whose
    /// counter runs ahead of its wait.
    pub waits_behind_counter: u64,
    /// Acquires of memory another API shares, one for each part of a `vkQueueSubmit2` whose
    /// command buffers or uploads use any (an exported block, an exported surface's planes in
    /// place or its buffer, a Direct3D 11 plane, `Device::import_d3d11_surface` on Windows): one
    /// barrier of everything the part uses of it, from the other API's queue family, in a command
    /// buffer of the runtime's own ahead of everything in the part, after a global barrier from
    /// and to every stage; both counted in [`barriers`](Self::barriers). A call is one part,
    /// except where uploads the host waits for go ahead of a group's command buffers and use any:
    /// they are a part of their own, at the call's head, and the group's first part follows them
    /// in the call, acquiring only what they did not acquire. A group sent member by member acquires in each of its calls that uses any.
    /// Also one for each texture in place over a buffer in a dma-buf's import
    /// (`Device::import_dma_buf`, on Unix), whose move home acquires its image and the buffer's
    /// range under it from the foreign queue family, in the barrier of the upload's moves home.
    /// No Metal counterpart: an IOSurface needs no hand-over between APIs.
    pub external_acquires: u64,
    /// Releases of memory another API shares: one for each part of a `vkQueueSubmit2` that
    /// uses it ([`external_acquires`](Self::external_acquires)), one barrier of what it uses, in
    /// a command buffer of the runtime's own after everything in the part, which takes the part's
    /// last signals, where uploads the host waits for go as a part of their own, of what they use
    /// that the group's first part does not, and none where it uses all of it, that part's release
    /// handing back what both used; and one for each submission that carries the making of
    /// exported memory
    /// ([`Device::new_exported_block`](crate::Device::new_exported_block),
    /// [`Device::new_exported_surface`](crate::Device::new_exported_surface)), one barrier of
    /// what was made, a plane's first move out of the undefined layout among it, in a command
    /// buffer at the submission's head, ahead of any acquire. Each counted in
    /// [`barriers`](Self::barriers). No Metal counterpart, as above.
    pub external_releases: u64,
    /// `vkQueueSubmit2` calls whose command buffers keep a plane of a Direct3D 11 surface
    /// (`Device::import_d3d11_surface`, on Windows), or whose uploads copy into or out of one:
    /// each acquires those planes from `VK_QUEUE_FAMILY_EXTERNAL` in a command buffer of the
    /// runtime's own ahead of everything in it and releases them to it in another after
    /// everything, which takes its last signals, its progress value among them, both in the
    /// general layout, so Direct3D 11 owns the planes' memory between them and a command buffer
    /// is seen complete only after the release of the planes it used. A group sent as one
    /// submission counts once; a group that goes member by member, one `vkQueueSubmit2` a member,
    /// counts once for each of its calls that uses a plane, each handing over its own planes
    /// ([`d3d11_plane_parts`](Self::d3d11_plane_parts)), the uploads' going with its first.
    /// Uploads the host waits for that go ahead of a group's command buffers hand their planes
    /// over in a part of their own at the head of the group's first call, which still counts
    /// once ([`external_acquires`](Self::external_acquires)). Each acquire and release is one
    /// barrier, also counted in
    /// [`external_acquires`](Self::external_acquires),
    /// [`external_releases`](Self::external_releases) and [`barriers`](Self::barriers); the
    /// acquire follows a global barrier from and to every stage, also counted in `barriers`, so
    /// an earlier submission's release happens before it. Each command buffer counts in
    /// [`runtime_command_buffers`](Self::runtime_command_buffers). No Metal counterpart: an
    /// IOSurface needs no hand-over between APIs.
    pub d3d11_plane_submissions: u64,
    /// Of those [`d3d11_plane_submissions`](Self::d3d11_plane_submissions), the ones that are a
    /// part of a group sent member by member: each such `vkQueueSubmit2` whose command buffers
    /// or uploads use a Direct3D 11 plane acquires and releases that part's planes itself. 0 where
    /// no group with a plane went member by member. No Metal counterpart, as above.
    pub d3d11_plane_parts: u64,
    /// Surfaces made in place
    /// ([`Device::new_exported_surface`](crate::Device::new_exported_surface),
    /// [`SurfaceForm::InPlace`](crate::SurfaceForm::InPlace)).
    pub surfaces_in_place: u64,
    /// Surfaces made in the copy form
    /// ([`Device::new_exported_surface`](crate::Device::new_exported_surface),
    /// [`SurfaceForm::Copy`](crate::SurfaceForm::Copy)).
    pub surfaces_copied: u64,
    /// Textures over a buffer in an imported block made in place in the import's own memory, each
    /// counted at its making ([`Buffer::new_texture`](crate::Buffer::new_texture)): over a
    /// dma-buf's one import (`Device::import_dma_buf`, on Unix), whose move home is an acquire
    /// ([`external_acquires`](Self::external_acquires)), and over host memory's import
    /// ([`Device::import_host_memory`](crate::Device::import_host_memory)) on an integrated or CPU
    /// device, whose move home is between a save of the bytes under it and their write-back, two
    /// copies in [`over_copies_host_memory_restore`](Self::over_copies_host_memory_restore). No
    /// Metal counterpart: Metal's texture over a no-copy buffer is its bytes, with no move.
    pub textures_in_place_over_imports: u64,
    /// Contents lowered for a 4:2:2 texture (`GBGR422`, `BGRG422`): a compute or render state's
    /// content made at the first dispatch or draw that binds one at a slot its functions read, or
    /// that may reach one through a handle while one lives on the device
    /// (`LoweringInputs::chroma_pairs`, `LoweringInputs::chroma_handles`), each a translation
    /// and its pipelines' compiles at encode, counted also in
    /// [`translations_at_encode`](Self::translations_at_encode). No Metal counterpart: Metal's
    /// functions read the format's texels directly.
    pub chroma_contents: u64,
    /// Dispatches and draws that ran a content lowered for a 4:2:2 texture
    /// ([`chroma_contents`](Self::chroma_contents)). No Metal counterpart.
    pub chroma_launches: u64,
    /// Contents lowered for a texture of a format Metal holds in two planes (`YCBCR10_420_2P`,
    /// `RGB10_420_2P`, `YCBCR8_420_2P`, `RGB8_420_2P`, `RGB8_444_2P`, `YCBCR8_444_2P`,
    /// `RGB10A8_2P_XR10`), whose second plane is its element of set 2: a compute or render
    /// state's content made at the first dispatch or draw that binds one at a slot its functions
    /// read, or that may reach one through a handle while one lives on the device
    /// (`LoweringInputs::two_plane_slots`, `LoweringInputs::two_plane_handles`), each a
    /// translation and its pipelines' compiles at encode, counted also in
    /// [`translations_at_encode`](Self::translations_at_encode). No Metal counterpart: Metal's
    /// functions read the format's planes directly.
    pub two_plane_contents: u64,
    /// Dispatches and draws that ran a content lowered for a texture held in two planes
    /// ([`two_plane_contents`](Self::two_plane_contents)). No Metal counterpart.
    pub two_plane_launches: u64,
    /// Contents made a second time for a state made before the device's first texture or view of
    /// `BGRA10_XR` or `BGR10_XR`, or view of `RGB10A8_2P_XR10` without its second plane, that
    /// shaders may read: the state's own content reads no such texture, so its first draw or
    /// dispatch that binds one at a slot its functions sample or read as `float`, or, where they
    /// may reach a `float` colour texture through a handle, its first while one lives, or an
    /// earlier `finish_pipeline` of it, makes one that does. Those made at a draw or dispatch are
    /// counted also in [`translations_at_encode`](Self::translations_at_encode). A state made after
    /// that texture is made with it at once and counts nothing here. No Metal counterpart: Metal's
    /// functions read the formats directly.
    pub extended_contents: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`extended_contents`](Self::extended_contents) took, in total, each on the thread that made
    /// it: the translation and the shader modules. The content's `VkPipeline` is made after it, as
    /// a state's own is ([`finished_pipelines`](Self::finished_pipelines),
    /// [`first_use_unfinished_waits`](Self::first_use_unfinished_waits)). No Metal counterpart.
    pub extended_content_nanos: u64,
    /// Contents lowered for textures held as rows of their buffers: a compute state's content
    /// made at the first dispatch that binds such a texture at a slot that may take its rows
    /// (`LoweringInputs::texture_rows`), each a translation and its pipelines' compiles at encode,
    /// counted also in [`translations_at_encode`](Self::translations_at_encode). No Metal
    /// counterpart: Metal compiles a state whole when it is made.
    pub rows_contents: u64,
    /// Of the [`rows_contents`](Self::rows_contents), those no dispatch runs: their module reads
    /// the rows table of the textures a function reaches through a handle, which the runtime does
    /// not make, so their dispatches keep the copies. No Metal counterpart.
    pub rows_contents_unrun: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the
    /// [`rows_contents`](Self::rows_contents) took, in total, each on the encoding thread that
    /// made it. No Metal counterpart.
    pub rows_content_nanos: u64,
    /// The longest of the [`rows_contents`](Self::rows_contents), in nanoseconds of
    /// [`host_time`](crate::host_time); a maximum since the device was made. No Metal
    /// counterpart.
    pub rows_content_max_nanos: u64,
    /// Dispatches that reached a texture over a buffer as rows of its buffer at a slot, with no
    /// copy for that texture. No Metal counterpart: Metal's texture over a buffer is its bytes.
    pub rows_dispatches: u64,
    /// Exported blocks a public call handed out a device address of, each counted at the first:
    /// [`Buffer::gpu_address`](crate::Buffer::gpu_address) answering an address in one, and a
    /// texture buffer's storage element at an index over its bytes; the block's own handle states
    /// none ([`BlockInfo::gpu_address`](crate::BlockInfo::gpu_address)). A write through an
    /// address makes the textures over an exported block owe their copies in only once its
    /// address went out; 0 where none went out, as for a surface's block in the copy form whose
    /// buffer's address nothing read.
    pub exported_blocks_addressed: u64,
    /// Waits for the submission that carries the making of an exported surface or block
    /// ([`Surface::wait_until_ready`](crate::Surface::wait_until_ready),
    /// [`Block::wait_until_ready`](crate::Block::wait_until_ready)), on the consumer's thread:
    /// one per call that waits (a Direct3D 11 import's waits for nothing). The makes
    /// ([`Device::new_exported_surface`](crate::Device::new_exported_surface),
    /// [`Device::new_exported_block`](crate::Device::new_exported_block)) wait for none.
    pub surface_waits: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the surface waits took, in total.
    pub surface_wait_nanos: u64,
    /// The longest surface wait, in nanoseconds; a maximum since the device was made, so the
    /// difference of two reads does not apply to it.
    pub surface_wait_max_nanos: u64,
    /// The runtime's submissions the surface waits waited for, in total: at each wait's start,
    /// those of the device not yet complete, through the one that carries the making, which is
    /// among them unless it had completed before the wait began (a submission made after the
    /// make, for any command buffer, takes the making). Another API's work is not counted: a wait
    /// much longer than these submissions' GPU times waited behind work the runtime did not
    /// submit.
    pub surface_wait_submissions: u64,
    /// Waits on the GPU for the other API's release point of an exported surface
    /// (`Surface::wait_for_release`, on Linux): one for each semaphore a part of a
    /// `vkQueueSubmit2` waits for, that is for each surface whose pending release point the part
    /// takes, as the first part of its submission to hand that surface's memory over. A part that
    /// hands over two surfaces with points pending counts two; a part that hands over none counts
    /// none. The submit info the part's acquire starts waits for each semaphore at every stage.
    /// The acquire's barrier orders every later command on the device's queue after the wait, so
    /// the wait holds the queue, not only the work that uses the surface. No Metal counterpart: an
    /// IOSurface's consumer waits on its own side.
    pub surface_release_waits: u64,
    /// Release points given while another was pending on the same surface, merged with it into
    /// one sync file that signals once both have (the kernel's `SYNC_IOC_MERGE`), so a part waits
    /// for one sync file however many calls came before it
    /// ([`surface_release_waits`](Self::surface_release_waits)). No Metal counterpart.
    pub surface_release_merges: u64,
    /// Makes of a texture in place over host memory's import that restored the bytes under its
    /// image (the two copies in
    /// [`over_copies_host_memory_restore`](Self::over_copies_host_memory_restore)) and waited for
    /// that restore on the make's thread ([`Buffer::new_texture`](crate::Buffer::new_texture),
    /// [`Buffer::new_texture_in_place`](crate::Buffer::new_texture_in_place) and their fenced
    /// forms), each counted once its wait returned. No Metal counterpart: Metal's make touches no
    /// bytes and waits for nothing.
    pub restoring_makes: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the restoring makes given a
    /// [`RestoreFence`](crate::RestoreFence) waited for the GPU work already submitted, before
    /// the fence's `before`, in total: outside the span the fence holds. A make without a fence
    /// makes no such wait.
    pub restoring_make_drain_nanos: u64,
    /// The nanoseconds of [`host_time`](crate::host_time) the restoring makes waited for their
    /// restores, in total, inside the span a fence holds: from the flush of the uploads not yet
    /// submitted, which carry the restore, to the end of the wait for the progress value that
    /// flush gave. That wait holds the batch that carries the restore (every upload of any thread
    /// not yet submitted, and the copies into the images of a group's textures over a buffer that
    /// go in the same submission) and the GPU work submitted ahead of it.
    pub restoring_make_wait_nanos: u64,
    /// The runtime's submissions the restore waits waited for, in total: at each wait's start,
    /// those the completion thread had not yet seen complete, through the one that carries the
    /// restore, which is among them (a part of a group sent member by member, and a batch of
    /// uploads with a progress value of its own, each count as one). More than one for a make:
    /// its wait began behind work submitted ahead of its restore.
    pub restoring_make_wait_submissions: u64,
    /// Of the [`restoring_makes`](Self::restoring_makes), those whose restore went ahead of a
    /// group's command buffers in uploads that use memory another API shares (an exported block's
    /// or surface's, which an upload writes or holds, as a new buffer's zero fill in one, or which
    /// a group's copy into a texture's image reads): such uploads go as a part of their own, ahead
    /// of the group's first part in the same `vkQueueSubmit2`, which acquires that memory at its
    /// head and releases at its end what that first part does not use, ahead of its signal of the
    /// value the make waits for, so the make waited for that acquire and release and for none of
    /// the group's command buffers.
    pub restoring_makes_shared: u64,
    /// The nanoseconds of [`restoring_make_wait_nanos`](Self::restoring_make_wait_nanos) that
    /// the [`restoring_makes_shared`](Self::restoring_makes_shared) waited.
    pub restoring_make_shared_wait_nanos: u64,
    /// `vkQueueBindSparse` calls: one for each import over several dma-bufs
    /// (`Device::import_dma_bufs`, on Unix), binding its imports into its buffer. Each signals a
    /// value the next `vkQueueSubmit2` waits for.
    pub sparse_binds: u64,
    /// The block-maker thread's reads of the bind that the oldest block over several dma-bufs
    /// given back waits for, before it frees the block, that found the bind not yet complete on a
    /// live device: each is followed by another within a millisecond, which no retirement round
    /// may wake it for, and none follows once the bind completed or a read answered the device
    /// lost (`VK_ERROR_DEVICE_LOST`); a loss the runtime only learned of, such as one the consumer
    /// reports, ends none.
    pub sparse_bind_reads: u64,
    /// The longest time such a block waited for its bind, in nanoseconds of
    /// [`host_time`](crate::host_time): from the first of those reads that found the bind not yet
    /// complete to the read that found it complete, or that answered the device lost; a maximum
    /// since the device was made, so the difference of two reads does not apply to it. A record
    /// the block-maker thread keeps as it frees the block, read by no part of the runtime.
    pub sparse_bind_pending_max_nanos: u64,
    /// The runtime's own submissions that settled imports of host memory
    /// ([`Device::import_host_memory`](crate::Device::import_host_memory)) given back before any
    /// submission begun after their making: each one command buffer of one barrier, whose
    /// completion the imports' frees and releases wait for, and one for every such import given
    /// back by then. An import a command buffer used takes none. Not among
    /// [`submissions`](Self::submissions). No Metal counterpart.
    pub import_settles: u64,
    /// Imports of host memory held as they were given back, because no submission begun after
    /// their making had completed ([`Device::import_host_memory`](crate::Device::import_host_memory)):
    /// each is freed, and its release runs, only once one has. An import whose work completed
    /// before its last handle dropped is never among them. No Metal counterpart.
    pub imports_held: u64,
    /// The most of them held at once, each from its give-back to its `vkFreeMemory`. A maximum
    /// since the device was made, so the difference of two reads does not apply to it.
    pub imports_held_max: u64,
    /// The most bytes they held at once, by their blocks' lengths; the maximum's own, which need
    /// not be of the moment [`imports_held_max`](Self::imports_held_max) was.
    pub imports_held_bytes_max: u64,
    /// Resolves of render passes' multisample attachments (`MTLStoreActionMultisampleResolve`
    /// and `MTLStoreActionStoreAndMultisampleResolve`). One per attachment each time a rendering
    /// ends, including each [`rendering_interrupts`](Self::rendering_interrupts) interruption.
    /// A direct image resolve counts once per attachment
    /// ([`DriverBug::DrawlessResolve`](crate::floor::DriverBug::DrawlessResolve)).
    pub resolves: u64,
    /// No Metal counterpart: preprocess regions of indirect command buffers' executions made
    /// within a second after the device freed an idle one past its bound of idle regions (128
    /// MiB): regions given back and made again, each at its own `vkAllocateMemory`.
    pub preprocess_regions_remade: u64,
    /// No Metal counterpart: cache data of kernels past the stage bound that
    /// [`Device::fill_stage`](crate::Device::fill_stage) took from the consumer's helper and kept
    /// for the pipeline's makes: in the cache directory, one entry each, or in memory
    /// ([`stage_fills_unwritten`](Self::stage_fills_unwritten)).
    pub stage_fills: u64,
    /// No Metal counterpart: of [`stage_fills`](Self::stage_fills), those whose entry the cache
    /// directory did not take (a full disk, or a directory another user owns). The device holds
    /// the data of the last 4 in memory for its own makes, and a later device asks the helper for
    /// a compile already made.
    pub stage_fills_unwritten: u64,
    /// No Metal counterpart: `VkPipeline`s of kernels past the stage bound made from their
    /// entries' cache data alone, with `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT`,
    /// so the driver compiled nothing for them in this process. Each is counted in
    /// [`pipelines_created`](Self::pipelines_created) too.
    pub pipelines_from_stage_fills: u64,
    /// No Metal counterpart: render pipelines translated whose heaviest stage weighs more than
    /// the kernels' stage bound (`metal2vulkan::pipeline::COMPILED_STAGE_WEIGHT`), each a make
    /// of a state the device had not translated: past that bound a kernel compiles only in the
    /// consumer's capped helper, and a render stage compiles in this process with no cap up to
    /// the render stages' own bound, 99,109, past which it is refused
    /// ([`Gap::StageSize`](crate::Gap::StageSize)); the refused are counted too.
    pub render_makes_past_kernel_bound: u64,
    /// No Metal counterpart: the heaviest stage's entry weight of the
    /// [`render_makes_past_kernel_bound`](Self::render_makes_past_kernel_bound), 0 where there are
    /// none; a maximum since the device was made, so the difference of two reads does not apply
    /// to it.
    pub render_weight_past_kernel_bound_max: u64,
    /// No Metal counterpart: occlusion queries of a `Boolean` or `Counting` visibility result
    /// that a command ending the pass's rendering ended while they counted the draws (a memory
    /// barrier after draws that wrote memory, a move to the feedback layout, a copy recorded
    /// between two draws), the mode's next draw beginning the next query; those ended inside the
    /// rendering before a by-region barrier there, which orders a read at the fragments' own
    /// pixels ([`in_pass_barriers`](Self::in_pass_barriers)), the read's draw beginning the next,
    /// so no query spans such a barrier; and, on a device
    /// without `VK_EXT_shader_stencil_export`, those a draw whose fragment function writes
    /// `[[stencil]]` ended inside the rendering so that they count one of its draws by bits
    /// alone ([`stencil_bit_draws`](Self::stencil_bit_draws)): after its first, or, where it
    /// counts the draw that writes the depth, before its first while a query counts, that draw
    /// beginning the next. The result is their counts' sum
    /// ([`RenderCommandEncoder::set_visibility_result_mode`](crate::RenderCommandEncoder::set_visibility_result_mode)).
    pub visibility_queries_split: u64,
    /// No Metal counterpart: visibility results the runtime's sum kernel wrote, a record each:
    /// those of a mode whose queries a command or a draw by bits split
    /// ([`visibility_queries_split`](Self::visibility_queries_split)), and every mode's of a pass
    /// whose `visibilityResultType` is `Accumulate`, its result added or ORed into its word
    /// ([`RenderCommandEncoder::set_visibility_result_mode`](crate::RenderCommandEncoder::set_visibility_result_mode)).
    pub visibility_results_summed: u64,
    /// Blit copies refused because their source and destination share memory that no copy
    /// command orders as from the source before the copy
    /// ([`Gap::OverlappingCopy`](crate::Gap::OverlappingCopy)): rows of a texture in place over
    /// a buffer that meet the other side's shifted both ways, or not shifted, along each axis,
    /// and a whole level into a whole level between two textures placed in a heap whose memory
    /// meets. Copies the guest asked for that did not run.
    pub overlapping_copies_refused: u64,
    /// Heap textures' images moved from undefined to their home layout before a command that
    /// writes them (a dispatch's slot or declared write, a pass's attachment, a draw's write, a
    /// blit's destination) or a host write's copy ([`Texture::replace_region`]), because a write
    /// over their bytes through another resource of their heap left them stale since their last
    /// write (Vulkan's memory aliasing): in place, in a command buffer of its own that leads the
    /// command's part of its command buffer, or in the host write's upload ahead of its copy. No
    /// Metal counterpart.
    ///
    /// [`Texture::replace_region`]: crate::Texture::replace_region
    pub heap_moves: u64,
    /// On a device without `VK_EXT_shader_stencil_export`, the draws recorded beyond a draw's
    /// own for a pipeline state whose fragment function writes `[[stencil]]`: one for each
    /// stencil bit the draw's depth-stencil state can replace, and one that writes the depth last
    /// where the state writes it under a compare other than `Always` and `Never`
    /// ([`DrawKind::StencilOutput`](crate::DrawKind::StencilOutput) says where they are refused);
    /// a visibility result counts one of them alone
    /// ([`visibility_queries_split`](Self::visibility_queries_split)). 0 on a device with the
    /// extension. Metal draws once. A copy of bytes into a multisample
    /// texture's stencil records them too ([`sample_copies`](Self::sample_copies)): the 8 beyond
    /// its first, which clears the region's samples, one for each bit.
    pub stencil_bit_draws: u64,
    /// Blit copies between a buffer and the samples of a multisample texture's depth or stencil
    /// aspect ([`BlitCommandEncoder::copy_from_buffer`](crate::BlitCommandEncoder::copy_from_buffer)
    /// and its counterparts), which Vulkan's copy commands do not take: each one a rendering of
    /// the runtime's own draw into the texture, or one dispatch of its own kernel into the buffer.
    /// No Metal counterpart: Metal's blit copies them.
    pub sample_copies: u64,
    /// Render pipeline states made whose fragment module interpolates an input at a sample
    /// (`metal2vulkan::pipeline::GraphicsState::interpolates_at_sample`: Metal's
    /// `interpolate_at_sample`, or a `[[sample_id]]` read of a sample-qualified input), counted
    /// where the state's compiled content is made, once a content: a state that takes an earlier
    /// state's content counts nothing. Read from the translator's pipeline, no work run beside it.
    /// No Metal counterpart.
    pub sample_interpolating_states: u64,
    /// Renderings a render encoder ended and began again inside itself, loading what it stored,
    /// to record work between its draws (`crate::render_encoder`): a barrier (a memory barrier
    /// after a draw that wrote memory, or the one owed before a draw that reads an attachment
    /// through the feedback loop beyond its fragments' own pixels, through a texture's slot in a
    /// layered pass, or in a multisampled one),
    /// copies a draw or a visibility result mode needs first (of textures over a buffer in images
    /// of their own or over a Managed buffer's device copy, and into attachments' shadows),
    /// moves of attachments to the feedback layout or of heap textures, and an execution's count
    /// kernel. No Metal counterpart: a Metal render encoder is one pass.
    pub rendering_interrupts: u64,
    /// Mesh draws refused because an object or mesh threadgroup was within Metal's maximum for its
    /// stage and past the state's on this device, which the stage's Vulkan limits hold
    /// ([`Limit::MeshThreadgroupThreads`](crate::Limit::MeshThreadgroupThreads)): draws the guest
    /// asked for that did not run. No Metal counterpart.
    pub mesh_threadgroups_past_device: u64,
    /// Mesh draws recorded of a state without an object function: each one task workgroup of the
    /// state's launcher, which emits the mesh grid (`drawMeshThreadgroups:`, `drawMeshThreads:` and
    /// `drawMeshThreadgroupsWithIndirectBuffer:`). A draw of an empty grid records nothing and is
    /// not counted. No Metal counterpart.
    pub mesh_draws_launched: u64,
    /// Mesh draws recorded of a state with an object function whose object grid lay within the
    /// device's task limits: one `vkCmdDrawMeshTasksEXT` of its counts. No Metal counterpart.
    pub mesh_object_grids_whole: u64,
    /// Mesh draws recorded of a state with an object function whose object grid was past the
    /// device's task limits: one `vkCmdDrawMeshTasksIndirectEXT` of its pieces' records. No Metal
    /// counterpart.
    pub mesh_object_grids_in_pieces: u64,
    /// Executions of an indirect command buffer's commands that a render encoder recorded:
    /// [`RenderCommandEncoder::execute_commands_in_buffer`](crate::RenderCommandEncoder::execute_commands_in_buffer)
    /// and
    /// [`execute_commands_in_buffer_with_range`](crate::RenderCommandEncoder::execute_commands_in_buffer_with_range)
    /// calls that answered `Ok`, `executeCommandsInBuffer:withRange:` and
    /// `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:` (an empty range's
    /// included), each one execution. Metal counts none.
    pub indirect_executions: u64,
    /// The commands those executions' ranges named: a range the CPU gives, its length; a range a
    /// buffer holds, which only the GPU reads, the indirect command buffer's size, the most it
    /// runs. A frame that executes the same ranges of the same buffers counts the same. Metal
    /// counts none.
    pub indirect_execution_commands: u64,
    /// The runs of neighbouring commands of one pipeline state, primitive type and set of vertex
    /// buffer strides, each barrier of a command beginning one, that those executions drew, each an
    /// execution of its own on the device: of commands that set their own state
    /// ([`IndirectRenderCommand::set_render_pipeline_state`](crate::IndirectRenderCommand::set_render_pipeline_state)),
    /// every one, and of commands that inherit the encoder's, those of an execution of more than
    /// one. Metal counts none.
    pub indirect_state_runs: u64,
    /// The multi-draws over commands' records (`vkCmdDrawIndirect`, `vkCmdDrawIndirectCount`) those
    /// executions were recorded as, on a device without `VK_EXT_device_generated_commands`: one an
    /// execution, or a run of one pipeline state, of a buffer of one kind of draw, and of a buffer
    /// of two kinds two a command; a range past the device's `maxDrawIndirectCount` takes more.
    /// Commands whose fragment function reads a colour of the pass, where the device does not order
    /// that read, take one each, or two of a buffer of two kinds. None on a device with the
    /// extension. Metal counts none.
    pub indirect_record_draws: u64,
    /// Submissions whose `vkQueueSubmit2` answered out of host or device memory and that the
    /// submit thread made again, once, after a wait for the work submitted before it and a free
    /// of the pool's idle allocations: one each, whether the second call went or failed too.
    /// Metal counts none.
    pub submit_retries: u64,
    /// Command buffers that ended [`CommandBufferError::OutOfMemory`](crate::CommandBufferError::OutOfMemory):
    /// a part of their submission failed for want of memory twice, so they never ran. Metal
    /// counts none.
    pub command_buffers_out_of_memory: u64,
    /// Allocations of the pool, textures' allocations of their own and executions' preprocess
    /// regions whose first memory type answered out of device memory (a Shared one's out of host memory too) or reached the
    /// device's `maxMemoryAllocationCount`
    /// ([`Limit::MemoryAllocations`](crate::Limit::MemoryAllocations)), and that were made in that
    /// type once more after a free of the pool's idle allocations whose work had completed gave
    /// memory back: one each, whether the second call went or failed too. Metal counts none.
    pub allocation_retries: u64,
    /// Of [`allocation_retries`](Self::allocation_retries), those whose second call made the
    /// allocation: no spill and no error. Metal counts none.
    pub allocation_retries_made: u64,
    /// Recordings of the runtime's own command buffers on the submit thread (an upload's begin, a
    /// hand-over of memory another API shares, the moves of heap textures from undefined that a
    /// withdrawn submission's command buffers made) whose Vulkan call answered out of host or
    /// device memory and that the submit thread made again, once, from a new begin, after a free
    /// of the pool's idle allocations: one each, whether the second went or failed too. On Linux,
    /// the imports of a surface's release point into a semaphore (`Surface::wait_for_release`)
    /// made again so count here too. Metal counts none.
    pub record_retries: u64,
    /// Of [`rendering_interrupts`](Self::rendering_interrupts), those before the encoder's first
    /// draw: a render encoder begins its pass's rendering at its first command that needs it, and
    /// work recorded outside it before then goes ahead of it, but where that work reads or writes
    /// an image the rendering's load clears or its end resolves into (a move to the feedback
    /// layout of an attachment the pass clears, a copy of the level and layer it clears into the
    /// attachment's shadow, a copy of such a texture over a buffer), for which the rendering
    /// begins first and ends holding no draw: one `vkCmdBeginRendering` and `vkCmdEndRendering`
    /// pair, or a render pass object's begin and end, each with its attachments' load and store.
    /// No Metal counterpart.
    pub renderings_before_first_draw: u64,
    /// Calls of a render encoder's dynamic state setters whose value equals the one the encoder
    /// holds already: `set_viewport` and `set_viewports` (the same viewports, as many),
    /// `set_scissor_rect` and `set_scissor_rects` (the same rectangles once cut to the render
    /// area, as many), `set_cull_mode`, `set_front_facing_winding`, the stencil reference setters
    /// (once saturated) and `set_blend_color` (the same bits). Each changes nothing the next draw
    /// records. Metal counts none.
    pub repeated_state_sets: u64,
    /// Of the copies into a texture over a buffer in an image of its own by the Shared rules
    /// ([`over_copies`](Self::over_copies)), those a render encoder's begin records into one
    /// whose load action is `Clear` or `DontCare` over its whole image (the pass's Vulkan render
    /// area covers its level, its texture's only), which the load overwrites: none, as such a
    /// pass takes no copy in, and its first use of the texture in its command buffer's segment
    /// leans on no leading copy of its submission. No Metal counterpart.
    pub over_copies_before_clears: u64,
    /// The bytes of [`over_copies_before_clears`](Self::over_copies_before_clears).
    pub over_copy_bytes_before_clears: u64,
    /// Render encoders that ended without beginning their pass's rendering: one that drew
    /// nothing, whose load actions clear nothing, that resolves nothing and that holds no
    /// visibility result query records no `vkCmdBeginRendering` and `vkCmdEndRendering` pair (nor
    /// a render pass object's begin and end), as such a rendering would leave nothing Metal
    /// defines changed: its loads keep the texels, its stores store them, and a `DontCare` load
    /// or store leaves them undefined. Its barriers, and the copies its attachments owe, are
    /// recorded as any other pass's. This also counts a pass that resolves its colour images
    /// directly ([`DriverBug::DrawlessResolve`](crate::floor::DriverBug::DrawlessResolve)).
    /// No Metal counterpart: a Metal render encoder is one pass.
    pub renderings_not_begun: u64,
    /// The runtime's draws that load an `RGB8_444_2P`, `RGB8_420_2P`, `YCBCR8_420_2P`,
    /// `YCBCR8_444_2P` or `YCBCR10_420_2P` attachment's planes into its image of floats
    /// ([`Gauges::ycbcr_float_images`]), a converted one's converted as a read of it gives each
    /// texel, before its pass renders: one for
    /// each such attachment of a pass whose load action is `Load`, recorded as the pass begins.
    /// The clear of the image's band past a smaller attachment of the pass is a rendering with
    /// no draw, not counted here. Metal renders the planes' texels themselves.
    pub ycbcr_load_draws: u64,
    /// The runtime's draws that store an `RGB8_444_2P` or `RGB8_420_2P` attachment's image of
    /// floats into its planes, each channel the device's conversion to its 8-bit code: one for
    /// an `RGB8_444_2P` attachment, which writes both planes, and two for an `RGB8_420_2P` one,
    /// its luma plane and then its chroma plane, of a pass whose store action is not `DontCare`
    /// and that began its rendering, recorded as the pass ends. Metal stores the texels into the
    /// planes as its pass ends.
    pub ycbcr_store_draws: u64,
    /// The runtime's dispatches that store a converted attachment's image of floats into its
    /// planes (`YCBCR8_420_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`), each texel's codes worked by
    /// Metal's rule and written as the device rounds each code's value to the plane's code
    /// (`PrecisionNote::DeviceColorConversion`): one a stored attachment of a pass that began its
    /// rendering, over its store's reach where its load action is not `Load`, and over the box
    /// its draws cover where it is, none where they cover nothing, recorded as the pass ends.
    /// Metal stores the texels into the planes as its pass ends.
    pub ycbcr_store_dispatches: u64,
    /// Converted textures (`YCBCR8_420_2P`, `YCBCR8_444_2P`, `YCBCR10_420_2P`) of unknown usage
    /// made on a device whose linear tiling of a plane's format lacks storage features that the
    /// store needs and its optimal tiling has. Both planes are made without storage. A pass
    /// into such a texture is refused
    /// ([`YCbCrPlanesGap::LinearStorage`](crate::YCbCrPlanesGap::LinearStorage)). Counted as each
    /// is made. Metal renders into the planes of each.
    pub ycbcr_unstored_textures: u64,
    /// The image barriers the runtime records that move an image out of its home layout for a
    /// pass, a blit, a copy or a staging write, or back home after it, or between two layouts of
    /// such a use (a mipmap chain's level from the one it was written in to the one the next blit
    /// reads it in): each barrier of an image's range whose old and new layouts differ, the old
    /// neither undefined nor preinitialized (a discard, or a first move home), and neither the
    /// attachment feedback layout (a draw's read of an attachment through the loop,
    /// [`attachment_loop_reads`](Self::attachment_loop_reads)) nor the present layout. No Metal
    /// counterpart: Metal has no layouts.
    pub home_moves: u64,
    /// Takes from the pool on the consumer's threads, each whole: a block of
    /// [`Device::take_block`](crate::Device::take_block) and a texture block, carved from a free
    /// range or from an allocation the take made ([`take_makes`](Self::take_makes)); their bytes
    /// the blocks'.
    pub takes: Timed,
    /// The takes' waits for the pool's lock, which the block-maker thread and the other takes
    /// hold too; no bytes.
    pub take_lock_waits: Timed,
    /// Allocations a take made for itself on the consumer's thread, where no free range fit it:
    /// `vkCreateBuffer`, `vkAllocateMemory`, `vkBindBufferMemory`, the buffer's address and, for a
    /// Shared one, `vkMapMemory`, together; their bytes the allocations'. The `vkAllocateMemory`
    /// calls alone are [`shared_take_allocations`](Self::shared_take_allocations),
    /// [`private_take_allocations`](Self::private_take_allocations) and
    /// [`texture_block_allocations`](Self::texture_block_allocations).
    pub take_makes: Timed,
    /// The consumer's [`BlockMappings::map`](crate::BlockMappings::map) of those allocations, on
    /// the take's thread; their bytes the allocations'.
    pub take_maps: Timed,
    /// The takes' waits for the unit the block-maker thread was making when no free range fit
    /// them, each the rest of that make, where an allocation of the take's own would run beside
    /// it; their bytes the blocks'. A take that waited and then allocated, as the make failed, is
    /// in [`take_makes`](Self::take_makes) too.
    pub take_unit_waits: Timed,
    /// Allocations of the pool made ahead of need, off every take: the block-maker thread's, and
    /// each class's first in the device's making; timed as [`take_makes`](Self::take_makes)
    /// times a take's, their bytes the allocations'.
    pub maker_makes: Timed,
    /// The host's writes of zeros into a mapped block by
    /// [`Device::new_buffer`](crate::Device::new_buffer)'s `zero_from`, on the consumer's thread:
    /// `ptr::write_bytes` (the C library's `memset`) through the block's mapping; their bytes the
    /// zeros. A block the host does not map is zeroed by a GPU fill instead, which is not timed
    /// here ([`block_zero_fills`](Self::block_zero_fills)).
    pub zero_writes: Timed,
    /// Of the [`zero_writes`](Self::zero_writes), those into a block longer than
    /// [`MemoryClass::block_len`](crate::MemoryClass::block_len): a take past the pool's unit,
    /// which made its allocation on the consumer's thread
    /// ([`take_makes`](Self::take_makes)), zeroed through its mapping; their bytes the zeros.
    pub long_take_zero_writes: Timed,
    /// [`Device::new_exported_block`](crate::Device::new_exported_block) calls that made their
    /// block, each whole, on the consumer's thread; their bytes the allocations'. Its steps are
    /// timed apart: [`export_allocations`](Self::export_allocations),
    /// [`export_handles`](Self::export_handles) and [`export_claims`](Self::export_claims); the
    /// rest of a make is its buffer's creation, its memory's binding and its address.
    pub export_makes: Timed,
    /// Of those makes, each `vkAllocateMemory` of the block's allocation, dedicated to its buffer
    /// and exportable as its handle (`VkExportMemoryAllocateInfo`); their bytes the allocations'.
    pub export_allocations: Timed,
    /// Of those makes, each export of the allocation's handle (`vkGetMemoryFdKHR`,
    /// `vkGetMemoryWin32HandleKHR`); their bytes the allocations'.
    pub export_handles: Timed,
    /// Of those makes, each claim of the made block, which enters it in the device's map of
    /// claims; their bytes the allocations'.
    pub export_claims: Timed,
    /// Each wait of a texture's placement at its index for the arrays' lock, which every
    /// placement and vacating of an index takes; no bytes.
    pub texture_place_lock_waits: Timed,
    /// Each wait for the submit side's work lock of a new texture's or shadow's entry, or an
    /// acquired drawable's, in the next commit's upload, which moves it to its home layout, and
    /// of an exported block's or surface's, which owes its making there
    /// ([`Device::new_exported_block`](crate::Device::new_exported_block),
    /// [`Device::new_exported_surface`](crate::Device::new_exported_surface): one a make); no
    /// bytes.
    pub home_lock_waits: Timed,
    /// Each `vkCreateImage` of a texture's or a shadow's make and of an exported surface's
    /// planes; their bytes the images' memory requirements'.
    pub image_creates: Timed,
    /// Each `vkBindImageMemory` of those images; their bytes the images' memory requirements'.
    pub image_binds: Timed,
    /// Each `vkCreateImageView`: a texture's own views (a drawable's and a surface plane's among
    /// them), a texture view's, a shadow's and a render target's attachment views; no bytes.
    pub image_view_creates: Timed,
    /// Of the in-place makes of
    /// [`Device::new_exported_surface`](crate::Device::new_exported_surface), each
    /// `vkAllocateMemory` of the surface's exportable memory; their bytes the allocations'.
    pub surface_allocations: Timed,
    /// Of those makes, each export of the memory's handle (`vkGetMemoryFdKHR`,
    /// `vkGetMemoryWin32HandleKHR`): one for an opaque handle, and for a dma-buf one for each
    /// plane's import and two more; their bytes the allocation's.
    pub surface_handles: Timed,
    /// Each plan of a texture's make (a plane's stand-in's included), and of the heap's size and
    /// alignment answer
    /// ([`Device::heap_texture_size_and_align`](crate::Device::heap_texture_size_and_align)), so a
    /// heap's texture counts two: its format, usage and view formats as the device's profile
    /// answers them, and the device's image format queries
    /// (`vkGetPhysicalDeviceImageFormatProperties2`, up to seven a plan, and up to seven more
    /// where the texture is extended for its views' storage); no bytes.
    pub texture_plans: Timed,
    /// Each placement of a texture's elements at its index in set 1: its wait for the arrays' lock
    /// ([`texture_place_lock_waits`](Self::texture_place_lock_waits)) and its sampled, storage,
    /// feedback and second-plane elements' writes (`vkUpdateDescriptorSets`), with set 2's make
    /// where its first second plane makes it; no bytes.
    pub texture_elements: Timed,
}

/// No Metal counterpart: the calls of one part of the consumer's takes, buffer makes, exported
/// block makes, texture makes and exported surface makes ([`Metrics::takes`] and the others'),
/// each timed alone with [`host_time`](crate::host_time).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timed {
    /// The calls.
    pub count: u64,
    /// The bytes they took, made, mapped or wrote, as the part says.
    pub bytes: u64,
    /// Their nanoseconds, in total.
    pub total_nanos: u64,
    /// The longest, in nanoseconds; a maximum since the device was made, so the difference of two
    /// reads does not apply to it.
    pub longest_nanos: u64,
    /// The longest call's bytes, as the part counts them; with
    /// [`longest_nanos`](Self::longest_nanos), from the same call.
    pub longest_bytes: u64,
    /// Whether the longest call made an allocation of its own: for
    /// [`Metrics::takes`], a take no free range fit; every take make, maker make, export make,
    /// export allocation and surface allocation is one ([`Metrics::take_makes`],
    /// [`Metrics::maker_makes`], [`Metrics::export_makes`], [`Metrics::export_allocations`],
    /// [`Metrics::surface_allocations`]); false for the other parts.
    /// From the same call as [`longest_nanos`](Self::longest_nanos).
    pub longest_made: bool,
    /// Those longer than 1 ms.
    pub over_1_ms: u64,
    /// Those longer than 5 ms.
    pub over_5_ms: u64,
    /// Those longer than 20 ms.
    pub over_20_ms: u64,
}

/// No Metal counterpart: the `vkAllocateMemory` calls one site of the runtime made on the
/// consumer's threads, inside its calls ([`Metrics::texture_allocations`] and the other
/// sites'): each call, whether it succeeded or not, timed alone with
/// [`host_time`](crate::host_time). At a site of takes from the pool, also the takes that memory
/// made ahead of need served instead ([`takes_ahead`](Self::takes_ahead)).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SiteAllocations {
    /// The calls.
    pub count: u64,
    /// The bytes they asked for.
    pub bytes: u64,
    /// The longest call, in nanoseconds; a maximum since the device was made, so the difference
    /// of two reads does not apply to it.
    pub longest_nanos: u64,
    /// The bytes the longest call asked for; with [`longest_nanos`](Self::longest_nanos), from
    /// the same call.
    pub longest_bytes: u64,
    /// At a site of takes from the pool ([`Metrics::shared_take_allocations`],
    /// [`Metrics::private_take_allocations`], [`Metrics::texture_block_allocations`]): the takes
    /// that landed in an allocation the block-maker thread made ahead of need while the class
    /// held no wholly free unit, each the first take to land in it, so that no allocation made
    /// before it had room for the take. Each is a take that would otherwise have allocated at
    /// the site, on the consumer's thread. A take landing in a class's first allocation, made in
    /// the device's making, is not among them. 0 at the other sites.
    pub takes_ahead: u64,
    /// Those takes' bytes, each the block's length.
    pub takes_ahead_bytes: u64,
}

/// The idle allocations of the pool freed, by why ([`Metrics::idle_frees_by_cause`]). Metal has
/// no counterpart: it says nothing of the memory its device keeps.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdleFrees {
    /// Passed over: idle for 250 ms and for 1,024 of the device's events, both, with the
    /// device in use.
    pub passed_over: u64,
    /// Freed once the device was quiet: nothing in flight and no event for a second. The reserve
    /// of a class that held no block is among them; that of a class that holds one stays.
    pub quiet: u64,
    /// Freed whatever their age by an allocation whose first call failed for want of memory, in
    /// its own pass or the block-maker thread's ([`Metrics::allocation_retries`]), or by a replay
    /// that takes the device addresses it held
    /// ([`Device::take_block_replayed`](crate::Device::take_block_replayed)).
    pub short_of_memory: u64,
    /// A spilled allocation, out of device-local memory, that emptied, freed at once so the next
    /// allocation of its class tries device-local memory again.
    pub spilled: u64,
    /// A long allocation, made for a take longer than 16 MiB, freed whatever its age, once the
    /// work committed before it went idle retired, while its class's idle long allocations held
    /// more than 256 MiB: the oldest of them, never the newest.
    pub over_bound: u64,
}

/// Allocations of one length bucket made ([`Metrics::private_makes_by_len`]). Metal has no
/// counterpart.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LenMakes {
    /// The allocations made.
    pub count: u64,
    /// Their bytes.
    pub bytes: u64,
}

/// A thread's slot in [`Gauges::threads`], given back as it drops.
pub(crate) struct ThreadSlot {
    atomics: Arc<Atomics>,
    slot: Option<usize>,
}

impl Drop for ThreadSlot {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            self.atomics.threads[slot].store(0, Relaxed);
        }
    }
}

/// The calling thread's id as the OS numbers it: Linux's `gettid`, the Apple platforms'
/// `pthread_threadid_np`, Windows' `GetCurrentThreadId`; 0 on any other.
fn os_thread_id() -> u64 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `gettid` takes no argument and cannot fail.
        unsafe { libc::syscall(libc::SYS_gettid) as u64 }
    }
    #[cfg(target_vendor = "apple")]
    {
        let mut id = 0;
        // SAFETY: a null thread names the calling one, and `id` outlives the call.
        unsafe { libc::pthread_threadid_np(0 as libc::pthread_t, &mut id) };
        id
    }
    #[cfg(windows)]
    {
        // SAFETY: it takes no argument and cannot fail.
        u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() })
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple", windows)))]
    {
        0
    }
}

/// No Metal counterpart: the live count of each kind of resource. Every one is zero once the
/// device is torn down.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gauges {
    /// The OS id of each thread the device runs (its reaper, block-maker, submit, completion and
    /// host threads, and its cache directory's removal thread while one runs), in no order, 0 in a
    /// slot no thread holds; all 0 on an OS whose thread ids the runtime does not read. The
    /// harness tells the runtime's own threads from the driver's by them.
    pub threads: [u64; THREADS],
    /// 1 while a handle of the device is out, the consumer's or one a handler or a listener
    /// holds; 0 from the moment the last one drops, which starts the teardown. After
    /// [`Instance::wait_until_devices_torn_down`](crate::Instance::wait_until_devices_torn_down)
    /// answers false, 1 says a handle is still out; 0 with a thread in
    /// [`threads`](Self::threads) says the teardown still runs on that thread.
    pub handles_out: u64,
    /// Buffers.
    pub buffers: u64,
    /// Textures: each one's image and its views, until the reaper frees them and gives the
    /// block-maker thread their memory of their own to free.
    pub textures: u64,
    /// Sampler states.
    pub samplers: u64,
    /// Variants of sampler states, each a state bound with LOD clamps of its own, which a state
    /// keeps for its later binds or work not yet retired holds, each at a variant element of set
    /// 1's sampler arrays: at most 4,000
    /// ([`Limit::LodClampVariants`](crate::Limit::LodClampVariants)).
    pub lod_clamp_variants: u64,
    /// Runs of set 1's level elements textures hold, each a texture's single-level storage views
    /// from its first bind to a slot written or read at a level other than the constant 0 until it
    /// is released and its work retired: at most 4,096
    /// ([`Limit::LevelElements`](crate::Limit::LevelElements)).
    pub level_elements: u64,
    /// `VkPipeline`s.
    pub pipelines: u64,
    /// Compiled kernels: each the translation of one compute pipeline content (its descriptor's
    /// kernel, constant values, linked functions and compile fields), or of a content with the
    /// texture slots a dispatch bound to a texture written through its storage alias, which it
    /// declares as the alias and converts at, with its modules' words and their `VkPipeline`s,
    /// shared by every state of that content. One lives while a state, the device's map of
    /// kernels, or a command buffer not yet retired that dispatched it holds it.
    pub kernels: u64,
    /// `VkPipeline`s of compiled kernels' modules, each of one workgroup size, threadgroup memory
    /// lengths, imageblock size and tiles: the 8 each module made first, the 56 dispatched last
    /// past them, which it keeps for later dispatches, and those past them that command buffers
    /// not yet retired held at its last make.
    pub kernel_variants: u64,
    /// Words twins: `VkPipeline`s of modules that declare `SpecKey::TexelBufferWords`,
    /// specialized with it true, each made in the same make as its plain pipeline, which a draw or
    /// dispatch that binds a texture buffer held as words runs; also counted in
    /// [`kernel_variants`](Self::kernel_variants)' kernels' variants and in a render content's
    /// pipelines. Only a device that holds some format's texture buffer as words makes them.
    pub word_pipelines: u64,
    /// No Metal counterpart: graphics pipeline libraries live
    /// ([`Metrics::libraries_made`]): each held by its render content, as long as the content, and
    /// freed after the `VkPipeline`s linked from it. 0 on a device without the libraries.
    pub libraries: u64,
    /// Texture buffers held as words (`metal2vulkan::metal::format::texel_buffer_form` of each
    /// one's format and usage): while any lives, or where its encoder declared a heap, a draw or
    /// dispatch of a stage that reaches a texture buffer through a handle runs its words twin
    /// ([`word_pipelines`](Self::word_pipelines)).
    pub word_texture_buffers: u64,
    /// Textures over a buffer that may be reached as rows of their buffer: each a texel-buffer
    /// view of its bytes at its index's texel-buffer elements, freed once the texture is gone and
    /// its work retired. No Metal counterpart.
    pub rows_views: u64,
    /// Textures of `GBGR422` or `BGRG422`, held as their bytes: while any lives, a draw or
    /// dispatch of a stage that reaches a `float` colour texture through a handle
    /// (`PipelineInterface::handle_float_images`) runs the content lowered under
    /// `LoweringInputs::chroma_handles`.
    pub chroma_textures: u64,
    /// Textures of a format Metal holds in two planes, whose second plane is their element of set
    /// 2: while any lives, a draw or dispatch of a stage that reaches a `float` colour texture
    /// through a handle (`PipelineInterface::handle_float_images`) runs the content lowered under
    /// `LoweringInputs::two_plane_handles`. One made with `ShaderRead` usage counts from its making,
    /// and a render target made without it from the first read an encoder declares of it
    /// ([`use_resource`](crate::ComputeCommandEncoder::use_resource)).
    pub two_plane_textures: u64,
    /// Entries of the device's map of compiled contents, compute and render, which holds at most
    /// 2,048 and forgets the least recently used past them.
    pub kernel_entries: u64,
    /// Entries of the device's two maps of what a texture's plan asks it: its image format query's
    /// answers, by the query (at most 4,096), and the part of a plan its profile alone decides, by
    /// pixel format, texture type, usage, swizzle and sample count (at most 1,024). Each forgets
    /// the least recently used past its capacity, and both go with the device. No Metal
    /// counterpart.
    pub texture_facts: u64,
    /// Compiled render pipelines: each the translation of one render pipeline content (its
    /// descriptor's functions, their constant values and the fields that change the compile),
    /// with its shader modules and their `VkPipeline`s, shared by every state of that content.
    /// One lives while a state or the device's map of contents holds it.
    pub render_contents: u64,
    /// The image views textures keep for render passes: one for each level, first slice and
    /// layer count a pass rendered into, freed with the texture. A texture keeps at most one for
    /// each level and slice (each depth plane of a 3D texture's levels) and one more a level; past
    /// that, a new one first frees the least recently used one no command buffer in flight holds.
    pub attachment_views: u64,
    /// Command buffers not yet retired.
    pub command_buffers: u64,
    /// Held indices of set 1's arrays: one for each index a texture, a sampler state or a
    /// constexpr sampler owns. A placement that takes an index from another object adds none.
    pub descriptor_slots: u64,
    /// Live `VkDeviceMemory` allocations: those blocks are ranges of, the idle ones among them,
    /// each import's (one for each dma-buf of a block over several), and the runtime's own. Each counts against the device's
    /// `maxMemoryAllocationCount` ([`Limit::MemoryAllocations`](crate::Limit::MemoryAllocations)).
    pub blocks: u64,
    /// The pool's allocations, of both classes, that hold a block in use: a block the consumer
    /// took, a texture block, or one of the runtime's own. Counted where the pool keeps them, so an
    /// allocation the block-maker thread is making or freeing is not among them, where
    /// [`blocks`](Self::blocks) counts it; nor an idle one, the reserves among them, nor an
    /// import's or an export's allocation. Metal has no counterpart.
    pub allocations_in_use: u64,
    /// The parameter ring's 2 MiB blocks, each its own allocation, counted in
    /// [`blocks`](Self::blocks): the first, kept for the device's life, a block that holds one of
    /// the chunks the ring keeps for the device's life (the nil buffer, the zero range and the whole
    /// execution range), and each block made ahead of the ring's takes or by a take, until the idle
    /// rule frees it. Metal has no counterpart.
    pub ring_blocks: u64,
    /// Events and shared events (timeline semaphores).
    pub events: u64,
    /// `VkSampler`s the runtime holds: the default samplers of the sampler arrays, and the
    /// sampler states' device samplers, one for each create info. They count against the
    /// device's `maxSamplerAllocationCount`.
    pub device_samplers: u64,
    /// Bytes of Private memory that went to another memory type because the device-local one
    /// was out of memory: blocks whose [`BlockInfo::device_local`](crate::BlockInfo) is false and
    /// textures' allocations of their own.
    pub spilled_bytes: u64,
    /// Bytes of Managed buffers whose device copy the consumer placed in a Private block that
    /// spilled to another memory type than the Private one (device-local memory had no room when
    /// the block's allocation was made), so their kernels read host memory; counted per buffer
    /// while it lives. Metal has no counterpart.
    pub managed_spilled_bytes: u64,
    /// Bytes the runtime holds in host memory that count against the consumer's limit
    /// ([`DeviceOptions::host_memory_limit`](crate::DeviceOptions::host_memory_limit)): the
    /// pool's Shared allocations ([`shared_allocation_bytes`](Self::shared_allocation_bytes)) and
    /// the Private memory that spilled out of the Private memory type
    /// ([`spilled_bytes`](Self::spilled_bytes)), their sum once no allocation is being made. The
    /// staging of copies between textures and the CPU, the parameter ring's blocks, imported
    /// memory and Private memory in the Private type are not among them. Metal has no
    /// counterpart.
    pub host_bytes: u64,
    /// Bytes of the pool's live Shared allocations: the blocks handed out, the free ranges
    /// between them and the idle allocations, as `VkDeviceMemory` the device holds for the
    /// consumer's blocks. Metal's nearest counterpart is `MTLDevice.currentAllocatedSize`, which
    /// counts every class together.
    pub shared_allocation_bytes: u64,
    /// As [`shared_allocation_bytes`](Self::shared_allocation_bytes), of Private allocations.
    pub private_allocation_bytes: u64,
    /// Bytes of idle Shared allocations, which hold no block anyone holds: those the idle rule has
    /// not yet freed, which it frees once 250 ms and 1,024 of the device's events have passed
    /// since each went idle, and the reserve made ahead of need, the class's wholly free unit (one
    /// allocation of 16 MiB, at most). Once the device is quiet, the reserve alone where the
    /// class holds a block, and none where it holds none.
    pub shared_idle_bytes: u64,
    /// Bytes of idle Private allocations, as [`shared_idle_bytes`](Self::shared_idle_bytes) for
    /// Shared ones.
    pub private_idle_bytes: u64,
    /// How long the oldest idle Shared allocation the idle rule weighs (not the reserve) has been
    /// idle, in nanoseconds; 0 where none is. The rule frees it once 250 ms and 1,024 of the
    /// device's events have passed, or once the device is quiet, so on a device that runs fewer
    /// than 1,024 events in 250 ms this passes 250 ms. The block-maker thread sets which
    /// allocation it is in each of its passes, the one after each allocation goes idle or is
    /// taken again among them.
    pub shared_idle_age_nanos: u64,
    /// As [`shared_idle_age_nanos`](Self::shared_idle_age_nanos), of Private allocations.
    pub private_idle_age_nanos: u64,
    /// Bytes of the Shared reserve: the idle allocation made ahead of need that the idle rule does
    /// not free while the device is in use, nor once it is quiet while the class holds a block,
    /// the class's wholly free unit, the last idle one of 16 MiB in the order made.
    /// Counted in [`shared_idle_bytes`](Self::shared_idle_bytes) too. Set by the block-maker
    /// thread in each of its passes, as
    /// [`shared_idle_age_nanos`](Self::shared_idle_age_nanos) is.
    pub shared_reserve_bytes: u64,
    /// As [`shared_reserve_bytes`](Self::shared_reserve_bytes), of Private allocations.
    pub private_reserve_bytes: u64,
    /// Bytes of the Shared long allocations, each one a take longer than the 16 MiB unit made for
    /// itself, that a later take of its length holds: the whole allocation, until its block comes
    /// back.
    pub shared_long_reused_bytes: u64,
    /// As [`shared_long_reused_bytes`](Self::shared_long_reused_bytes), of Private allocations.
    pub private_long_reused_bytes: u64,
    /// Bytes of staging for copies between textures and the CPU (`replace_region`, `get_bytes`):
    /// the staging regions, 16 MiB each, at most four: the first from the first copy until the
    /// device is quiet and holds no block of the pool, and a further one from the copy that found
    /// no room and made it until no copy has used it for a second. A copy longer than a band goes
    /// through them in bands, and adds none.
    pub staging_bytes: u64,
    /// The translator's specialized entries and module decodes the device keeps for its pipeline
    /// creations: at most 32 entries and 16 decodes, the least recently used going past them.
    pub stage_entries: u64,
    /// The bytes those entries and decodes hold, each counted as the ledger bytes making it held:
    /// at most 64 MiB of entries and 32 MiB of decodes.
    pub stage_entry_bytes: u64,
    /// The size of the data in the device's `VkPipelineCache`, as `vkGetPipelineCacheData` gave
    /// it when the reaper last looked, once creation was quiet: at most 256 MiB at a look, past
    /// which the reaper replaces the cache with a fresh one, and this falls to the fresh one's.
    pub pipeline_cache_bytes: u64,
    /// Shadows, on a device without the attachment feedback loop, and on every device for a
    /// surface plane or a texture in place over a buffer whose linear image took no feedback
    /// usage: one image for each image a draw read as an attachment of its own pass through a
    /// texture, made at the first such draw and freed with the image.
    pub shadows: u64,
    /// The bytes of the shadows' memory.
    pub shadow_bytes: u64,
    /// Resolve images: one for each texture in place over a buffer whose linear image takes no
    /// attachment usage that a pass resolved into, made at the first such pass and freed with
    /// the texture ([`Metrics::resolve_copies`]).
    pub resolve_images: u64,
    /// The bytes of the resolve images' memory.
    pub resolve_image_bytes: u64,
    /// Render pass objects, on a device without the attachment feedback loop, where every pass
    /// renders through one (`VkRenderPass`): one for each attachment form the live render
    /// pipeline contents render into, and the ones the device keeps for its recent passes' forms,
    /// at most 256 (a pass's own, and, where its encoder ended its rendering early, the twin that
    /// loads every attachment), with those of the passes in flight. 0 on a device with the loop.
    pub render_passes: u64,
    /// Framebuffers, on a device without the attachment feedback loop: the ones the device keeps
    /// for its recent passes' views, at most 256, each until a later pass that finds none of its
    /// views drops it once its render pass object or a view is gone, with those of the passes in
    /// flight that the device no longer keeps or never kept (a pass with a plane's stand-in or a
    /// resolve image's view makes its own, freed as its command buffer retires). 0 on a device
    /// with the loop.
    pub framebuffers: u64,
    /// Plane stand-ins: optimal images a pass that mixes a surface plane whose `LINEAR` tiling
    /// renders only through `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` with another
    /// attachment renders or resolves into in the plane's place, at most one for each format of
    /// the plane, made at the first such pass and freed with the plane
    /// ([`Metrics::plane_copies_in`], [`Metrics::plane_copies_out`]).
    pub plane_stand_ins: u64,
    /// The bytes of the plane stand-ins' memory.
    pub plane_stand_in_bytes: u64,
    /// Images of floats: one `RGBA16Float` image, 8 bytes a texel, for each texture of
    /// `RGB8_444_2P`, `RGB8_420_2P`, `YCBCR8_420_2P`, `YCBCR8_444_2P` or `YCBCR10_420_2P` over a
    /// surface's two planes ([`Buffer::new_ycbcr_texture`](crate::Buffer::new_ycbcr_texture)) a
    /// pass rendered, made at the first such pass and freed with the texture: the pass renders it
    /// in the texture's place ([`Metrics::ycbcr_load_draws`], [`Metrics::ycbcr_store_draws`],
    /// [`Metrics::ycbcr_store_dispatches`]). Metal renders into the planes and holds no such
    /// image.
    pub ycbcr_float_images: u64,
    /// The bytes of the images of floats' memory.
    pub ycbcr_float_image_bytes: u64,
    /// Textures over a buffer the runtime holds in an image of their own, where the device's
    /// linear image does not take the texture or the buffer's bytes are imported
    /// ([`Buffer::new_texture`](crate::Buffer::new_texture)): the copies between them and their
    /// buffers are [`Metrics::over_copies`]. A view is its texture's. The rest of the textures over
    /// buffers are in place.
    pub textures_copied_over: u64,
    /// The `VkCommandBuffer`s the device's recorders hold, in use and idle: a recorder, one Metal
    /// command buffer's or one of the runtime's own submissions', holds one for each segment its
    /// largest use recorded (an event's wait or signal ends a segment) and one for each of its
    /// transient resolves, and keeps them for its next use. A driver may keep memory of its own
    /// for each: RADV keeps two mappings of 80 KiB and 16 KiB or more. Metal has no counterpart.
    pub recorder_command_buffers: u64,
    /// Of [`recorder_command_buffers`](Self::recorder_command_buffers), those of the idle
    /// recorders, at most 64 recorders.
    pub idle_recorder_command_buffers: u64,
    /// The device's timestamp query pools, each of 4096 queries, a pair for each command buffer
    /// from its first record until its times are read at its completion: made as command buffers
    /// need them, and kept until the device drops.
    pub timestamp_pools: u64,
    /// The device's occlusion query pools, each of 256 queries, for render encoders' visibility
    /// results: a command buffer takes them as its encoders set `Boolean` and `Counting` modes,
    /// and gives them back as it retires; at most 16 are kept free, and the rest destroyed.
    pub occlusion_pools: u64,
    /// The device's pools of sets of set 0, each of 256 sets, on a device whose kernels bind
    /// their buffers as storage buffers there (`Metrics::bound_dispatches`): command buffers
    /// share them, each taking sets in runs as its dispatches write sets and giving them back as
    /// it retires. A pool is free once every set taken from it is back; at most 16 are kept free
    /// besides the one sets are handed out from, and the rest destroyed.
    pub buffer_set_pools: u64,
    /// The device's pools of sets of set 3, the input attachments, each of 256 sets, on a device
    /// without the attachment feedback loop (`Metrics::attachment_in_place_reads`): command
    /// buffers share them as they share set 0's ([`buffer_set_pools`](Self::buffer_set_pools)),
    /// each taking one set for each pass whose draws read a colour attachment in place and giving
    /// them back as it retires; at most 16 are kept free besides the one sets are handed out from,
    /// and the rest destroyed.
    pub input_set_pools: u64,
    /// Set 2, the second-plane array, where it is made: 1 from the first texture of a format
    /// Metal holds in two planes to the device's drop, 0 before (`DeviceProfile::second_planes`
    /// in the translator). Its descriptors take memory only once it is made.
    pub second_plane_sets: u64,
    /// Imports whose memory is not yet freed: one for each imported block
    /// (`Device::import_dma_buf` on Unix,
    /// [`Device::import_host_memory`](crate::Device::import_host_memory)), and one for each
    /// dma-buf of a block over several (`Device::import_dma_bufs` on Unix). Each is also one
    /// of [`blocks`](Self::blocks).
    pub imports: u64,
    /// Exported blocks ([`Device::new_exported_block`](crate::Device::new_exported_block)) whose
    /// memory is not yet freed, an opaque handle's surface in place among them
    /// ([`Device::new_exported_surface`](crate::Device::new_exported_surface)): each is also one
    /// of [`blocks`](Self::blocks).
    pub exports: u64,
    /// Surface plane imports whose memory is not yet freed, each also one of
    /// [`blocks`](Self::blocks): a dma-buf surface's in place
    /// ([`Device::new_exported_surface`](crate::Device::new_exported_surface)), each its own
    /// dedicated import of the surface's dma-buf, a dma-buf surface's buffer among them, on Unix;
    /// and a Direct3D 11 texture's (`Device::import_d3d11_surface`), each its own dedicated
    /// import of the plane's handle, on Windows.
    pub surface_imports: u64,
    /// Surfaces' buffers in place ([`Surface::buffer`](crate::Surface::buffer)) not yet freed:
    /// an opaque handle's, a buffer on the surface's one allocation, and a dma-buf's, on one more
    /// import of the dma-buf, which is also one of [`surface_imports`](Self::surface_imports) and
    /// of [`blocks`](Self::blocks). A copy form's buffer is its block's, and not counted here.
    pub surface_buffers: u64,
    /// Textures' own imports of the dma-buf their buffer lies in, not yet freed: each texture over
    /// a buffer in a dma-buf's one import (`Device::import_dma_buf`, on Unix) in place as an
    /// explicit `DRM_FORMAT_MOD_LINEAR` image, on its own dedicated import of the dma-buf. Each is
    /// also one of [`blocks`](Self::blocks); their pages are the dma-buf's, counted once, in
    /// [`import_bytes`](Self::import_bytes), and in no other bytes gauge. At most half the
    /// device's `maxMemoryAllocationCount`: a texture past it is the counted copy
    /// ([`OverCause::Allocations`]).
    pub over_imports: u64,
    /// Bytes of textures' places in texture blocks: each placed texture's image size. Those
    /// blocks are Private blocks, counted in [`private_placed_bytes`](Self::private_placed_bytes)
    /// whole.
    pub texture_block_bytes: u64,
    /// Bytes of the texture blocks the device holds, each whole: the 16 MiB ones, and each
    /// texture's of its own length where it is longer. A block that empties goes back to the pool. Against [`texture_block_bytes`](Self::texture_block_bytes), the rest is the free
    /// bytes between places, which no place ever moves out of.
    pub texture_block_held_bytes: u64,
    /// Bytes of the sparse texture blocks: those holding a place whose places' bytes are less
    /// than a sixteenth of their length, each whole. Counted in
    /// [`texture_block_held_bytes`](Self::texture_block_held_bytes) too.
    pub texture_block_sparse_bytes: u64,
    /// The sparse texture blocks
    /// [`texture_block_sparse_bytes`](Self::texture_block_sparse_bytes) counts.
    pub texture_block_sparse_blocks: u64,
    /// Bytes of the pool's Private allocations that hold a block the consumer took
    /// ([`Device::take_block`](crate::Device::take_block)), each whole: 16 MiB units, and a long
    /// allocation that a take longer than one made for itself. No texture block lies in one: a
    /// texture block fills its allocation. The allocations are freed only once every block in
    /// them is given back.
    pub private_take_held_bytes: u64,
    /// Bytes of the Private blocks the consumer took and has not given back, which lie in those
    /// allocations: [`private_placed_bytes`](Self::private_placed_bytes) less the texture blocks.
    /// The live buffers placed in them are [`private_buffer_bytes`](Self::private_buffer_bytes).
    pub private_take_bytes: u64,
    /// Bytes of the sparse allocations among
    /// [`private_take_held_bytes`](Self::private_take_held_bytes): those whose blocks out are
    /// less than a sixteenth of their length, each whole.
    pub private_take_sparse_bytes: u64,
    /// The sparse allocations [`private_take_sparse_bytes`](Self::private_take_sparse_bytes)
    /// counts.
    pub private_take_sparse_allocations: u64,
    /// The pool's Private units, its allocations of 16 MiB
    /// ([`MemoryClass::block_len`](crate::MemoryClass::block_len)), that hold a block: blocks the
    /// consumer took, or a texture block, which fills its unit. An idle unit is not one, nor a
    /// long allocation. A unit goes back only once it holds nothing, and nothing moves out of one,
    /// so against
    /// [`private_unit_used_bytes`](Self::private_unit_used_bytes) the rest of their 16 MiB each
    /// is free bytes that only takes and places that fit them use.
    pub private_units: u64,
    /// Bytes in use inside the [`private_units`](Self::private_units): the lengths of the blocks
    /// the consumer took there, and the image sizes of the textures placed in their texture
    /// blocks.
    pub private_unit_used_bytes: u64,
    /// Bytes of textures' allocations of their own (shadows and counted copies' images among
    /// them), not in the pool.
    pub texture_own_bytes: u64,
    /// Bytes of live buffers in Shared blocks, each its length, Managed buffers' bytes among them:
    /// a buffer the consumer placed over another's bytes counts again.
    pub shared_buffer_bytes: u64,
    /// As [`shared_buffer_bytes`](Self::shared_buffer_bytes), of Private blocks, Managed buffers'
    /// device copies not among them.
    pub private_buffer_bytes: u64,
    /// Bytes of Shared blocks taken from the pool and not given back: against
    /// [`shared_allocation_bytes`](Self::shared_allocation_bytes), the rest of the pool's Shared
    /// allocations is [`shared_idle_bytes`](Self::shared_idle_bytes) and the free ranges between
    /// blocks.
    pub shared_placed_bytes: u64,
    /// As [`shared_placed_bytes`](Self::shared_placed_bytes), of Private blocks, texture blocks
    /// among them.
    pub private_placed_bytes: u64,
    /// Bytes of the imports [`imports`](Self::imports) counts, as each was allocated.
    pub import_bytes: u64,
    /// Bytes of the exports [`exports`](Self::exports) counts, each the size its
    /// [`Export`](crate::Export) names, as it was allocated: an exported block's allocation (a
    /// copy form surface's block among them) and an opaque handle's surface allocation in place.
    /// A dma-buf's surface in place counts in
    /// [`surface_import_bytes`](Self::surface_import_bytes) instead. Metal has no counterpart, as
    /// it has none of exports.
    pub export_bytes: u64,
    /// Bytes of the surface plane imports [`surface_imports`](Self::surface_imports) counts, as
    /// each was allocated.
    pub surface_import_bytes: u64,
    /// Releases the runtime has not yet done. Textures' indices, views and images, texture views'
    /// views, sampler states' indices and device samplers wait for the command buffers committed
    /// before them to retire, which may reach them through set 1 with no handle of them; none
    /// waits where nothing was in flight at the release. Once that work has retired, an index is
    /// vacated, so [`descriptor_slots`](Self::descriptor_slots) no longer counts it, and an object
    /// goes to the reaper thread. A released texture's image that an upload or a command buffer
    /// still holds counts from the release, but for one its buffer keeps for a copy back, which
    /// counts in [`managed_overs_released`](Self::managed_overs_released) until the upload that
    /// makes the copy takes it. An object the reaper thread is given counts until it has freed
    /// it, and an imported or exported block or memory of its own another object held, given back,
    /// counts until the block-maker thread has freed it. So once this reads 0 with no command
    /// buffer live, every release made before is done.
    pub releases_waiting: u64,
    /// Released textures over a Managed buffer's device copy, each in an image of its own
    /// ([`Buffer::new_texture`](crate::Buffer::new_texture) on a device without unified memory),
    /// whose images their buffers still keep for a copy back their written texels owe the device
    /// copy. The upload that leads the next submission makes each such copy, counted in
    /// [`Metrics::over_copies`](crate::Metrics::over_copies), and the image goes once that upload
    /// retires; a buffer released first drops its own uncopied. So at most the textures released
    /// since the last submission count here. Metal has no counterpart: its texture over a buffer
    /// shares the buffer's storage.
    pub managed_overs_released: u64,
    /// Bytes of memory the runtime let go of and handed to its block-maker thread to free, not yet
    /// freed: textures' and shadows' allocations of their own, surface plane imports, preprocess
    /// regions past the idle bound, the parameter ring's idle blocks and those of long `set_bytes`
    /// data, and the imported and exported blocks the consumer released, which first wait for the
    /// work committed before their release. Each counts from its give-back to its `vkFreeMemory`,
    /// which that thread makes one at a time, so give-backs the thread does not keep up with show
    /// here. A released texture's allocation of its own that waits for work in flight before it
    /// is handed over counts here only from then, and in
    /// [`texture_own_bytes`](Self::texture_own_bytes) until its free. Metal has no counterpart.
    pub unfreed_bytes: u64,
    /// The memory pool's frees in flight, on the block-maker thread or the thread of an allocation
    /// short of memory: each from where what it frees left the pool's hands (an idle allocation
    /// taken out of the pool, a parameter ring block out of the ring, an idle preprocess region,
    /// a staging region, or memory given back, from the look at whether the work it waits for
    /// is done, which ends the count where it is not) to its `vkFreeMemory`'s return, the
    /// consumer's [`BlockMappings::unmap`](crate::BlockMappings::unmap) of an allocation included.
    /// A quiet device's cut of an idle recorder's command buffers counts too, to its
    /// `vkTrimCommandPool`'s return.
    /// An idle allocation leaves the idle bytes as its free begins and [`blocks`](Self::blocks) as
    /// it ends, so while this is above 0, `blocks` counts memory that nothing holds any more. Metal
    /// has no counterpart.
    pub frees_in_flight: u64,
    /// Command buffers committed and not yet scheduled, as the submit thread last looked: each
    /// waits in its queue's list, its last segment not yet joined to a submission, held at an
    /// event's wait no one has met yet, behind such a one or an enqueued command buffer not yet
    /// committed, or for room. A command buffer that may reach past what it keeps
    /// (an argument buffer, a resource ID, a stored address) holds every release made after its
    /// commit while it waits so ([`releases_behind_unsubmitted`](Self::releases_behind_unsubmitted)).
    /// [`Metrics::longest_unsubmitted_nanos`](crate::Metrics::longest_unsubmitted_nanos) has the
    /// longest such wait. Metal has no counterpart.
    pub unsubmitted_command_buffers: u64,
    /// Releases waiting behind a command buffer committed, not yet submitted, that may reach past
    /// what it keeps, as the block-maker thread last looked: where the oldest release waiting
    /// (a texture's or a sampler state's index, views, image or sampler, or an imported or
    /// exported block given back) still waits for such a command buffer's submission, every
    /// release behind it counts. They go once it is submitted and has completed. Of
    /// [`releases_waiting`](Self::releases_waiting). Metal has no counterpart.
    pub releases_behind_unsubmitted: u64,
    /// Indirect command buffers alive, each with its records' block
    /// ([`Device::new_indirect_command_buffer`](crate::Device::new_indirect_command_buffer)).
    pub indirect_command_buffers: u64,
    /// Bytes of the preprocess regions executions of indirect command buffers hold: each taken
    /// at an execution's record and given back when its command buffer completes.
    pub preprocess_used_bytes: u64,
    /// Bytes of the preprocess regions no execution holds, kept for the next ones, at most 64 MiB.
    /// A region idle for 250 ms and 1,024 of the device's events is freed, and every idle one once
    /// the device is quiet, nothing in flight and no event for a second, so this falls to zero at
    /// rest; zero once the device is dropped.
    pub preprocess_idle_bytes: u64,
}
