//! The labels the device tests print their matrix records under (docs/VALIDATION.md, "The
//! matrix"): a record is `M2V-MATRIX <kind> <label>/<name> <value>`, and a key appears once per
//! leg, so no two runs of one leg print under one label.
//!
//! Every label is a row of [`Label`]'s table, and the device helpers
//! (`command::on_device::each_device` and the rest) take one. The table's tests hold the rest:
//! each name is a key's first part that `scripts/matrix/results.py` reads (lower-case letters,
//! digits and `_`) and is no other row's; a both-forms test's second run, on a device that keeps
//! one copy of a Managed buffer, prints under its label with [`TWO_COPIES`] after it, which ends
//! no row's name; and the tests' sources name each row once, in one test. Within a test, a label
//! runs once on each device (`command::on_device::run_settled`), so a loop or a second helper
//! call under one label fails there.

/// What a both-forms test's second run, through the two-copy view, appends to its label
/// ([`Label::two_copies`]).
pub(crate) const TWO_COPIES: &str = "_two_copies";

/// The table: each row a variant and the name its records' keys start with.
macro_rules! labels {
    ($($variant:ident = $name:literal,)*) => {
        /// A device test's label: the first part of the key of each matrix record its runs print
        /// (the device's gauges at its drop and its metrics, and the test's own records).
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum Label {
            $($variant,)*
        }

        impl Label {
            /// Every row, in the table's order.
            pub(crate) const ALL: &[Label] = &[$(Label::$variant,)*];

            /// The first part of the keys printed under this label.
            pub(crate) const fn name(self) -> &'static str {
                match self {
                    $(Label::$variant => $name,)*
                }
            }
        }
    };
}

impl Label {
    /// The label of a both-forms test's second run, through the two-copy view: its name with
    /// [`TWO_COPIES`] after it.
    pub(crate) fn two_copies(self) -> String {
        self.name().to_owned()
    }
}

impl std::fmt::Display for Label {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

labels! {
    Format10BitBorder = "10-bit border",
    Format422ContentMakeTime = "4:2:2 content make time",
    Format422LinearSampleTime = "4:2:2 linear sample time",
    Format422Refusals = "4:2:2 refusals",
    Format422TexturesOverASurfaceBuffer = "4:2:2 textures over a surface buffer",
    A8ViewOfR8 = "a8_view_of_r8",
    ABarrierOfBothMemFlagsOrdersDeviceDataAcrossWaves = "a_barrier_of_both_mem_flags_orders_device_data_across_waves",
    ABarrierOfBothMemFlagsOrdersThreadgroupDataAcrossWaves = "a_barrier_of_both_mem_flags_orders_threadgroup_data_across_waves",
    ABarrierOfMemDeviceOrdersDeviceDataAcrossWaves = "a_barrier_of_mem_device_orders_device_data_across_waves",
    ABarrierOfMemThreadgroupOrdersThreadgroupDataAcrossWaves = "a_barrier_of_mem_threadgroup_orders_threadgroup_data_across_waves",
    AFenceOfFlags1OrdersThreadgroupDataAcrossWaves = "a_fence_of_flags_1_orders_threadgroup_data_across_waves",
    AFenceOfFlags2OrdersDeviceDataAcrossWaves = "a_fence_of_flags_2_orders_device_data_across_waves",
    AFenceOfFlags3OrdersDeviceDataAcrossWaves = "a_fence_of_flags_3_orders_device_data_across_waves",
    AFenceOfFlags3OrdersThreadgroupDataAcrossWaves = "a_fence_of_flags_3_orders_threadgroup_data_across_waves",
    AliasApart = "alias_apart",
    AliasBuffers = "alias_buffers",
    AliasDraw = "alias_draw",
    AliasExamined = "alias_examined",
    AliasFirstUse = "alias_first_use",
    AliasHostWrite = "alias_host_write",
    AliasInPlace = "alias_in_place",
    AliasOrder = "alias_order",
    AliasReleased = "alias_released",
    AliasSplit = "alias_split",
    AliasedEncoders = "aliased encoders",
    AllocatedSize = "allocated_size",
    AllocationRetryCount = "allocation_retry_count",
    AllocationRetryFill = "allocation_retry_fill",
    AllocationRetryMaker = "allocation_retry_maker",
    AllocationRetryNoneIdle = "allocation_retry_none_idle",
    AllocationRetryPrivate = "allocation_retry_private",
    AllocationRetryShared = "allocation_retry_shared",
    AllocationSites = "allocation_sites",
    AlphaTest = "alpha_test",
    ArgumentSampling = "argument_sampling",
    ArgumentSamplingReleased = "argument_sampling_released",
    ArgumentTierGpuWritten = "argument_tier_gpu_written",
    ArgumentTierHeldRelease = "argument_tier_held_release",
    ArgumentTierIdleFree = "argument_tier_idle_free",
    ArgumentTierIndexed = "argument_tier_indexed",
    ArgumentTierPointerMembers = "argument_tier_pointer_members",
    ArgumentTierPrivate = "argument_tier_private",
    ArgumentTierReachingRelease = "argument_tier_reaching_release",
    ArgumentTierReleaseBeforeLater = "argument_tier_release_before_later",
    ArgumentTierSlotAddress = "argument_tier_slot_address",
    ArgumentTierStoredAddress = "argument_tier_stored_address",
    ArgumentTierUnreachedRelease = "argument_tier_unreached_release",
    ArgumentTierWritable = "argument_tier_writable",
    AttachmentClear = "attachment_clear",
    AttachmentLevels = "attachment_levels",
    AttachmentReads = "attachment_reads",
    AttachmentViewsArray = "attachment_views_array",
    AttachmentViewsCube = "attachment_views_cube",
    BarrierCount = "barrier count",
    Barycentrics = "barycentrics",
    BicubicDraw = "bicubic_draw",
    BicubicLine = "bicubic_line",
    BicubicTexels = "bicubic_texels",
    BindLocks = "bind_locks",
    BindWithoutIndex = "bind_without_index",
    BlitBufferAliases = "blit_buffer_aliases",
    BlitBufferAnyOffset = "blit_buffer_any_offset",
    BlitBufferToBuffer = "blit_buffer_to_buffer",
    BlitBufferUnderTexture = "blit_buffer_under_texture",
    BlitBuffers = "blit_buffers",
    BlitFill = "blit_fill",
    BlitHeapAliases = "blit_heap_aliases",
    BlitHostReach = "blit_host_reach",
    BlitOptions = "blit_options",
    BlitOverOneBuffer = "blit_over_one_buffer",
    BlitOverlapping = "blit_overlapping",
    BlitSurfaceBuffer = "blit_surface_buffer",
    BlitSynchronize = "blit_synchronize",
    BlitSynchronizeTexture = "blit_synchronize_texture",
    BlitTextures = "blit_textures",
    BlitWithin = "blit_within",
    BlockClones = "block_clones",
    BlockDrop = "block_drop",
    BlockHeldByEncoding = "block_held_by_encoding",
    BlockRetention = "block_retention",
    BlocksTeardown = "blocks_teardown",
    BorderSwizzle = "border_swizzle",
    Buffer2Gib = "buffer_2_gib",
    BufferAccesses = "buffer_accesses",
    BytePlanes = "byte planes",
    ClearNotes = "clear notes",
    Coherence = "coherence",
    CoherenceBlitSource = "coherence_blit_source",
    CoherenceEvent = "coherence_event",
    CoherenceFunctionTable = "coherence_function_table",
    CoherenceOver = "coherence_over",
    CoherencePoints = "coherence_points",
    CoherenceUpload = "coherence_upload",
    CoherenceUseHeap = "coherence_use_heap",
    CoherenceUseResource = "coherence_use_resource",
    CoherenceWritten = "coherence_written",
    CoherentTexels = "coherent_texels",
    CommandAbandon = "command_abandon",
    CommandBurst = "command_burst",
    CommandCalibration = "command_calibration",
    CommandChain = "command_chain",
    CommandContract = "command_contract",
    CommandCrossQueueOrder = "command_cross_queue_order",
    CommandEmpty = "command_empty",
    CommandEmptyStream = "command_empty_stream",
    CommandEnqueueThreads = "command_enqueue_threads",
    CommandFloor = "command_floor",
    CommandGroupApart = "command_group_apart",
    CommandGroupApartFeedsLate = "command_group_apart_feeds_late",
    CommandGroupApartPokes = "command_group_apart_pokes",
    CommandGroupApartSettles = "command_group_apart_settles",
    CommandGroupApartSignals = "command_group_apart_signals",
    CommandGroupOrder = "command_group_order",
    CommandGroupRun = "command_group_run",
    CommandGroupUnseen = "command_group_unseen",
    CommandHandlerHoldsNoSubmission = "command_handler_holds_no_submission",
    CommandHeldStarts = "command_held_starts",
    CommandHolds = "command_holds",
    CommandInFlight = "command_in_flight",
    CommandInfos = "command_infos",
    CommandLockWait = "command_lock_wait",
    CommandPairAgain = "command_pair_again",
    CommandPlaces = "command_places",
    CommandPools = "command_pools",
    CommandQueueLockWait = "command_queue_lock_wait",
    CommandQueues300 = "command_queues_300",
    CommandRelease = "command_release",
    CommandRoomInARound = "command_room_in_a_round",
    CommandSendNow = "command_send_now",
    CommandSignalParts = "command_signal_parts",
    CommandStageHistograms = "command_stage_histograms",
    CommandStates = "command_states",
    CommandTimes = "command_times",
    CommandTimesLate = "command_times_late",
    CommandTwoQueues = "command_two_queues",
    CommandTwoQueuesEvent = "command_two_queues_event",
    CommandTwoQueuesSent = "command_two_queues_sent",
    CommandTwoQueuesSignals = "command_two_queues_signals",
    CommandTwoQueuesSplitSignals = "command_two_queues_split_signals",
    CommandUnheld = "command_unheld",
    CommandUntimed = "command_untimed",
    CommandWaitBeforeCommit = "command_wait_before_commit",
    CommandWaitSplitBusy = "command_wait_split_busy",
    CommandWaitSplitSettled = "command_wait_split_settled",
    CommandWaitSplitSharer = "command_wait_split_sharer",
    CommitReturns = "commit_returns",
    CompletionOrder = "completion_order",
    CompressedDecodeNote = "compressed_decode_note",
    ComputeAbsentRead = "compute_absent_read",
    ComputeAddressedAndViewed = "compute_addressed_and_viewed",
    ComputeAddressedAndViewedAddressForm = "compute_addressed_and_viewed_address_form",
    ComputeAddressedAndViewedWithoutInt64Atomics = "compute_addressed_and_viewed_without_int64_atomics",
    ComputeAnsweredEarly = "compute_answered_early",
    ComputeArgumentTextureMasked = "compute_argument_texture_masked",
    ComputeBarrierSources = "compute_barrier_sources",
    ComputeBarriers = "compute_barriers",
    ComputeBothFlags = "compute_both_flags",
    ComputeBound = "compute_bound",
    ComputeCounts = "compute_counts",
    ComputeDeclaredBound = "compute_declared_bound",
    ComputeDispatchVariant = "compute_dispatch_variant",
    ComputeFenceLast = "compute_fence_last",
    ComputeFinishAndPrepare = "compute_finish_and_prepare",
    ComputeFloatArenaAtTheLimit = "compute_float_arena_at_the_limit",
    ComputeFloatArenaReader = "compute_float_arena_reader",
    ComputeHeapIds = "compute_heap_ids",
    ComputeHostReach = "compute_host_reach",
    ComputeIndirect = "compute_indirect",
    ComputeIndirectAfterWrite = "compute_indirect_after_write",
    ComputeIndirectOffset = "compute_indirect_offset",
    ComputeIndirectPlace = "compute_indirect_place",
    ComputeLengthPastTheAnswer = "compute_length_past_the_answer",
    ComputeLocks = "compute_locks",
    ComputeMakeTimes = "compute_make_times",
    ComputeMisalignedAddress = "compute_misaligned_address",
    ComputeMisalignedBinds = "compute_misaligned_binds",
    ComputeNilRead = "compute_nil_read",
    ComputeObserver = "compute_observer",
    ComputePrecise = "compute_precise",
    ComputePrepare = "compute_prepare",
    ComputePrepareRecorded = "compute_prepare_recorded",
    ComputePrepareSimd = "compute_prepare_simd",
    ComputeQuadEdge = "compute_quad_edge",
    ComputeQuads = "compute_quads",
    ComputeRefusals = "compute_refusals",
    ComputeRing = "compute_ring",
    ComputeRowBarrier = "compute_row_barrier",
    ComputeRowBarrierAcrossWaves = "compute_row_barrier_across_waves",
    ComputeRowCells = "compute_row_cells",
    ComputeScanAtTheToldLimit = "compute_scan_at_the_told_limit",
    ComputeSimd = "compute_simd",
    ComputeSimdShape = "compute_simd_shape",
    ComputeStageInDynamicStride = "compute_stage_in_dynamic_stride",
    ComputeStageInInstructions = "compute_stage_in_instructions",
    ComputeStageInPartialThreadgroup = "compute_stage_in_partial_threadgroup",
    ComputeStageInRegion = "compute_stage_in_region",
    ComputeStageInSteps = "compute_stage_in_steps",
    ComputeStageInUnbuilt = "compute_stage_in_unbuilt",
    ComputeThreadgroupStart = "compute_threadgroup_start",
    ComputeTo2Gib = "compute_to_2_gib",
    ComputeTranslated = "compute_translated",
    ComputeTwelveSlotsInstructions = "compute_twelve_slots_instructions",
    ComputeUnboundRead = "compute_unbound_read",
    ComputeUnboundReadThenRead = "compute_unbound_read_then_read",
    ComputeUnboundWrite = "compute_unbound_write",
    ComputeUnitAxes = "compute_unit_axes",
    ComputeVariantAnswers = "compute_variant_answers",
    ComputeVariantMade = "compute_variant_made",
    ComputeVectorWords = "compute_vector_words",
    ComputeVoteWordAtTheLimit = "compute_vote_word_at_the_limit",
    ComputeWithoutEffects = "compute_without_effects",
    ComputeWpsPartialSimdgroups = "compute_wps_partial_simdgroups",
    ComputeWpsPartialSimdgroupsFreed = "compute_wps_partial_simdgroups_freed",
    ComputeWpsPartialSimdgroupsRacing = "compute_wps_partial_simdgroups_racing",
    ComputeWpsRagged = "compute_wps_ragged",
    ConstantViews = "constant_views",
    ConstantViewsMoved = "constant_views_moved",
    ConstantViewsOffAlignment = "constant_views_off_alignment",
    ConstantViewsRefused = "constant_views_refused",
    ConstantViewsUnpadded = "constant_views_unpadded",
    ConstantViewsWordBound = "constant_views_word_bound",
    ContentDigest = "content_digest",
    CopyCause = "copy cause",
    CopyInOutsideTheSpan = "copy-in outside the span",
    CopyOutRows = "copy_out_rows",
    CubeArray = "cube array",
    CubeViewOfA2DArray = "cube view of a 2D array",
    CubeCompatibleMemory = "cube-compatible memory",
    CubeReads = "cube_reads",
    D3d11CopySplit = "d3d11_copy_split",
    D3d11PartialReads = "d3d11_partial_reads",
    D3d11Reads = "d3d11_reads",
    D3d11RenderedSince = "d3d11_rendered_since",
    D3d11TailOwnPixel = "d3d11_tail_own_pixel",
    DeclaredStorageElements = "declared storage elements",
    DeclaredStorageElementsInDraws = "declared storage elements in draws",
    DeepThreadgroups = "deep_threadgroups",
    DeepThreadgroupsGridWords = "deep_threadgroups grid_words",
    DeepThreadgroupsLiteralSizes = "deep_threadgroups literal sizes",
    DefaultSamplePositions = "default_sample_positions",
    DepthPlanes = "depth_planes",
    DepthStencilCopy = "depth_stencil_copy",
    DepthStencilRoute = "depth_stencil_route",
    DeviceLoss = "device_loss",
    DeviceTeardown = "device_teardown",
    DeviceThreads = "device_threads",
    DispatchTiles = "dispatch tiles",
    DispatchTilesRequired = "dispatch tiles required",
    DispatchTilesVariant = "dispatch tiles variant",
    DivergentInterpolation = "divergent_interpolation",
    DmaBufRule = "dma_buf_rule",
    DmaBufsSubmitCost = "dma_bufs_submit_cost",
    DrawAbsentRead = "draw_absent_read",
    DrawAfterSampleCopy = "draw_after_sample_copy",
    DrawAmplificationCount = "draw_amplification_count",
    DrawBaseInstance = "draw_base_instance",
    DrawConstantStep = "draw_constant_step",
    DrawCounts = "draw_counts",
    DrawDepth = "draw_depth",
    DrawDepthInstructions = "draw_depth_instructions",
    DrawDepthRange = "draw_depth_range",
    DrawDepthTests = "draw_depth_tests",
    DrawDualSource = "draw_dual_source",
    DrawFourSamples = "draw_four_samples",
    DrawIndexPlace = "draw_index_place",
    DrawIndexedPatches = "draw_indexed_patches",
    DrawIndirect = "draw_indirect",
    DrawIndirectOffset = "draw_indirect_offset",
    DrawLineClass = "draw_line_class",
    DrawLineRule = "draw_line_rule",
    DrawLines = "draw_lines",
    DrawLocks = "draw_locks",
    DrawMisalignedAddress = "draw_misaligned_address",
    DrawOffsets = "draw_offsets",
    DrawPatches = "draw_patches",
    DrawPatchesBaseInstance = "draw_patches_base_instance",
    DrawPatchesBoundStride = "draw_patches_bound_stride",
    DrawPatchesConstantPoints = "draw_patches_constant_points",
    DrawPatchesCopiedPoints = "draw_patches_copied_points",
    DrawPatchesFullRange = "draw_patches_full_range",
    DrawPatchesFullRange128 = "draw_patches_full_range_128",
    DrawPatchesIndirect = "draw_patches_indirect",
    DrawPatchesInstructions = "draw_patches_instructions",
    DrawPatchesPrimitiveIds = "draw_patches_primitive_ids",
    DrawPatchesPrimitiveIdsIndexed = "draw_patches_primitive_ids_indexed",
    DrawPatchesRefused = "draw_patches_refused",
    DrawPatchesSpilled = "draw_patches_spilled",
    DrawPointSizeClass = "draw_point_size_class",
    DrawPointSizes = "draw_point_sizes",
    DrawPoints = "draw_points",
    DrawRefused = "draw_refused",
    DrawSampleCount = "draw_sample_count",
    DrawSampled = "draw_sampled",
    DrawSignedAttribute = "draw_signed_attribute",
    DrawStageIn = "draw_stage_in",
    DrawStencil = "draw_stencil",
    DrawStepRate = "draw_step_rate",
    DrawTessellationIgnored = "draw_tessellation_ignored",
    DrawTriangles = "draw_triangles",
    DrawUnreadAttribute = "draw_unread_attribute",
    DrawVertexStores = "draw_vertex_stores",
    DrawWordBound = "draw_word_bound",
    EndStamp = "end stamp",
    EventChain = "event_chain",
    EventConfirmedReads = "event_confirmed_reads",
    EventHostAbove = "event_host_above",
    EventHostFloor = "event_host_floor",
    EventHostSetBetween = "event_host_set_between",
    EventHostWaits = "event_host_waits",
    EventLargestValue = "event_largest_value",
    EventListenerOrder = "event_listener_order",
    EventListeners = "event_listeners",
    EventLowerSignal = "event_lower_signal",
    EventManyPending = "event_many_pending",
    EventRace = "event_race",
    EventSignalDropped = "event_signal_dropped",
    EventSignalThreeDeep = "event_signal_three_deep",
    EventSignalsCounted = "event_signals_counted",
    EventValueConfirmedOnce = "event_value_confirmed_once",
    EventWaitScheduled = "event_wait_scheduled",
    Export = "export",
    ExportImage = "export_image",
    ExportSubmits = "export_submits",
    ExportedOvers = "exported_overs",
    ExtendedRangeArgumentBuffer = "extended-range argument buffer",
    ExtendedRangeKernels = "extended-range kernels",
    ExtendedRangeSRGBTwins = "extended-range sRGB twins",
    ExtendedRangeTargets = "extended-range targets",
    FailedIdleWait = "failed_idle_wait",
    FailedRecordMaking = "failed_record_making",
    FailedRecordMakingBeginTwice = "failed_record_making_begin_twice",
    FailedRecordMakingEndTwice = "failed_record_making_end_twice",
    FailedRecordSide = "failed_record_side",
    FailedRecordSideBeginTwice = "failed_record_side_begin_twice",
    FailedRecordStagedBegin = "failed_record_staged_begin",
    FailedRecordStagedEnd = "failed_record_staged_end",
    FailedRecordUploadEnd = "failed_record_upload_end",
    FailedRecordWithdrawn = "failed_record_withdrawn",
    FailedRecordWithdrawnBeginTwice = "failed_record_withdrawn_begin_twice",
    FailedRecordWithdrawnEndTwice = "failed_record_withdrawn_end_twice",
    FailedRecordWritten = "failed_record_written",
    FailedRecordWrittenBeginTwice = "failed_record_written_begin_twice",
    FailedRecordWrittenEndTwice = "failed_record_written_end_twice",
    FailedRestoreWait = "failed_restore_wait",
    FailedSubmitApart = "failed_submit_apart",
    FailedSubmitHeap = "failed_submit_heap",
    FailedSubmitRetried = "failed_submit_retried",
    FailedSubmitTwice = "failed_submit_twice",
    FailedSubmitZero = "failed_submit_zero",
    FailedWakeOwed = "failed_wake_owed",
    FaultRecent = "fault_recent",
    FaultRecentRead = "fault_recent_read",
    FenceEmptyWait = "fence_empty_wait",
    FenceGroup = "fence_group",
    FenceGroupLater = "fence_group_later",
    FenceGroupRender = "fence_group_render",
    FenceHeld = "fence_held",
    FenceNeverUpdated = "fence_never_updated",
    FenceRoom = "fence_room",
    Fences = "fences",
    Fetch = "fetch",
    FetchA8 = "fetch_a8",
    FetchArray = "fetch_array",
    FetchOver = "fetch_over",
    FetchRenderTarget = "fetch_render_target",
    FetchStorage = "fetch_storage",
    FetchSurface = "fetch_surface",
    FilterNest = "filter nest",
    FilterNestSwitched = "filter nest switched",
    FlatCenter = "flat_center",
    FloatDepthUpload = "float_depth_upload",
    Floor = "floor",
    FragmentSimdFills = "fragment_simd_fills",
    FragmentSubgroupSize = "fragment_subgroup_size",
    FunctionTables = "function_tables",
    HalfSimdReductions = "half_simd_reductions",
    HandlerOrders = "handler_orders",
    Heap = "heap",
    HeapAtomicGroupMembers = "heap atomic group members",
    HeapTextureAtomics = "heap texture atomics",
    HeapTextureBuffers = "heap texture buffers",
    HeapTextureLevels = "heap texture levels",
    HeapAliasAcross = "heap_alias_across",
    HeapAliasArraysAcross = "heap_alias_arrays_across",
    HeapAliasArraysOne = "heap_alias_arrays_one",
    HeapAliasMovedOver = "heap_alias_moved_over",
    HeapAliasNextCommandBuffer = "heap_alias_next_command_buffer",
    HeapAliasOne = "heap_alias_one",
    HeapAliasOneEncoder = "heap_alias_one_encoder",
    HeapAliasOtherQueue = "heap_alias_other_queue",
    HeapAliasSteps = "heap_alias_steps",
    HeapViews = "heap_views",
    HeldLoopReads = "held_loop_reads",
    HeldReadWalks = "held_read_walks",
    HostByType = "host_by_type",
    HostBytes = "host_bytes",
    HostFence = "host_fence",
    HostInPlace = "host_in_place",
    HostMake = "host_make",
    IcbCaches = "icb_caches",
    IcbEmptiesNoIndices = "icb_empties_no_indices",
    IcbEmptiesNoInstances = "icb_empties_no_instances",
    IcbEmptiesNone = "icb_empties_none",
    IcbEmptiesPart16 = "icb_empties_part_16",
    IcbEmptiesPart32 = "icb_empties_part_32",
    IcbEmptiesReset0 = "icb_empties_reset_0",
    IcbEmptiesReset015 = "icb_empties_reset_0_15",
    IcbEmptiesReset031 = "icb_empties_reset_0_31",
    IcbEmptiesReset1631 = "icb_empties_reset_16_31",
    IcbEmptiesReset3263 = "icb_empties_reset_32_63",
    IcbEncodedDraws = "icb_encoded_draws",
    IcbEncodedIndexedPatchDraws = "icb_encoded_indexed_patch_draws",
    IcbEncodedPatchDraws = "icb_encoded_patch_draws",
    IcbEncodedPlainDraws = "icb_encoded_plain_draws",
    IcbEncoderBind = "icb_encoder_bind",
    IcbEncoderCount = "icb_encoder_count",
    IcbExecutionInstructions = "icb_execution_instructions",
    IcbHeldThenDispatch = "icb_held_then_dispatch",
    IcbNilBind = "icb_nil_bind",
    IcbNilReset = "icb_nil_reset",
    IcbPartBytes = "icb_part_bytes",
    IcbParts = "icb_parts",
    IcbPatchPair = "icb_patch_pair",
    IcbPlainAndIndexed = "icb_plain_and_indexed",
    IcbPool = "icb_pool",
    IcbRefusedTypes = "icb_refused_types",
    IcbResets = "icb_resets",
    IcbStageIn = "icb_stage_in",
    IcbTokens = "icb_tokens",
    IcbTokens128 = "icb_tokens_128",
    IcbUncheckedSlots = "icb_unchecked_slots",
    IcbVisibility = "icb_visibility",
    ImageReadsOutOfRange = "image reads out of range",
    ImageblockNeverSized = "imageblock_never_sized",
    ImageblockRefusals = "imageblock_refusals",
    ImageblockTwoSizes = "imageblock_two_sizes",
    ImportCoherence = "import_coherence",
    ImportD3d11Surface = "import_d3d11_surface",
    ImportD3d11SurfaceApart = "import_d3d11_surface_apart",
    ImportD3d11SurfaceBackToBack = "import_d3d11_surface_back_to_back",
    ImportD3d11SurfaceCommitFirst = "import_d3d11_surface_commit_first",
    ImportD3d11SurfaceDrop = "import_d3d11_surface_drop",
    ImportD3d11SurfaceFirstUse = "import_d3d11_surface_first_use",
    ImportD3d11SurfaceReadTime = "import_d3d11_surface_read_time",
    ImportD3d11SurfaceRefusals = "import_d3d11_surface_refusals",
    ImportD3d11SurfaceUsage = "import_d3d11_surface_usage",
    ImportD3d11SurfaceViews = "import_d3d11_surface_views",
    ImportDmaBuf = "import_dma_buf",
    ImportDmaBufs = "import_dma_bufs",
    ImportDmaBufsTime = "import_dma_bufs_time",
    ImportHostMemory = "import_host_memory",
    ImportHostMemoryTime = "import_host_memory_time",
    ImportManagedDrop = "import_managed_drop",
    ImportOvers = "import_overs",
    ImportOversDraw = "import_overs draw",
    ImportOversLayouts = "import_overs layouts",
    ImportSharedFile = "import_shared_file",
    ImportTexture = "import_texture",
    ImportViewDmaBufsTime = "import_view_dma_bufs_time",
    ImportedAliases = "imported aliases",
    InPlaceReads = "in_place_reads",
    InPlaceViews = "in_place_views",
    IndexBuffersKept = "index_buffers_kept",
    InternalsOffTheCaller = "internals_off_the_caller",
    InterpolationAlone = "interpolation_alone",
    InterpolationExact = "interpolation_exact",
    InterpolationExactSamples = "interpolation_exact_samples",
    KeptLibraries = "kept_libraries",
    KernelMapApart = "kernel_map_apart",
    KernelMapPastCap = "kernel_map_past_cap",
    KernelMapShared = "kernel_map_shared",
    KernelVariantLengths = "kernel_variant_lengths",
    KernelVariantRemade = "kernel_variant_remade",
    KernelVariantsHeld = "kernel_variants_held",
    KernelVariantsKept = "kernel_variants_kept",
    KernelVariantsLoop = "kernel_variants_loop",
    LargeBuffer = "large_buffer",
    LargeBufferReleased = "large_buffer_released",
    LateQuiesceDrop = "late_quiesce_drop",
    LaterCellsLines = "later_cells_lines",
    LaterCellsPoints = "later_cells_points",
    Layered = "layered",
    Layouts = "layouts",
    LineWidth = "line_width",
    LinearPitch = "linear pitch",
    LinearViewAtomics = "linear view atomics",
    LinearPlaneBeside = "linear_plane_beside",
    LinearPlaneDepth = "linear_plane_depth",
    LinearPlaneStandIns = "linear_plane_stand_ins",
    LinearPlanes = "linear_planes",
    LodClampBinds = "lod_clamp_binds",
    LodClampSamples = "lod_clamp_samples",
    LodClampVariantsFull = "lod_clamp_variants_full",
    LodClampVariantsKept = "lod_clamp_variants_kept",
    LodClampVariantsLoop = "lod_clamp_variants_loop",
    LoopFlags = "loop_flags",
    LostWritesDiscard = "lost_writes_discard",
    LostWritesEarlyTests = "lost_writes_early_tests",
    LostWritesPerSample = "lost_writes_per_sample",
    MakePartsSurface = "make_parts surface",
    MakePartsTexture = "make_parts texture",
    MakerYield = "maker_yield",
    Managed = "managed",
    ManagedAtCommit = "managed at commit",
    ManagedBacking = "managed backing",
    ManagedBuffersGone = "managed buffers gone",
    ManagedCaptureHeld = "managed capture held",
    ManagedCaptureOrder = "managed capture order",
    ManagedCopyBackPastAFailedBegin = "managed copy back past a failed begin",
    ManagedCopyInPerRange = "managed copy-in per range",
    ManagedDeclaredCommit = "managed declared commit",
    ManagedEmptyCommit = "managed empty commit",
    ManagedFillAfterASignal = "managed fill after a signal",
    ManagedFirstNamingCommit = "managed first naming commit",
    ManagedLongRange = "managed long range",
    ManagedNamedByABlitEncoder = "managed named by a blit encoder",
    ManagedNamedByARenderEncoder = "managed named by a render encoder",
    ManagedNamedByCompute = "managed named by compute",
    ManagedNamedThroughATexture = "managed named through a texture",
    ManagedNamesLookedUp = "managed names looked up",
    ManagedNarrowName = "managed narrow name",
    ManagedNeverNamed = "managed never named",
    ManagedOverADmaBuf = "managed over a dma-buf",
    ManagedOverBeforeACapture = "managed over before a capture",
    ManagedOverHeldBeforeACapture = "managed over held before a capture",
    ManagedOverPassingAGroup = "managed over passing a group",
    ManagedOverPassingOneHeldForRoom = "managed over passing one held for room",
    ManagedOverWrittenBeforeACapture = "managed over written before a capture",
    ManagedOverWrittenBehindAPassingCapture = "managed over written behind a passing capture",
    ManagedOverWrittenHeldBeforeACapture = "managed over written held before a capture",
    ManagedPlaced = "managed placed",
    ManagedQuietCommit = "managed quiet commit",
    ManagedReadAfterAWriteEncodedAfterIt = "managed read after a write encoded after it",
    ManagedReadAheadOfAWriteEncodedBeforeIt = "managed read ahead of a write encoded before it",
    ManagedReadOnAnotherQueueAfterACompletedWrite = "managed read on another queue after a completed write",
    ManagedTexture = "managed texture",
    ManagedTextureUploadHold = "managed texture upload hold",
    ManagedTextureViews = "managed texture views",
    ManagedTwoCopies = "managed two copies",
    MemoryAllocationCount = "memory_allocation_count",
    Memoryless = "memoryless",
    MemorylessBytes = "memoryless_bytes",
    MemorylessHeap = "memoryless_heap",
    MemorylessRefusals = "memoryless_refusals",
    MemorylessUses = "memoryless_uses",
    MeshCosts = "mesh_costs",
    MeshDepthRange = "mesh_depth_range",
    MeshDraw = "mesh_draw",
    MeshPieces = "mesh_pieces",
    MeshState = "mesh_state",
    MeshStateDrawn = "mesh_state_drawn",
    MinLod = "min_lod",
    Mipmaps = "mipmaps",
    MismatchedVaryings = "mismatched_varyings",
    MixedInputs = "mixed_inputs",
    ModifyOverManaged = "modify over managed",
    MultisampleBytes = "multisample_bytes",
    MultisampleBytesDepth16Part = "multisample_bytes_depth16_part",
    NarrowAttributes = "narrow_attributes",
    NarrowClamps = "narrow_clamps",
    NarrowConversions = "narrow_conversions",
    NilSlots = "nil_slots",
    NoAttachment = "no_attachment",
    OpenclBarrier = "opencl-barrier",
    OpenclDataHalf3 = "opencl-data-half3",
    OpenclDataMad = "opencl-data-mad",
    OpenclDataNarrow = "opencl-data-narrow",
    OpenclDataNativePowr = "opencl-data-native-powr",
    OpenclDataVload3 = "opencl-data-vload3",
    OpenclDataVstoreHalf = "opencl-data-vstore-half",
    OpenclDataVstoreHalfNan = "opencl-data-vstore-half-nan",
    OpenclMode = "opencl-mode",
    OpenclModeConversions = "opencl-mode-conversions",
    OpenclModeItems = "opencl-mode-items",
    OpenclShapesAtomics = "opencl-shapes-atomics",
    OpenclShapesSampler = "opencl-shapes-sampler",
    OpenclShapesWrite = "opencl-shapes-write",
    OpenclSwizzlesQuery = "opencl-swizzles-query",
    OpenclSwizzlesRead = "opencl-swizzles-read",
    OpenclSwizzlesWrite = "opencl-swizzles-write",
    OpenclLines = "opencl_lines",
    OpenclLocalLsum = "opencl_local lsum",
    OpenclLocalLsum256 = "opencl_local lsum 256",
    OpenclLocalTiledMatmul = "opencl_local tiled_matmul",
    OpenclLocalTiledMatmulBoth = "opencl_local tiled_matmul both",
    OpenclLocalTiledMatmulGlobal = "opencl_local tiled_matmul global",
    OpenclModeBarrierOfFlags1OrdersThreadgroupDataAcrossWaves = "opencl_mode_barrier_of_flags_1_orders_threadgroup_data_across_waves",
    OpenclModeBarrierOfFlags2OrdersDeviceDataAcrossWaves = "opencl_mode_barrier_of_flags_2_orders_device_data_across_waves",
    OpenclModeBarrierOfFlags3OrdersDeviceDataAcrossWaves = "opencl_mode_barrier_of_flags_3_orders_device_data_across_waves",
    OpenclModeBarrierOfFlags3OrdersThreadgroupDataAcrossWaves = "opencl_mode_barrier_of_flags_3_orders_threadgroup_data_across_waves",
    OpenclModeThreeOperandBarrierOfFlags1OrdersThreadgroupDataAcrossWaves = "opencl_mode_three_operand_barrier_of_flags_1_orders_threadgroup_data_across_waves",
    OpenclModeThreeOperandBarrierOfFlags2OrdersDeviceDataAcrossWaves = "opencl_mode_three_operand_barrier_of_flags_2_orders_device_data_across_waves",
    OpenclModeThreeOperandBarrierOfFlags3OrdersDeviceDataAcrossWaves = "opencl_mode_three_operand_barrier_of_flags_3_orders_device_data_across_waves",
    OpenclModeThreeOperandBarrierOfFlags3OrdersThreadgroupDataAcrossWaves = "opencl_mode_three_operand_barrier_of_flags_3_orders_threadgroup_data_across_waves",
    OpenglModeDepth = "opengl_mode_depth",
    OpenglModeVoid = "opengl_mode_void",
    OpenglModeVoidRefused = "opengl_mode_void_refused",
    Over = "over",
    OverAliases = "over aliases",
    OverCauses = "over causes",
    OverCopyLayouts = "over copy layouts",
    OverDeclared = "over declared",
    OverManaged = "over managed",
    OverReach = "over reach",
    OverReached = "over reached",
    OverRead = "over read",
    OverShared = "over shared",
    OverStored = "over stored",
    OverUntouched = "over untouched",
    OverKeptInstructions = "over_kept_instructions",
    OverReads = "over_reads",
    OverWrittenInstructions = "over_written_instructions",
    OwnCommandBuffers = "own command buffers",
    OwnImageMoves = "own image moves",
    OwnThreadWaits = "own_thread_waits",
    PassReachClear = "pass_reach_clear",
    PassReachDraw = "pass_reach_draw",
    PassReachScissor = "pass_reach_scissor",
    PixelInterlock = "pixel_interlock",
    PlacedOff16 = "placed_off_16",
    PlaneHandleGather = "plane handle gather",
    PlaneCensus = "plane_census",
    PointSizeNote = "point_size_note",
    PoolReach = "pool_reach",
    Present = "present",
    PresentHeadless = "present_headless",
    PresentOutOfMemory = "present_out_of_memory",
    PresentRefusals = "present_refusals",
    PresentTwo = "present_two",
    PrivateOvers = "private overs",
    PrivateOversSharedRules = "private overs, shared rules",
    PrivateArena = "private_arena",
    PrivateArenaOrder = "private_arena_order",
    PrivateArenaRace = "private_arena_race",
    PrivateSampleMask = "private_sample_mask",
    PrivateSinks = "private_sinks",
    PrivateSinksNan = "private_sinks nan",
    PushWindow = "push_window",
    PushWindow128 = "push_window_128",
    PushWindow128Rebound = "push_window_128_rebound",
    PushWindowRebound = "push_window_rebound",
    QuadControl = "quad_control",
    QuadMasksAndScans = "quad_masks_and_scans",
    QuadShuffles = "quad_shuffles",
    QuadSumAfterAReturn = "quad_sum_after_a_return",
    QuadTargetCut = "quad_target_cut",
    QuadVotes = "quad_votes",
    QueryOnlyTextures = "query_only_textures",
    Raster = "raster",
    RawFillMode2 = "raw fill mode 2",
    ReadWriteBeyond = "read_write_beyond",
    ReadWriteTier = "read_write_tier",
    ReadbackUnwrittenPair = "readback_unwritten_pair",
    RealSizeAttachmentLoops = "real_size_attachment_loops",
    RealSizeBlockRenders = "real_size_block_renders",
    RealSizeD3d11 = "real_size_d3d11",
    RealSizeFloatPicture = "real_size_float_picture",
    RealSizeIconFrames = "real_size_icon_frames",
    RealSizeIconOvers = "real_size_icon_overs",
    RealSizeLayers = "real_size_layers",
    RealSizePictureOvers = "real_size_picture_overs",
    RealSizePlanes = "real_size_planes",
    RealSizeScreens = "real_size_screens",
    RealSizeTwoTargetLoops = "real_size_two_target_loops",
    RecordersBurst = "recorders_burst",
    RefusedComputeNames = "refused compute names",
    ReleaseAfterLoss = "release_after_loss",
    ReleaseBehindOtherWork = "release_behind_other_work",
    RenderAnsweredEarly = "render_answered_early",
    RenderPassObjects = "render_pass_objects",
    RenderPassRefusals = "render_pass_refusals",
    RenderPasses = "render_passes",
    RenderPastCap = "render_past_cap",
    RenderPostProcess = "render_post_process",
    RenderRefused = "render_refused",
    RenderSampleId = "render_sample_id",
    RenderShared = "render_shared",
    ReportedLossAsGiven = "reported_loss_as_given",
    ResolveColor = "resolve_color",
    ResolveDepth = "resolve_depth",
    ResolveOver = "resolve_over",
    ResolvePlane = "resolve_plane",
    ResolveUsage = "resolve_usage",
    ResolveUsageWalk = "resolve_usage_walk",
    ResolveWalks = "resolve_walks",
    ResolveWritten = "resolve_written",
    RestoreBatch = "restore_batch",
    RestoreBatchShared = "restore_batch_shared",
    RestoreWaits = "restore_waits",
    RestoreWaitsShared = "restore_waits_shared",
    RingAhead = "ring_ahead",
    RingAskInAnswer = "ring_ask_in_answer",
    RingIdleFree = "ring_idle_free",
    RingOffTheLock = "ring_off_the_lock",
    RingSteady = "ring_steady",
    SampleInterpolation = "sample_interpolation",
    SamplePositions = "sample_positions",
    SamplePositionsAtSample = "sample_positions_at_sample",
    SamplePositionsRefused = "sample_positions_refused",
    SamplingAnyUsageAtAnyIndex = "sampling_any_usage_at_any_index",
    SamplingConstexprIndexPlacedLast = "sampling_constexpr_index_placed_last",
    SamplingConstexprRefused = "sampling_constexpr_refused",
    SamplingEqualSamplerHeld = "sampling_equal_sampler_held",
    SamplingIndexPlacedLast = "sampling_index_placed_last",
    SamplingReleasedIndexNext = "sampling_released_index_next",
    SamplingRuntimeAndConstexpr = "sampling_runtime_and_constexpr",
    SamplingSharedHeap = "sampling_shared_heap",
    SamplingThroughViews = "sampling_through_views",
    ScheduledQuiesce = "scheduled_quiesce",
    ScheduledRefusals = "scheduled_refusals",
    SecondQuiesce = "second_quiesce",
    SeededBeforeTheBody = "seeded_before_the_body",
    SetPools = "set_pools",
    SetPoolsLoop = "set_pools_loop",
    SetPoolsThreads = "set_pools_threads",
    SharedOverPassingAGroup = "shared over passing a group",
    SignedZeros = "signed_zeros",
    SlotUsage = "slot_usage",
    SmallLevels = "small_levels",
    Spill = "spill",
    Square = "square",
    SRGBDrawVariants = "sRGB draw variants",
    SRGBDraws = "sRGB draws",
    SRGBTwins = "sRGB twins",
    SRGBUnormViews = "sRGB unorm views",
    SRGBVariants = "sRGB variants",
    StallReadings = "stall_readings",
    StampsAcrossQueues = "stamps_across_queues",
    StartAfterTheOneBefore = "start after the one before",
    StateAnswers = "state_answers",
    StencilExport = "stencil_export",
    StencilOverlap = "stencil_overlap",
    StencilRefusals = "stencil_refusals",
    StencilRoute = "stencil_route",
    StorageCubes = "storage cubes",
    StorageElements = "storage elements",
    StorageLevels = "storage_levels",
    StorageLevelsCounted = "storage_levels_counted",
    StorageLevelsDraw = "storage_levels_draw",
    StorageLevelsDropped = "storage_levels_dropped",
    StorageLevelsFull = "storage_levels_full",
    StorageLevelsRebind = "storage_levels_rebind",
    StoredSlotPointers = "stored_slot_pointers",
    Surface = "surface",
    SurfaceChroma = "surface chroma",
    SurfaceApart = "surface_apart",
    SurfaceBusy = "surface_busy",
    SurfaceDrop = "surface_drop",
    SurfaceGeneral = "surface_general",
    SurfaceLayouts = "surface_layouts",
    SurfaceLoop = "surface_loop",
    SurfaceNextPicture = "surface_next_picture",
    SurfaceReadyOrder = "surface_ready_order",
    SurfaceStorage = "surface_storage",
    SurfaceTogether = "surface_together",
    SurfaceViews = "surface_views",
    SwizzledKernels = "swizzled kernels",
    SynchronizeOverManaged = "synchronize over managed",
    TakeSplit = "take_split",
    TextureAtomics = "texture atomics",
    TextureBufferAtomics = "texture buffer atomics",
    TextureBufferBlits = "texture buffer blits",
    TextureBufferCopies = "texture buffer copies",
    TextureBufferReadThroughASampler = "texture buffer read through a sampler",
    TextureBufferRefusals = "texture buffer refusals",
    TextureBufferViews = "texture buffer views",
    TextureBufferViewsAsWords = "texture buffer views as words",
    TextureBufferWords = "texture buffer words",
    TextureBufferWordsDraw = "texture buffer words draw",
    TextureBufferWordsShapes = "texture buffer words shapes",
    TextureBufferWordsNoTwin = "texture buffer words, no twin",
    TextureBuffers = "texture buffers",
    TextureBuffersReadAndWritten = "texture buffers read and written",
    TextureAccesses = "texture_accesses",
    TextureViews = "texture_views",
    TextureViewsOfCubes = "texture_views_of_cubes",
    TwoPlaneHandleEdge = "two-plane handle edge",
    TwoPlaneHeapTarget = "two-plane heap target",
    TwoPlaneKernels = "two-plane kernels",
    TwoPlaneOddTarget = "two-plane odd target",
    TwoPlaneRefusals = "two-plane refusals",
    TwoPlaneSurface = "two-plane surface",
    TwoPlaneTargets = "two-plane targets",
    TwoPlaneTexelPitch = "two-plane texel pitch",
    UnaliasedOvers = "unaliased overs",
    UnattachedColors = "unattached_colors",
    UnknownUsageViews = "unknown_usage_views",
    UploadCopyAfterCopy = "upload copy after copy",
    UploadCut = "upload cut",
    UploadHeldImage = "upload held image",
    UseHeap = "use_heap",
    VariantMakes = "variant_makes",
    VertexLoopFlags = "vertex_loop_flags",
    VertexStrides = "vertex_strides",
    ViewStorage = "view storage",
    ViewStorageInPlace = "view storage in place",
    ViewStorageKept = "view storage kept",
    ViewLoopReads = "view_loop_reads",
    ViewRetention = "view_retention",
    ViewportDepths = "viewport_depths",
    ViewportPastBounds = "viewport_past_bounds",
    Viewports = "viewports",
    VisibilityAccumulate = "visibility_accumulate",
    VisibilityAttachmentRead = "visibility_attachment_read",
    VisibilityBarrier = "visibility_barrier",
    VisibilityBuffer = "visibility_buffer",
    VisibilityCounts = "visibility_counts",
    VisibilityPools = "visibility_pools",
    VisibilityPoolsFlat = "visibility_pools_flat",
    VisibilityRefusals = "visibility_refusals",
    WgLattice = "wg_lattice",
    WholeCopyInLayouts = "whole copy in layouts",
    WholeCopyInMoves = "whole_copy_in_moves",
    WholeCopyInRefills = "whole_copy_in_refills",
    WordHeapTargets = "word heap targets",
    WordTargetReads = "word target reads",
    WordTargetRefusals = "word target refusals",
    WordTargets = "word targets",
    WordTargetsOverABuffer = "word targets over a buffer",
    WordTargetsWithoutTheExtendedImage = "word targets without the extended image",
    WordBoundVariants = "word-bound variants",
    YcbcrPlanesMake = "ycbcr planes make",
    YcbcrPlanesProbe = "ycbcr planes probe",
    ZeroTimeoutWait = "zero_timeout_wait",
}

/// This file, which names every row in the table and so is not read for the rows' uses.
const TABLE: &str = "labels.rs";

/// Whether `name` is a key's first part that `scripts/matrix/results.py` reads whole and that
/// keeps apart from the other suites' keys (`harness-`, `replay-`): lower-case ASCII letters,
/// digits and `_`, at least one.
fn is_key_part(name: &str) -> bool {
    !name.is_empty()
        && (name.bytes()).all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Each name is a key part ([`is_key_part`]), no name ends in [`TWO_COPIES`], and the names and
/// the second runs' labels ([`Label::two_copies`]) are all different: no two runs of a leg print
/// under one label, whichever tests the leg runs.
#[test]
fn every_label_is_a_key_part_of_its_own() {
    let mut problems = Vec::new();
    let mut seen = std::collections::BTreeMap::new();
    for &label in Label::ALL {
        let name = label.name();
        if !is_key_part(name) {
            problems.push(format!(
                "{label:?}: {name:?} is not a key part results.py reads (lower-case letters, \
                 digits and _)"
            ));
        }
        if name.ends_with(TWO_COPIES) {
            problems.push(format!(
                "{label:?}: {name:?} ends in {TWO_COPIES}, a second run's label"
            ));
        }
        for printed in [name.to_owned(), label.two_copies()] {
            if let Some(other) = seen.insert(printed.clone(), label) {
                problems.push(format!(
                    "{label:?} and {other:?} both print under {printed:?}"
                ));
            }
        }
    }
    assert!(
        problems.is_empty(),
        "{} problems: {problems:#?}",
        problems.len()
    );
}

/// The lines of `text` that name a row as `Label::<variant>`, as (variant, line number, enclosing
/// function and whether it is a test), line comments removed. The enclosing function is the
/// nearest `fn` line above the use, indented less than it, whose closing `}` at its own indent
/// (rustfmt's layout) is not above the use; a use at a module's level, as a test-making macro's
/// rows, has none.
fn uses(text: &str) -> Vec<(String, usize, Option<(String, bool)>)> {
    let lines: Vec<&str> = text.lines().collect();
    let indent = |line: &str| line.len() - line.trim_start().len();
    let function = |at: usize| {
        let inner = indent(lines[at]);
        (0..at).rev().find_map(|above| {
            let line = lines[above];
            let mut code = line.trim_start();
            for prefix in ["pub(crate) ", "pub ", "const ", "unsafe "] {
                code = code.strip_prefix(prefix).unwrap_or(code);
            }
            let name = code.strip_prefix("fn ")?;
            let own = indent(line);
            let closed =
                (lines[above + 1..at].iter()).any(|line| indent(line) == own && line.trim() == "}");
            if own >= inner || closed {
                return None;
            }
            let name: String = (name.chars())
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let test = (lines[..above].iter().rev())
                .map(|line| line.trim())
                .take_while(|line| line.starts_with("#[") || line.starts_with("//"))
                .any(|line| line == "#[test]");
            Some((name, test))
        })
    };
    let mut out = Vec::new();
    for (at, line) in lines.iter().enumerate() {
        let code = line.split("//").next().unwrap_or("");
        for (start, _) in code.match_indices("Label::") {
            let variant: String = (code[start + "Label::".len()..].chars())
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if variant.starts_with(|c: char| c.is_ascii_uppercase())
                && !code[..start].ends_with(|c: char| c.is_alphanumeric() || c == '_')
            {
                out.push((variant, at + 1, function(at)));
            }
        }
    }
    out
}

/// The tests' sources name each row of the table exactly once, in a test function or at a
/// module's level (a test-making macro's rows), never in a helper two tests could call: no two
/// tests print under one label.
#[test]
fn every_label_is_named_by_one_test() {
    let dir = crate::tests::crate_dir().join("src").join("tests");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|error| panic!("reading {}: {error}", dir.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
        .collect();
    paths.sort();
    let mut named: std::collections::BTreeMap<String, Vec<String>> = Label::ALL
        .iter()
        .map(|label| (format!("{label:?}"), Vec::new()))
        .collect();
    let mut problems = Vec::new();
    for path in &paths {
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        if file == TABLE {
            continue;
        }
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
        for (variant, line, function) in uses(&text) {
            let Some(places) = named.get_mut(&variant) else {
                continue;
            };
            places.push(format!("{file}:{line}"));
            if let Some((function, false)) = function {
                problems.push(format!(
                    "{file}:{line}: Label::{variant} named in {function}, which is not a test: \
                     name it in the test and pass it in"
                ));
            }
        }
    }
    for (variant, places) in &named {
        if places.len() != 1 {
            problems.push(format!(
                "Label::{variant} named {} times, at {places:?}: each label is one test's",
                places.len()
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "{} problems: {problems:#?}",
        problems.len()
    );
}

/// Every matrix record a test source prints takes its key's first part from a label (`{`), but
/// the lock budget's (`lock_budget/`, a key `scripts/matrix/results.py` names): no record's key
/// starts outside the table.
#[test]
fn every_matrix_record_is_printed_under_a_label() {
    const RECORD: &str = "M2V-MATRIX ";
    let dir = crate::tests::crate_dir().join("src").join("tests");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|error| panic!("reading {}: {error}", dir.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
        .collect();
    paths.sort();
    let mut problems = Vec::new();
    for path in &paths {
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        if file == TABLE {
            continue;
        }
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
        for (at, line) in text.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            for (start, _) in code.match_indices(RECORD) {
                let rest = &code[start + RECORD.len()..];
                let key = rest.split_once(' ').map_or("", |(_, key)| key);
                if !key.starts_with('{') && !key.starts_with("lock_budget/") {
                    problems.push(format!("{file}:{}: {}", at + 1, line.trim()));
                }
            }
        }
    }
    assert!(
        problems.is_empty(),
        "records whose key does not start with a label: {problems:#?}"
    );
}

/// The scan of [`uses`] finds a row named in a test, in a helper and at a module's level, and
/// passes a comment and a longer identifier.
#[test]
fn the_scan_finds_each_use_and_its_function() {
    let text = "#[test]\n\
                fn every_device_draws() {\n\
                \x20   each_device(Label::Draws, |_, _, _| {});\n\
                }\n\
                fn helper() {\n\
                \x20   // Label::Commented\n\
                \x20   each_device(Label::Helped, body); // Label::Trailing\n\
                \x20   let x = MyLabel::Other;\n\
                }\n\
                rows! {\n\
                \x20   a_test: Label::Row, 1;\n\
                }\n";
    let found = uses(text);
    assert_eq!(
        found,
        [
            (
                "Draws".to_owned(),
                3,
                Some(("every_device_draws".to_owned(), true))
            ),
            ("Helped".to_owned(), 7, Some(("helper".to_owned(), false))),
            ("Row".to_owned(), 11, None),
        ]
    );
}
