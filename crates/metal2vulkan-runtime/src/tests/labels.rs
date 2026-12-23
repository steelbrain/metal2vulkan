//! The labels the device tests print their matrix records under (docs/VALIDATION.md, "The
//! matrix"): a record is `M2V-MATRIX <kind> <label>/<name> <value>`, and a key appears once per
//! leg, so no two runs of one leg print under one label.
//!
//! Every label is a row of [`Label`]'s table, and the device helpers
//! (`command::on_device::each_device` and the rest) take one. The table's tests hold the rest:
//! each name is a key's first part that `scripts/matrix/results.py` reads (lower-case letters,
//! digits and `_`) and is no other row's; a both-forms test's second run, on a device that keeps
//! one copy of a Managed buffer, prints under its label with [`TWO_COPIES`] after it, a
//! both-time-forms test's second run, on a device with clock calibration, with [`UNCALIBRATED`]
//! after it, and a stencil export test's second run, on a device that lists
//! `VK_EXT_shader_stencil_export`, with [`WITHOUT_STENCIL_EXPORT`] after it, and an attachment read
//! test's second run, on a device with the attachment feedback loop, with [`WITHOUT_FEEDBACK_LOOP`]
//! after it, and an indirect command buffer test's second run, on a device with
//! `VK_EXT_device_generated_commands`, with [`WITHOUT_GENERATED_COMMANDS`] after it, each of which ends no row's name; and the tests' sources name each row once, in one
//! test. Within a test, a label runs once on each device (`command::on_device::first_run`), so a
//! loop or a second helper call under one label fails there.

/// What a both-forms test's second run, through the two-copy view, appends to its label
/// ([`Label::two_copies`]).
pub(crate) const TWO_COPIES: &str = "_two_copies";

/// What a both-time-forms test's second run, through the view without clock calibration, appends
/// to its label ([`Label::uncalibrated`]).
pub(crate) const UNCALIBRATED: &str = "_uncalibrated";

/// What a stencil export test's second run, through the view without
/// `VK_EXT_shader_stencil_export`, appends to its label ([`Label::without_stencil_export`]).
pub(crate) const WITHOUT_STENCIL_EXPORT: &str = "_without_stencil_export";

/// What an attachment read test's second run, through the view without the attachment feedback
/// loop, appends to its label ([`Label::without_feedback_loop`]).
pub(crate) const WITHOUT_FEEDBACK_LOOP: &str = "_without_feedback_loop";

/// What an indirect command buffer test's second run, through the view without
/// `VK_EXT_device_generated_commands`, appends to its label
/// ([`Label::without_generated_commands`]).
pub(crate) const WITHOUT_GENERATED_COMMANDS: &str = "_without_generated_commands";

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
        format!("{}{TWO_COPIES}", self.name())
    }

    /// The label of a both-time-forms test's second run, through the view without clock
    /// calibration: its name with [`UNCALIBRATED`] after it.
    pub(crate) fn uncalibrated(self) -> String {
        format!("{}{UNCALIBRATED}", self.name())
    }

    /// The label of a stencil export test's second run, through the view without
    /// `VK_EXT_shader_stencil_export`: its name with [`WITHOUT_STENCIL_EXPORT`] after it.
    pub(crate) fn without_stencil_export(self) -> String {
        format!("{}{WITHOUT_STENCIL_EXPORT}", self.name())
    }

    /// The label of an attachment read test's second run, through the view without the attachment
    /// feedback loop: its name with [`WITHOUT_FEEDBACK_LOOP`] after it.
    pub(crate) fn without_feedback_loop(self) -> String {
        format!("{}{WITHOUT_FEEDBACK_LOOP}", self.name())
    }

    /// The label of an indirect command buffer test's second run, through the view without
    /// `VK_EXT_device_generated_commands`: its name with [`WITHOUT_GENERATED_COMMANDS`] after it.
    pub(crate) fn without_generated_commands(self) -> String {
        format!("{}{WITHOUT_GENERATED_COMMANDS}", self.name())
    }
}

impl std::fmt::Display for Label {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

labels! {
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
    AliasBufferAgain = "alias_buffer_again",
    AliasBuffers = "alias_buffers",
    AliasDraw = "alias_draw",
    AliasDrawReads = "alias_draw_reads",
    AliasExamined = "alias_examined",
    AliasFirstUse = "alias_first_use",
    AliasHeapOver = "alias_heap_over",
    AliasHostWrite = "alias_host_write",
    AliasInPlace = "alias_in_place",
    AliasIndirect = "alias_indirect",
    AliasOrder = "alias_order",
    AliasPlacedLater = "alias_placed_later",
    AliasReleased = "alias_released",
    AliasSplit = "alias_split",
    AliasTakeover = "alias_takeover",
    AliasTakeoverDraws = "alias_takeover_draws",
    AliasTexels = "alias_texels",
    AliasVisibility = "alias_visibility",
    AliasedEncoders = "aliased_encoders",
    AllocatedSize = "allocated_size",
    AllocationMissLong = "allocation_miss_long",
    AllocationMissShared = "allocation_miss_shared",
    AllocationMissStop = "allocation_miss_stop",
    AllocationMissUnit = "allocation_miss_unit",
    AllocationRetryAskInWindow = "allocation_retry_ask_in_window",
    AllocationRetryCount = "allocation_retry_count",
    AllocationRetryFill = "allocation_retry_fill",
    AllocationRetryFreeBeforePass = "allocation_retry_free_before_pass",
    AllocationRetryFreeInFlight = "allocation_retry_free_in_flight",
    AllocationRetryGivenBackInFlight = "allocation_retry_given_back_in_flight",
    AllocationRetryLateMaker = "allocation_retry_late_maker",
    AllocationRetryMaker = "allocation_retry_maker",
    AllocationRetryNoneIdle = "allocation_retry_none_idle",
    AllocationRetryPrivate = "allocation_retry_private",
    AllocationRetryRegion = "allocation_retry_region",
    AllocationRetryShared = "allocation_retry_shared",
    AllocationSites = "allocation_sites",
    AlphaTest = "alpha_test",
    ArgumentSampling = "argument_sampling",
    ArgumentSamplingAlike = "argument_sampling_alike",
    ArgumentSamplingConstexprTable = "argument_sampling_constexpr_table",
    ArgumentSamplingOwnSampler = "argument_sampling_own_sampler",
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
    ArgumentTierUnsubmitted = "argument_tier_unsubmitted",
    ArgumentTierWritable = "argument_tier_writable",
    AttachedDepthReads = "attached_depth_reads",
    AttachmentClear = "attachment_clear",
    AttachmentHeapPyramid = "attachment_heap_pyramid",
    AttachmentLevels = "attachment_levels",
    AttachmentPyramid = "attachment_pyramid",
    AttachmentReads = "attachment_reads",
    AttachmentViewsArray = "attachment_views_array",
    AttachmentViewsCube = "attachment_views_cube",
    BarrierCount = "barrier_count",
    Barycentrics = "barycentrics",
    BicubicDraw = "bicubic_draw",
    BicubicLine = "bicubic_line",
    BicubicTexels = "bicubic_texels",
    BindLocks = "bind_locks",
    BindOrder = "bind_order",
    BindOrderUniform = "bind_order_uniform",
    BindWithoutIndex = "bind_without_index",
    BlitBufferAliases = "blit_buffer_aliases",
    BlitBufferAnyOffset = "blit_buffer_any_offset",
    BlitBufferToBuffer = "blit_buffer_to_buffer",
    BlitBufferUnderTexture = "blit_buffer_under_texture",
    BlitBuffers = "blit_buffers",
    BlitFill = "blit_fill",
    BlitFillBoundary = "blit_fill_boundary",
    BlitFillRun = "blit_fill_run",
    BlitHeapAliases = "blit_heap_aliases",
    BlitHostReach = "blit_host_reach",
    BlitOptions = "blit_options",
    BlitOverOneBuffer = "blit_over_one_buffer",
    BlitOverlapping = "blit_overlapping",
    BlitPlanesUnrendered = "blit_planes_unrendered",
    BlitSurfaceBuffer = "blit_surface_buffer",
    BlitSynchronize = "blit_synchronize",
    BlitTextures = "blit_textures",
    BlitWithin = "blit_within",
    BlockClones = "block_clones",
    BlockDrop = "block_drop",
    BlockHeldByEncoding = "block_held_by_encoding",
    BlockRetention = "block_retention",
    BlocksTeardown = "blocks_teardown",
    Border10Bit = "border_10_bit",
    BorderSwizzle = "border_swizzle",
    Buffer2Gib = "buffer_2_gib",
    BufferAccesses = "buffer_accesses",
    BytePlanes = "byte_planes",
    Chroma422ContentMakeTime = "chroma_422_content_make_time",
    Chroma422LinearSampleTime = "chroma_422_linear_sample_time",
    Chroma422Refusals = "chroma_422_refusals",
    Chroma422TexturesOverASurfaceBuffer = "chroma_422_textures_over_a_surface_buffer",
    ClearNotes = "clear_notes",
    Coherence = "coherence",
    CoherenceBlitSource = "coherence_blit_source",
    CoherenceEvent = "coherence_event",
    CoherenceFunctionTable = "coherence_function_table",
    CoherenceHeapTarget = "coherence_heap_target",
    CoherenceKernelOver = "coherence_kernel_over",
    CoherenceOver = "coherence_over",
    CoherencePoints = "coherence_points",
    CoherenceReadBlock = "coherence_read_block",
    CoherenceRenderOver = "coherence_render_over",
    CoherenceUnbound = "coherence_unbound",
    CoherenceUnderTheView = "coherence_under_the_view",
    CoherenceUpload = "coherence_upload",
    CoherenceUseHeap = "coherence_use_heap",
    CoherenceUseResource = "coherence_use_resource",
    CoherenceWritten = "coherence_written",
    CoherenceWroteBlock = "coherence_wrote_block",
    CoherentTexels = "coherent_texels",
    CoherentTexelsBetweenThreadgroups = "coherent_texels_between_threadgroups",
    CommandAbandon = "command_abandon",
    CommandBurst = "command_burst",
    CommandCalibration = "command_calibration",
    CommandChain = "command_chain",
    CommandContract = "command_contract",
    CommandCrossQueueOrder = "command_cross_queue_order",
    CommandEmpty = "command_empty",
    CommandEmptyStream = "command_empty_stream",
    CommandEndsBeforeLock = "command_ends_before_lock",
    CommandEnqueueThreads = "command_enqueue_threads",
    CommandFirstPairing = "command_first_pairing",
    CommandFloor = "command_floor",
    CommandGroupApart = "command_group_apart",
    CommandGroupApartFeedsLate = "command_group_apart_feeds_late",
    CommandGroupApartPokes = "command_group_apart_pokes",
    CommandGroupApartSettles = "command_group_apart_settles",
    CommandGroupApartSettlesUnderTheView = "command_group_apart_settles_under_the_view",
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
    CommandPairingPeriod = "command_pairing_period",
    CommandPlaces = "command_places",
    CommandPools = "command_pools",
    CommandQueueLockWait = "command_queue_lock_wait",
    CommandQueues300 = "command_queues_300",
    CommandRelease = "command_release",
    CommandRoomInARound = "command_room_in_a_round",
    CommandReadyJoin = "command_ready_join",
    CommandReadyJoinBarriers = "command_ready_join_barriers",
    CommandSendNow = "command_send_now",
    CommandSignalParts = "command_signal_parts",
    CommandStageHistograms = "command_stage_histograms",
    CommandStates = "command_states",
    CommandSubmittedHandler = "command_submitted_handler",
    CommandTimes = "command_times",
    CommandTimesEarly = "command_times_early",
    CommandTimesLate = "command_times_late",
    CommandTimesRound = "command_times_round",
    CommandTwoQueues = "command_two_queues",
    CommandTwoQueuesEvent = "command_two_queues_event",
    CommandTwoQueuesOnePass = "command_two_queues_one_pass",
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
    CompletionRecycle = "completion_recycle",
    CompletionWaitFirst = "completion_wait_first",
    CompletionWaitLoop = "completion_wait_loop",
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
    ComputeBytesTail = "compute_bytes_tail",
    ComputeBytesTailAddresses = "compute_bytes_tail_addresses",
    ComputeBytesTailUniform = "compute_bytes_tail_uniform",
    ComputeCounts = "compute_counts",
    ComputeDeclaredBound = "compute_declared_bound",
    ComputeDispatchVariant = "compute_dispatch_variant",
    ComputeFenceLast = "compute_fence_last",
    ComputeFinishAndPrepare = "compute_finish_and_prepare",
    ComputeFirstDispatchInstructions = "compute_first_dispatch_instructions",
    ComputeFloatArenaAtTheLimit = "compute_float_arena_at_the_limit",
    ComputeFloatArenaReader = "compute_float_arena_reader",
    ComputeHeapIds = "compute_heap_ids",
    ComputeHostReach = "compute_host_reach",
    ComputeIndirect = "compute_indirect",
    ComputeIndirectAfterWrite = "compute_indirect_after_write",
    ComputeIndirectOffset = "compute_indirect_offset",
    ComputeIndirectPlace = "compute_indirect_place",
    ComputeLayerInstructions = "compute_layer_instructions",
    ComputeLengthPastTheAnswer = "compute_length_past_the_answer",
    ComputeLocks = "compute_locks",
    ComputeLongBytes = "compute_long_bytes",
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
    ComputeRepeats = "compute_repeats",
    ComputeRing = "compute_ring",
    ComputeRowBarrier = "compute_row_barrier",
    ComputeRowBarrierAcrossWaves = "compute_row_barrier_across_waves",
    ComputeRowCells = "compute_row_cells",
    ComputeRowTailExchange = "compute_row_tail_exchange",
    ComputeScanAtTheToldLimit = "compute_scan_at_the_told_limit",
    ComputeSetBytesInstructions = "compute_set_bytes_instructions",
    ComputeSimd = "compute_simd",
    ComputeSimdShape = "compute_simd_shape",
    ComputeStageInDynamicStride = "compute_stage_in_dynamic_stride",
    ComputeStageInInstructions = "compute_stage_in_instructions",
    ComputeStageInPartialThreadgroup = "compute_stage_in_partial_threadgroup",
    ComputeStageInRegion = "compute_stage_in_region",
    ComputeStageInSteps = "compute_stage_in_steps",
    ComputeStageInTenBitCodes = "compute_stage_in_ten_bit_codes",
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
    ComputeWpsPartialSimdgroupsFreed = "compute_wps_partial_simdgroups_freed",
    ComputeWpsPartialSimdgroupsK24S32 = "compute_wps_partial_simdgroups_k24_s32",
    ComputeWpsPartialSimdgroupsK8S48 = "compute_wps_partial_simdgroups_k8_s48",
    ComputeWpsPartialSimdgroupsRacing = "compute_wps_partial_simdgroups_racing",
    ComputeWpsRagged = "compute_wps_ragged",
    ConstantViews = "constant_views",
    ConstantViewsManagedChunk = "constant_views_managed_chunk",
    ConstantViewsManagedChunkUniform = "constant_views_managed_chunk_uniform",
    ConstantViewsMoved = "constant_views_moved",
    ConstantViewsOffAlignment = "constant_views_off_alignment",
    ConstantViewsRefused = "constant_views_refused",
    ConstantViewsUnpadded = "constant_views_unpadded",
    ConstantViewsWordBound = "constant_views_word_bound",
    ConstantViewsWritten = "constant_views_written",
    ContentDigest = "content_digest",
    ContentMemoBound = "content_memo_bound",
    ContentMemoLookups = "content_memo_lookups",
    CopyCause = "copy_cause",
    CopyInOutsideTheSpan = "copy_in_outside_the_span",
    CopyOutRows = "copy_out_rows",
    CubeArray = "cube_array",
    CubeCompatibleMemory = "cube_compatible_memory",
    CubeReads = "cube_reads",
    CubeViewOfA2dArray = "cube_view_of_a_2d_array",
    D3d11CopySplit = "d3d11_copy_split",
    D3d11PartialReads = "d3d11_partial_reads",
    D3d11Reads = "d3d11_reads",
    D3d11RenderedSince = "d3d11_rendered_since",
    D3d11TailOwnPixel = "d3d11_tail_own_pixel",
    DeclaredStorageAliases = "declared_storage_aliases",
    DeclaredStorageAliasesUnextended = "declared_storage_aliases_unextended",
    DeclaredStorageElements = "declared_storage_elements",
    DeclaredStorageElementsInDraws = "declared_storage_elements_in_draws",
    DeepThreadgroups = "deep_threadgroups",
    DeepThreadgroupsGridWords = "deep_threadgroups_grid_words",
    DeepThreadgroupsLiteralSizes = "deep_threadgroups_literal_sizes",
    DefaultSamplePositions = "default_sample_positions",
    DepthPlanes = "depth_planes",
    DepthStencilCopy = "depth_stencil_copy",
    DepthStencilRoute = "depth_stencil_route",
    DeviceLoss = "device_loss",
    DeviceTeardown = "device_teardown",
    DeviceThreads = "device_threads",
    DispatchTiles = "dispatch_tiles",
    DispatchTilesRequired = "dispatch_tiles_required",
    DispatchTilesVariant = "dispatch_tiles_variant",
    DivergentInterpolation = "divergent_interpolation",
    DmaBufModifierAllocations = "dma_buf_modifier_allocations",
    DmaBufModifierFds = "dma_buf_modifier_fds",
    DmaBufModifierForms = "dma_buf_modifier_forms",
    DmaBufModifierImportFailure = "dma_buf_modifier_import_failure",
    DmaBufModifierMisread = "dma_buf_modifier_misread",
    DmaBufModifierNoSpareFd = "dma_buf_modifier_no_spare_fd",
    DmaBufModifierPitches = "dma_buf_modifier_pitches",
    DmaBufModifierPlaneLayout = "dma_buf_modifier_plane_layout",
    DmaBufRule = "dma_buf_rule",
    DmaBufsSubmitCost = "dma_bufs_submit_cost",
    DrawAbsentRead = "draw_absent_read",
    DrawAfterSampleCopy = "draw_after_sample_copy",
    DynamicStates = "dynamic_states",
    DynamicStatesSecondary = "dynamic_states_secondary",
    DrawAmplificationCount = "draw_amplification_count",
    DrawBaseInstance = "draw_base_instance",
    DrawChromaAliveInstructions = "draw_chroma_alive_instructions",
    DrawConstantStep = "draw_constant_step",
    DrawCounts = "draw_counts",
    DrawDepth = "draw_depth",
    DrawDepthInstructions = "draw_depth_instructions",
    DrawDepthRange = "draw_depth_range",
    DrawDepthTests = "draw_depth_tests",
    DrawDualSource = "draw_dual_source",
    DrawDualSourceRefused = "draw_dual_source_refused",
    DrawFourSamples = "draw_four_samples",
    DrawHeldStateInstructions = "draw_held_state_instructions",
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
    DrawPatchesFactorScale = "draw_patches_factor_scale",
    DrawPatchesFactorSteps = "draw_patches_factor_steps",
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
    EndStamp = "end_stamp",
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
    ExecutionWidth = "execution_width",
    Export = "export",
    ExportImage = "export_image",
    ExportSubmits = "export_submits",
    ExportedOvers = "exported_overs",
    ExportedOversInPlace = "exported_overs_in_place",
    ExtendedContentsAtEncode = "extended_contents_at_encode",
    ExtendedContentsAtOnce = "extended_contents_at_once",
    ExtendedContentsFinished = "extended_contents_finished",
    ExtendedContentsRoutes = "extended_contents_routes",
    ExtendedRangeArgumentBuffer = "extended_range_argument_buffer",
    ExtendedRangeKernels = "extended_range_kernels",
    ExtendedRangePrivate = "extended_range_private",
    ExtendedRangeSourceColorBlend = "extended_range_source_color_blend",
    ExtendedRangeSourceColorFunction = "extended_range_source_color_function",
    ExtendedRangeSourceColorInput = "extended_range_source_color_input",
    ExtendedRangeSrgbBlend = "extended_range_srgb_blend",
    ExtendedRangeSrgbInput = "extended_range_srgb_input",
    ExtendedRangeSrgbClear = "extended_range_srgb_clear",
    ExtendedRangeSrgbCentre = "extended_range_srgb_centre",
    ExtendedRangeSrgbTwins = "extended_range_srgb_twins",
    ExtendedRangeSrgbWhite = "extended_range_srgb_white",
    ExtendedRangeSrgbCompiled = "extended_range_srgb_compiled",
    ExtendedRangeSrgbDispatches = "extended_range_srgb_dispatches",
    ExtendedRangeSrgbDraws = "extended_range_srgb_draws",
    ExtendedRangeSrgbFilter = "extended_range_srgb_filter",
    ExtendedRangeSrgbImplicit = "extended_range_srgb_implicit",
    ExtendedRangeSrgbLevel = "extended_range_srgb_level",
    ExtendedRangeSrgbLevels = "extended_range_srgb_levels",
    ExtendedRangeSrgbMany = "extended_range_srgb_many",
    ExtendedRangeSrgbVariants = "extended_range_srgb_variants",
    ExtendedRangeTargets = "extended_range_targets",
    ExtendedRangeViews = "extended_range_views",
    FailedDeviceIdleWait = "failed_device_idle_wait",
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
    FaultLossTiming = "fault_loss_timing",
    FaultLossTrail = "fault_loss_trail",
    FaultLossWait = "fault_loss_wait",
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
    FetchHeldRange = "fetch_held_range",
    FetchModifierPlane = "fetch_modifier_plane",
    FetchOrdered = "fetch_ordered",
    FetchOrderedAdd = "fetch_ordered_add",
    FetchNativeAdd = "fetch_native_add",
    FetchOver = "fetch_over",
    FetchRenderTarget = "fetch_render_target",
    FetchStorage = "fetch_storage",
    FetchSurface = "fetch_surface",
    FilterNest = "filter_nest",
    FilterNestPixel = "filter_nest_pixel",
    FilterNestPixelSwitched = "filter_nest_pixel_switched",
    FilterNestSwitched = "filter_nest_switched",
    FlatCenter = "flat_center",
    FloatDepthUpload = "float_depth_upload",
    Floor = "floor",
    FormedMakes = "formed_makes",
    FragmentSimdFills = "fragment_simd_fills",
    FragmentSubgroupSize = "fragment_subgroup_size",
    FrameCounts = "frame_counts",
    FrameCountsWithoutTheLoop = "frame_counts_without_the_loop",
    FramebuffersFreedHandles = "framebuffers_freed_handles",
    FramebuffersKept = "framebuffers_kept",
    FramebuffersPastBound = "framebuffers_past_bound",
    FreeWindowGiveBacks = "free_window_give_backs",
    FreeWindowLateImage = "free_window_late_image",
    FreeWindowMark = "free_window_mark",
    FreeWindowTake = "free_window_take",
    FreeWindowViews = "free_window_views",
    FunctionTables = "function_tables",
    FunctionTablesById = "function_tables_by_id",
    FunctionTablesDrawn = "function_tables_drawn",
    FunctionTablesPlaced = "function_tables_placed",
    FunctionTablesReturned = "function_tables_returned",
    HalfFma = "half_fma",
    HalfSimdReductions = "half_simd_reductions",
    HandlerOrders = "handler_orders",
    HandlerSetsLaterWait = "handler_sets_later_wait",
    HandlerBeforeLaterWork = "handler_before_later_work",
    Heap = "heap",
    HeapAliasAcross = "heap_alias_across",
    HeapAliasArraysAcross = "heap_alias_arrays_across",
    HeapAliasArraysOne = "heap_alias_arrays_one",
    HeapAliasMovedOver = "heap_alias_moved_over",
    HeapAliasNextCommandBuffer = "heap_alias_next_command_buffer",
    HeapAliasOne = "heap_alias_one",
    HeapAliasOneEncoder = "heap_alias_one_encoder",
    HeapAliasOtherQueue = "heap_alias_other_queue",
    HeapAliasSteps = "heap_alias_steps",
    HeapAtomicGroupMembers = "heap_atomic_group_members",
    HeapTextureAtomics = "heap_texture_atomics",
    HeapTextureAtomicsWithoutFormatlessTexelBuffers = "heap_texture_atomics_without_formatless_texel_buffers",
    HeapTextureBuffers = "heap_texture_buffers",
    HeapTextureLevels = "heap_texture_levels",
    HeapViews = "heap_views",
    HeldLoopReads = "held_loop_reads",
    HeldReadWalks = "held_read_walks",
    HomeMoves = "home_moves",
    HostByType = "host_by_type",
    HostBytes = "host_bytes",
    HostCopyByUsage = "host_copy_by_usage",
    HostFence = "host_fence",
    HostInPlace = "host_in_place",
    HostLimitAhead = "host_limit_ahead",
    HostLimitFill = "host_limit_fill",
    HostLimitNone = "host_limit_none",
    HostLimitShared = "host_limit_shared",
    HostLimitSpill = "host_limit_spill",
    HostMake = "host_make",
    IcbCaches = "icb_caches",
    IcbCpuEncoded = "icb_cpu_encoded",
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
    IcbDispatchedRange = "icb_dispatched_range",
    IcbEncodedDraws = "icb_encoded_draws",
    IcbEncodedIndexedPatchDraws = "icb_encoded_indexed_patch_draws",
    IcbEncodedPatchDraws = "icb_encoded_patch_draws",
    IcbEncodedPlainDraws = "icb_encoded_plain_draws",
    IcbEncoderBind = "icb_encoder_bind",
    IcbEncoderCount = "icb_encoder_count",
    IcbExecutionInstructions = "icb_execution_instructions",
    IcbIdleRegionsInstructions = "icb_idle_regions_instructions",
    IcbHeldThenDispatch = "icb_held_then_dispatch",
    IcbIndexTypes = "icb_index_types",
    IcbInheritedAttributes = "icb_inherited_attributes",
    IcbInheritedBuffers = "icb_inherited_buffers",
    IcbNilBind = "icb_nil_bind",
    IcbNilReset = "icb_nil_reset",
    IcbOwnStates = "icb_own_states",
    IcbOwnStatesCopied = "icb_own_states_copied",
    IcbOwnStatesHeld = "icb_own_states_held",
    IcbOwnStatesKept = "icb_own_states_kept",
    IcbOwnStatesRefused = "icb_own_states_refused",
    IcbPrimitiveTypes = "icb_primitive_types",
    IcbReadBack = "icb_read_back",
    IcbTwoCommits = "icb_two_commits",
    IcbPrimitiveTypesRefused = "icb_primitive_types_refused",
    IcbPartBytes = "icb_part_bytes",
    IcbParts = "icb_parts",
    IcbPatchPair = "icb_patch_pair",
    IcbRecordInstructions = "icb_record_instructions",
    IcbRecordParts = "icb_record_parts",
    IcbRecordTokens = "icb_record_tokens",
    IcbRecordTokens128 = "icb_record_tokens_128",
    IcbPlaced = "icb_placed",
    IcbPlainAndIndexed = "icb_plain_and_indexed",
    IcbPool = "icb_pool",
    IcbRefusedTypes = "icb_refused_types",
    IcbResets = "icb_resets",
    IcbCopies = "icb_copies",
    IcbShaderCopies = "icb_shader_copies",
    IcbSizes = "icb_sizes",
    IcbStageIn = "icb_stage_in",
    IcbStrides = "icb_strides",
    IcbTokens = "icb_tokens",
    IcbTokens128 = "icb_tokens_128",
    IcbUncheckedSlots = "icb_unchecked_slots",
    IcbVisibility = "icb_visibility",
    IcbZeros = "icb_zeros",
    IdleEventsCount = "idle_events_count",
    IdleLongBound = "idle_long_bound",
    IdleLongInFlight = "idle_long_in_flight",
    IdleLongRotation = "idle_long_rotation",
    IdleLongSlowReuse = "idle_long_slow_reuse",
    IdleManyEventsYoung = "idle_many_events_young",
    IdleQuiet = "idle_quiet",
    IdleQuietAfterRead = "idle_quiet_after_read",
    IdleQuietKeepsFirstRegion = "idle_quiet_keeps_first_region",
    IdleQuietKeepsReserve = "idle_quiet_keeps_reserve",
    IdleQuietReserveBound = "idle_quiet_reserve_bound",
    IdleQuietSeenLate = "idle_quiet_seen_late",
    IdleStocked = "idle_stocked",
    ImageReadsOutOfRange = "image_reads_out_of_range",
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
    ImportDmaBufsBindPending = "import_dma_bufs_bind_pending",
    ImportDmaBufsBindReadsEnd = "import_dma_bufs_bind_reads_end",
    ImportDmaBufsTime = "import_dma_bufs_time",
    ImportHostMemory = "import_host_memory",
    ImportOneDmaBufTime = "import_one_dma_buf_time",
    ImportHostMemoryTime = "import_host_memory_time",
    ImportManagedDrop = "import_managed_drop",
    ImportOvers = "import_overs",
    ImportOversDraw = "import_overs_draw",
    ImportOversLayouts = "import_overs_layouts",
    ImportPadding = "import_padding",
    ImportSharedFile = "import_shared_file",
    ImportTexture = "import_texture",
    ImportViewDmaBufsTime = "import_view_dma_bufs_time",
    ImportedAliases = "imported_aliases",
    InPlaceReads = "in_place_reads",
    InPlaceReadsBlended = "in_place_reads_blended",
    InPlaceReadsBeyond = "in_place_reads_beyond",
    InPlaceReadsUnordered = "in_place_reads_unordered",
    InPlaceViews = "in_place_views",
    IndexBuffersKept = "index_buffers_kept",
    InternalsOffTheCaller = "internals_off_the_caller",
    InterpolationAlone = "interpolation_alone",
    InterpolationExact = "interpolation_exact",
    InterpolationExactSamples = "interpolation_exact_samples",
    KeptLibraries = "kept_libraries",
    KeptLibrariesLive = "kept_libraries_live",
    KeptLibrariesRender = "kept_libraries_render",
    KernelMapApart = "kernel_map_apart",
    KernelMapIdle = "kernel_map_idle",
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
    LaterAttachmentCleared = "later_attachment_cleared",
    LaterAttachmentOverHeap = "later_attachment_over_heap",
    LaterAttachmentReads = "later_attachment_reads",
    LaterCellsLines = "later_cells_lines",
    LaterCellsPoints = "later_cells_points",
    Layered = "layered",
    Layouts = "layouts",
    LineBytes = "line_bytes",
    LineBytesHeap = "line_bytes_heap",
    LineBytesImage = "line_bytes_image",
    LineFirstDraw = "line_first_draw",
    LineWidth = "line_width",
    LinearPitch = "linear_pitch",
    LinearPlaneBeside = "linear_plane_beside",
    LinearPlaneDepth = "linear_plane_depth",
    LinearPlaneNoDraw = "linear_plane_no_draw",
    LinearPlaneResolve = "linear_plane_resolve",
    LinearPlaneStandIns = "linear_plane_stand_ins",
    LinearPlanes = "linear_planes",
    LinearSamples = "linear_samples",
    LinearSamplesLooped = "linear_samples_looped",
    LinearViewAtomics = "linear_view_atomics",
    LinearViewAtomicsR32uintView = "linear_view_atomics_r32uint_view",
    LodClampBinds = "lod_clamp_binds",
    LodClampSamples = "lod_clamp_samples",
    LodClampVariantsFull = "lod_clamp_variants_full",
    LodClampVariantsKept = "lod_clamp_variants_kept",
    LodClampVariantsLoop = "lod_clamp_variants_loop",
    LoopEnables = "loop_enables",
    LostWritesDiscard = "lost_writes_discard",
    LostWritesEarlyTests = "lost_writes_early_tests",
    LostWritesPerSample = "lost_writes_per_sample",
    MakePartsSurface = "make_parts_surface",
    MakePartsTexture = "make_parts_texture",
    MakerAskInWindow = "maker_ask_in_window",
    MakerSleepsQuiet = "maker_sleeps_quiet",
    MakerStopInWindow = "maker_stop_in_window",
    MakerYield = "maker_yield",
    Managed = "managed",
    ManagedAtCommit = "managed_at_commit",
    ManagedBesideAName = "managed_beside_a_name",
    ManagedBesideANameDrawn = "managed_beside_a_name_drawn",
    ManagedBuffersGone = "managed_buffers_gone",
    ManagedCaptureHeld = "managed_capture_held",
    ManagedCaptureInstructions = "managed_capture_instructions",
    ManagedCaptureOrder = "managed_capture_order",
    ManagedCopyBackPastAFailedBegin = "managed_copy_back_past_a_failed_begin",
    ManagedCopyInBehindAReader = "managed_copy_in_behind_a_reader",
    ManagedCopyInFlushed = "managed_copy_in_flushed",
    ManagedCopyInPerRange = "managed_copy_in_per_range",
    ManagedDeclaredCommit = "managed_declared_commit",
    ManagedEmptyCommit = "managed_empty_commit",
    ManagedFillAfterASignal = "managed_fill_after_a_signal",
    ManagedFirstNamingCommit = "managed_first_naming_commit",
    ManagedIndirectOver = "managed_indirect_over",
    ManagedLongRange = "managed_long_range",
    ManagedNamedByABlitEncoder = "managed_named_by_a_blit_encoder",
    ManagedNamedByARenderEncoder = "managed_named_by_a_render_encoder",
    ManagedNamedByCompute = "managed_named_by_compute",
    ManagedNamedThroughATexture = "managed_named_through_a_texture",
    ManagedNamesLookedUp = "managed_names_looked_up",
    ManagedNarrowName = "managed_narrow_name",
    ManagedNeverNamed = "managed_never_named",
    ManagedOverADmaBuf = "managed_over_a_dma_buf",
    ManagedOverBeforeACapture = "managed_over_before_a_capture",
    ManagedOverHeldBeforeACapture = "managed_over_held_before_a_capture",
    ManagedOverPassingAGroup = "managed_over_passing_a_group",
    ManagedOverPassingOneHeldForRoom = "managed_over_passing_one_held_for_room",
    ManagedOverWrittenBeforeACapture = "managed_over_written_before_a_capture",
    ManagedOverWrittenBehindAPassingCapture = "managed_over_written_behind_a_passing_capture",
    ManagedOverWrittenHeldBeforeACapture = "managed_over_written_held_before_a_capture",
    ManagedPlaced = "managed_placed",
    ManagedQuietCommit = "managed_quiet_commit",
    ManagedReadAfterAWriteEncodedAfterIt = "managed_read_after_a_write_encoded_after_it",
    ManagedReadAheadOfAWriteEncodedBeforeIt = "managed_read_ahead_of_a_write_encoded_before_it",
    ManagedReadOnAnotherQueueAfterACompletedWrite = "managed_read_on_another_queue_after_a_completed_write",
    ManagedSettled = "managed_settled",
    ManagedTwoCopyRule = "managed_two_copy_rule",
    ManagedWholeUpToTheBound = "managed_whole_up_to_the_bound",
    ManagedWrittenByTheGpu = "managed_written_by_the_gpu",
    ManagedWrittenMarkGivenBack = "managed_written_mark_given_back",
    MemoryAllocationCount = "memory_allocation_count",
    Memoryless = "memoryless",
    MemorylessBytes = "memoryless_bytes",
    MemorylessEmptyErrorTimes = "memoryless_empty_error_times",
    MemorylessErrorTimes = "memoryless_error_times",
    MemorylessGpuRun = "memoryless_gpu_run",
    MemorylessHeap = "memoryless_heap",
    MemorylessRefusals = "memoryless_refusals",
    MemorylessResolveResume = "memoryless_resolve_resume",
    MemorylessResolveStores = "memoryless_resolve_stores",
    MemorylessTransientFetch = "memoryless_transient_fetch",
    MemorylessTransientFetchWithoutLoop = "memoryless_transient_fetch_without_loop",
    MemorylessUses = "memoryless_uses",
    MeshCosts = "mesh_costs",
    MeshDepthRange = "mesh_depth_range",
    MeshDraw = "mesh_draw",
    MeshDrawUnaligned = "mesh_draw_unaligned",
    MeshPieces = "mesh_pieces",
    MeshState = "mesh_state",
    MeshStateDrawn = "mesh_state_drawn",
    MinLod = "min_lod",
    Mipmaps = "mipmaps",
    MismatchedVaryings = "mismatched_varyings",
    MismatchedVaryingsHalfToFloat = "mismatched_varyings_half_to_float",
    MixedInputs = "mixed_inputs",
    ModifyOverManaged = "modify_over_managed",
    MoltenvkSemaphores = "moltenvk_semaphores",
    MoltenvkSemaphoresRead = "moltenvk_semaphores_read",
    MultisampleBytes = "multisample_bytes",
    MultisampleBytesDepth16Part = "multisample_bytes_depth16_part",
    MultisampleBytesOfBoth = "multisample_bytes_of_both",
    MultisampleBytesOfBothSlices = "multisample_bytes_of_both_slices",
    NarrowAttributes = "narrow_attributes",
    NarrowClamps = "narrow_clamps",
    NarrowConversions = "narrow_conversions",
    NarrowFloats = "narrow_floats",
    NilSlots = "nil_slots",
    NoAttachment = "no_attachment",
    OneQueueMade = "one_queue_made",
    OneQueueUsed = "one_queue_used",
    OpenclBarrier = "opencl_barrier",
    OpenclDataHalf3 = "opencl_data_half3",
    OpenclDataMad = "opencl_data_mad",
    OpenclDataNarrow = "opencl_data_narrow",
    OpenclDataNativePowr = "opencl_data_native_powr",
    OpenclDataVload3 = "opencl_data_vload3",
    OpenclDataVstoreHalf = "opencl_data_vstore_half",
    OpenclDataVstoreHalfNan = "opencl_data_vstore_half_nan",
    OpenclLines = "opencl_lines",
    OpenclLocalLsum = "opencl_local_lsum",
    OpenclLocalLsum256 = "opencl_local_lsum_256",
    OpenclLocalTiledMatmul = "opencl_local_tiled_matmul",
    OpenclLocalTiledMatmulBoth = "opencl_local_tiled_matmul_both",
    OpenclLocalTiledMatmulGlobal = "opencl_local_tiled_matmul_global",
    OpenclMode = "opencl_mode",
    OpenclModeBarrierOfFlags1OrdersThreadgroupDataAcrossWaves = "opencl_mode_barrier_of_flags_1_orders_threadgroup_data_across_waves",
    OpenclModeBarrierOfFlags2OrdersDeviceDataAcrossWaves = "opencl_mode_barrier_of_flags_2_orders_device_data_across_waves",
    OpenclModeBarrierOfFlags3OrdersDeviceDataAcrossWaves = "opencl_mode_barrier_of_flags_3_orders_device_data_across_waves",
    OpenclModeBarrierOfFlags3OrdersThreadgroupDataAcrossWaves = "opencl_mode_barrier_of_flags_3_orders_threadgroup_data_across_waves",
    OpenclModeConversions = "opencl_mode_conversions",
    OpenclModeItems = "opencl_mode_items",
    OpenclModeThreeOperandBarrierOfFlags1OrdersThreadgroupDataAcrossWaves = "opencl_mode_three_operand_barrier_of_flags_1_orders_threadgroup_data_across_waves",
    OpenclModeThreeOperandBarrierOfFlags2OrdersDeviceDataAcrossWaves = "opencl_mode_three_operand_barrier_of_flags_2_orders_device_data_across_waves",
    OpenclModeThreeOperandBarrierOfFlags3OrdersDeviceDataAcrossWaves = "opencl_mode_three_operand_barrier_of_flags_3_orders_device_data_across_waves",
    OpenclModeThreeOperandBarrierOfFlags3OrdersThreadgroupDataAcrossWaves = "opencl_mode_three_operand_barrier_of_flags_3_orders_threadgroup_data_across_waves",
    OpenclShapesAtomics = "opencl_shapes_atomics",
    OpenclShapesSampler = "opencl_shapes_sampler",
    OpenclShapesWrite = "opencl_shapes_write",
    OpenclSwizzlesQuery = "opencl_swizzles_query",
    OpenclSwizzlesRead = "opencl_swizzles_read",
    OpenclSwizzlesWrite = "opencl_swizzles_write",
    OpenglModeDepth = "opengl_mode_depth",
    OpenglModeVoid = "opengl_mode_void",
    OpenglModeVoidRefused = "opengl_mode_void_refused",
    Over = "over",
    OverAliases = "over_aliases",
    OverAliveInstructions = "over_alive_instructions",
    OverCauses = "over_causes",
    OverCopiedLife = "over_copied_life",
    OverCopyLayouts = "over_copy_layouts",
    OverDeclared = "over_declared",
    OverDrawBack = "over_draw_back",
    OverFormatCompressed = "over_format_compressed",
    OverFormatDepth = "over_format_depth",
    OverFormatStencil = "over_format_stencil",
    OverKeptInstructions = "over_kept_instructions",
    OverManaged = "over_managed",
    OverManagedHeld = "over_managed_held",
    OverManagedReleased = "over_managed_released",
    OverManagedUncommitted = "over_managed_uncommitted",
    OverQueryBack = "over_query_back",
    OverQueryBackOnce = "over_query_back_once",
    OverReach = "over_reach",
    OverReached = "over_reached",
    OverRead = "over_read",
    OverReads = "over_reads",
    OverSelf = "over_self",
    OverShared = "over_shared",
    OverStored = "over_stored",
    OverUntouched = "over_untouched",
    OverWrittenInstructions = "over_written_instructions",
    OwnCommandBuffers = "own_command_buffers",
    OwnImageMoves = "own_image_moves",
    OwnThreadWaits = "own_thread_waits",
    PaddedPhotoBetween = "padded_photo_between",
    PaddedPhotoCompiled = "padded_photo_compiled",
    PaddedPhotoDraw = "padded_photo_draw",
    PaddedPhotoHandles = "padded_photo_handles",
    PaddedPhotoIntegers = "padded_photo_integers",
    PaddedPhotoPlanes = "padded_photo_planes",
    PaddedPhotoStorage = "padded_photo_storage",
    PaddedPhotoSurface = "padded_photo_surface",
    PaddedPhotoTime = "padded_photo_time",
    PaddedPhotoVariants = "padded_photo_variants",
    PartialCopies = "partial_copies",
    PassCountsAlphaPlane = "pass_counts_alpha_plane",
    PassCountsAlphaPlaneUnread = "pass_counts_alpha_plane_unread",
    PassCountsBlittedBefore = "pass_counts_blitted_before",
    PassCountsClearedBefore = "pass_counts_cleared_before",
    PassCountsCopyFirst = "pass_counts_copy_first",
    PassCountsFirstBarrier = "pass_counts_first_barrier",
    PassCountsFirstDraw = "pass_counts_first_draw",
    PassCountsNoDraw = "pass_counts_no_draw",
    PassCountsOverCopies = "pass_counts_over_copies",
    PassCountsQueryFirst = "pass_counts_query_first",
    PassCountsRepeatedSets = "pass_counts_repeated_sets",
    PassCut = "pass_cut",
    PassCutBytes = "pass_cut_bytes",
    PassCutFences = "pass_cut_fences",
    PassCutInstructions = "pass_cut_instructions",
    PassCutManaged = "pass_cut_managed",
    PassCutReach = "pass_cut_reach",
    PassCutReads = "pass_cut_reads",
    PassCutResolved = "pass_cut_resolved",
    PassCutVisibility = "pass_cut_visibility",
    PassKeptWhole = "pass_kept_whole",
    PassReachClear = "pass_reach_clear",
    PassReachDraw = "pass_reach_draw",
    PassReachScissor = "pass_reach_scissor",
    PipelineLibraries = "pipeline_libraries",
    PipelineLibrariesNoLoop = "pipeline_libraries_no_loop",
    PipelineLibrariesNoLoopOrder = "pipeline_libraries_no_loop_order",
    PipelineLibrariesNoLoopPasses = "pipeline_libraries_no_loop_passes",
    PipelineLibrariesPasses = "pipeline_libraries_passes",
    PipelineLibrariesWhole = "pipeline_libraries_whole",
    PixelInterlock = "pixel_interlock",
    PlacedOff16 = "placed_off_16",
    PlaneBindLocks = "plane_bind_locks",
    PlaneCensus = "plane_census",
    PlaneHandleGather = "plane_handle_gather",
    PlaneSegmentBindLocks = "plane_segment_bind_locks",
    PlannedCopyCause = "planned_copy_cause",
    PointSizeNote = "point_size_note",
    PoolReach = "pool_reach",
    Present = "present",
    PresentAsyncAcquire = "present_async_acquire",
    PresentAsyncAcquireLoss = "present_async_acquire_loss",
    PresentHeadless = "present_headless",
    PresentHoldsSubmissions = "present_holds_submissions",
    PresentInputViews = "present_input_views",
    PresentKernelEnd = "present_kernel_end",
    PresentOutOfMemory = "present_out_of_memory",
    PresentRefusals = "present_refusals",
    PresentTwo = "present_two",
    PrivateArena51200 = "private_arena_51200",
    PrivateArena7176 = "private_arena_7176",
    PrivateArena9216 = "private_arena_9216",
    PrivateArenaOrder = "private_arena_order",
    PrivateArenaRace = "private_arena_race",
    PrivateOvers = "private_overs",
    PrivateOversSettled = "private_overs_settled",
    PrivateOversSharedRules = "private_overs_shared_rules",
    PrivateSampleMask = "private_sample_mask",
    PrivateSinks2100 = "private_sinks_2100",
    PrivateSinks4 = "private_sinks_4",
    PrivateSinksNan = "private_sinks_nan",
    PushWindow = "push_window",
    PushWindow128 = "push_window_128",
    PushWindow128Rebound = "push_window_128_rebound",
    PushWindowHeld = "push_window_held",
    PushWindowRebound = "push_window_rebound",
    QuadControl = "quad_control",
    QuadMasksAndScans = "quad_masks_and_scans",
    QuadShuffles = "quad_shuffles",
    QuadSumAfterAReturn = "quad_sum_after_a_return",
    QuadTargetCut = "quad_target_cut",
    QuadVotes = "quad_votes",
    QueryOnlyTextures = "query_only_textures",
    QueueRecords = "queue_records",
    QueueRoomQuiesce = "queue_room_quiesce",
    QueueStageBarriers = "queue_stage_barriers",
    Raster = "raster",
    RawFillMode2 = "raw_fill_mode_2",
    ReadWriteBeyond = "read_write_beyond",
    ReadWriteTier = "read_write_tier",
    ReadbackUnwrittenPair = "readback_unwritten_pair",
    ReaperWakes = "reaper_wakes",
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
    RefusedComputeNames = "refused_compute_names",
    ReleaseAfterLoss = "release_after_loss",
    ReleaseAfterLossInFlight = "release_after_loss_in_flight",
    ReleaseBehindOtherWork = "release_behind_other_work",
    RenderAnsweredEarly = "render_answered_early",
    RenderPassFormatsInline = "render_pass_formats_inline",
    RenderPassObjects = "render_pass_objects",
    RenderPassRefusals = "render_pass_refusals",
    RenderPassTwin = "render_pass_twin",
    RenderPasses = "render_passes",
    RenderPastCap = "render_past_cap",
    RenderPostProcess = "render_post_process",
    RenderRefused = "render_refused",
    RenderSampleId = "render_sample_id",
    RenderShared = "render_shared",
    RenderTables = "render_tables",
    RepeatedDepthFrames = "repeated_depth_frames",
    RepeatedDepthFramesLong = "repeated_depth_frames_long",
    RepeatedHeapFrames = "repeated_heap_frames",
    RepeatedHeapFramesLong = "repeated_heap_frames_long",
    RepeatedMadeFrames = "repeated_made_frames",
    RepeatedMadeFramesLong = "repeated_made_frames_long",
    ReportedLossAsGiven = "reported_loss_as_given",
    ReportedLossHandOver = "reported_loss_hand_over",
    ReportedLossHandOverSubmission = "reported_loss_hand_over_submission",
    ReportedLossHeldFirst = "reported_loss_held_first",
    ReportedLossIdleWait = "reported_loss_idle_wait",
    ReportedLossUploadWait = "reported_loss_upload_wait",
    ResolveColor = "resolve_color",
    ResolveDepth = "resolve_depth",
    ResolveOver = "resolve_over",
    ResolveOverView = "resolve_over_view",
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
    RingClaim = "ring_claim",
    RingIdleFree = "ring_idle_free",
    RingOffTheLock = "ring_off_the_lock",
    RingSteady = "ring_steady",
    RowsAttendMaxRowsDiffer = "rows_attend_max_rows_differ",
    RowsAttendOneSimdGroup = "rows_attend_one_simd_group",
    RowsAttendRowsDiffer = "rows_attend_rows_differ",
    RowsAttendRowsEqual = "rows_attend_rows_equal",
    RowsAttendSumInAFixedLoop = "rows_attend_sum_in_a_fixed_loop",
    RowsAttendSumOutsideEveryLoop = "rows_attend_sum_outside_every_loop",
    SampleInterpolation = "sample_interpolation",
    SamplePositions = "sample_positions",
    SamplePositionsAtSample = "sample_positions_at_sample",
    SamplePositionsRead = "sample_positions_read",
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
    SamplingUnwrittenBlocks = "sampling_unwritten_blocks",
    ScheduledQuiesce = "scheduled_quiesce",
    ScheduledQuiesceHeld = "scheduled_quiesce_held",
    ScheduledQuiesceRead = "scheduled_quiesce_read",
    ScheduledRefusals = "scheduled_refusals",
    SecondQuiesce = "second_quiesce",
    SeededBeforeTheBody = "seeded_before_the_body",
    SegmentEncodeChild = "segment_encode_child",
    SegmentEncodeInstructions = "segment_encode_instructions",
    SetPools = "set_pools",
    SetPoolsLoop = "set_pools_loop",
    SetPoolsThreads = "set_pools_threads",
    SetReuse = "set_reuse",
    SetReuseFreed = "set_reuse_freed",
    SetReuseUniform = "set_reuse_uniform",
    SharedOverPassingAGroup = "shared_over_passing_a_group",
    SignedZeros = "signed_zeros",
    SimdNanMinMax = "simd_nan_min_max",
    SizeQueryReads = "size_query_reads",
    SlotArgumentSamplers = "slot_argument_samplers",
    SlotUsage = "slot_usage",
    SlotUsageDeclared = "slot_usage_declared",
    SmallDrawArguments = "small_draw_arguments",
    SmallDrawDeclared = "small_draw_declared",
    SmallDrawInstructions = "small_draw_instructions",
    SmallDrawManagedInstructions = "small_draw_managed_instructions",
    SmallLevels = "small_levels",
    Spill = "spill",
    Square = "square",
    SrgbDrawPushes = "srgb_draw_pushes",
    SrgbDrawVariants = "srgb_draw_variants",
    SrgbDraws = "srgb_draws",
    SrgbTwins = "srgb_twins",
    SrgbUnormViews = "srgb_unorm_views",
    SrgbVariants = "srgb_variants",
    StagingBandEdges = "staging_band_edges",
    StagingBandTakes = "staging_band_takes",
    StagingBands = "staging_bands",
    StagingFill = "staging_fill",
    StagingFirstCopies = "staging_first_copies",
    StagingFurtherGone = "staging_further_gone",
    StagingLockOrder = "staging_lock_order",
    StagingNoWait = "staging_no_wait",
    StallReadings = "stall_readings",
    StampsAcrossQueues = "stamps_across_queues",
    StartAfterTheOneBefore = "start_after_the_one_before",
    StateAnswers = "state_answers",
    StencilCounted = "stencil_counted",
    StencilExport = "stencil_export",
    StencilOverlap = "stencil_overlap",
    StencilRefusals = "stencil_refusals",
    StencilRoute = "stencil_route",
    StorageAliasImages = "storage_alias_images",
    StorageAliasImagesDescribed = "storage_alias_images_described",
    StorageAliasImagesUnextended = "storage_alias_images_unextended",
    StorageAliasSrgbXr = "storage_alias_srgb_xr",
    StorageAliases = "storage_aliases",
    StorageAliasesDescribed = "storage_aliases_described",
    StorageAliasesUnextended = "storage_aliases_unextended",
    StorageCubes = "storage_cubes",
    StorageElements = "storage_elements",
    StorageLevels = "storage_levels",
    StorageLevelsCounted = "storage_levels_counted",
    StorageLevelsDraw = "storage_levels_draw",
    StorageLevelsDropped = "storage_levels_dropped",
    StorageLevelsFull = "storage_levels_full",
    StorageLevelsRebind = "storage_levels_rebind",
    StoredSlotPointers = "stored_slot_pointers",
    SubmitBarriers = "submit_barriers",
    Surface = "surface",
    SurfaceApart = "surface_apart",
    SurfaceBindNotes = "surface_bind_notes",
    SurfaceBusy = "surface_busy",
    SurfaceChroma = "surface_chroma",
    SurfaceDrop = "surface_drop",
    SurfaceGeneral = "surface_general",
    SurfaceHandRecorder = "surface_hand_recorder",
    SurfaceHandRecorderApart = "surface_hand_recorder_apart",
    SurfaceJoin = "surface_join",
    SurfaceLayouts = "surface_layouts",
    SurfaceLoop = "surface_loop",
    SurfaceModifierPlane = "surface_modifier_plane",
    SurfaceModifierRefused = "surface_modifier_refused",
    SurfaceModifierUnheld = "surface_modifier_unheld",
    SurfaceModifierViews = "surface_modifier_views",
    SurfaceNextPicture = "surface_next_picture",
    SurfaceNoModifier = "surface_no_modifier",
    SurfaceReadyOrder = "surface_ready_order",
    SurfaceRelease = "surface_release",
    SurfaceReleaseAtCompletion = "surface_release_at_completion",
    SurfaceReleaseBindOnly = "surface_release_bind_only",
    SurfaceReleaseCopyForm = "surface_release_copy_form",
    SurfaceReleaseImportRetry = "surface_release_import_retry",
    SurfaceReleaseLost = "surface_release_lost",
    SurfaceReleaseMergeCalls = "surface_release_merge_calls",
    SurfaceReleaseNone = "surface_release_none",
    SurfaceStorage = "surface_storage",
    SurfaceTogether = "surface_together",
    SurfaceViews = "surface_views",
    SwizzledKernels = "swizzled_kernels",
    SwizzledMultisampleDepthCopy = "swizzled_multisample_depth_copy",
    SwizzledMultisampleDepthCopyNoFetchSlots = "swizzled_multisample_depth_copy_no_fetch_slots",
    SwizzledRenderTarget = "swizzled_render_target",
    SwizzledRenderTargetFetch = "swizzled_render_target_fetch",
    SwizzledRenderTargetFetchExhausted = "swizzled_render_target_fetch_exhausted",
    SwizzledRenderTargetNoFetchSlots = "swizzled_render_target_no_fetch_slots",
    SwizzledRenderTargetShadowFetch = "swizzled_render_target_shadow_fetch",
    SwizzledRenderTargetShadowNoFetchSlots = "swizzled_render_target_shadow_no_fetch_slots",
    SynchronizeOverManaged = "synchronize_over_managed",
    TakeSplit = "take_split",
    TextureAccesses = "texture_accesses",
    TextureAtomics = "texture_atomics",
    TextureAtomicsWithoutFormatlessReads = "texture_atomics_without_formatless_reads",
    TextureBufferAtomics = "texture_buffer_atomics",
    TextureBufferAtomicsWithoutFormatlessTexelBuffers = "texture_buffer_atomics_without_formatless_texel_buffers",
    TextureBufferBlits = "texture_buffer_blits",
    TextureBufferCopies = "texture_buffer_copies",
    TextureBufferReadThroughASampler = "texture_buffer_read_through_a_sampler",
    TextureBufferRefusals = "texture_buffer_refusals",
    TextureBufferViews = "texture_buffer_views",
    TextureBufferViewsAsWords = "texture_buffer_views_as_words",
    TextureBufferWords = "texture_buffer_words",
    TextureBufferWordsDraw = "texture_buffer_words_draw",
    TextureBufferWordsEnqueued = "texture_buffer_words_enqueued",
    TextureBufferWordsInstructions = "texture_buffer_words_instructions",
    TextureBufferWordsLater = "texture_buffer_words_later",
    TextureBufferWordsLaterDraw = "texture_buffer_words_later_draw",
    TextureBufferWordsLaterPatches = "texture_buffer_words_later_patches",
    TextureBufferWordsNoTwin = "texture_buffer_words_no_twin",
    TextureBufferWordsReused = "texture_buffer_words_reused",
    TextureBufferWordsShapes = "texture_buffer_words_shapes",
    TextureBuffers = "texture_buffers",
    TextureBuffersReadAndWritten = "texture_buffers_read_and_written",
    TextureContentsAliased = "texture_contents_aliased",
    TextureContentsBytes = "texture_contents_bytes",
    TextureContentsDepths = "texture_contents_depths",
    TextureContentsFormats = "texture_contents_formats",
    TextureContentsHeaps = "texture_contents_heaps",
    TextureContentsKept = "texture_contents_kept",
    TextureContentsLarge = "texture_contents_large",
    TextureContentsRefusals = "texture_contents_refusals",
    TextureContentsRow = "texture_contents_row",
    TextureContentsSamples = "texture_contents_samples",
    TextureContentsSlices = "texture_contents_slices",
    TextureContentsTiled = "texture_contents_tiled",
    TextureContentsZeroed = "texture_contents_zeroed",
    TextureDepthStencilTypes = "texture_depth_stencil_types",
    TextureFactsAgain = "texture_facts_again",
    TextureFactsLinearAlignment = "texture_facts_linear_alignment",
    TextureFactsPastCap = "texture_facts_past_cap",
    TextureFactsSweep = "texture_facts_sweep",
    TextureRows = "texture_rows",
    TextureRowsDrawCopies = "texture_rows_draw_copies",
    TextureRowsWithoutFormatlessTexelBuffers = "texture_rows_without_formatless_texel_buffers",
    TextureViews = "texture_views",
    TextureViewsOfCubes = "texture_views_of_cubes",
    TextureViewsOfLines = "texture_views_of_lines",
    ThreadgroupPast = "threadgroup_past",
    ThreadgroupStep = "threadgroup_step",
    TiledAtRun = "tiled_at_run",
    TiledCopies = "tiled_copies",
    TiledGpuLevels = "tiled_gpu_levels",
    TiledKeptInstructions = "tiled_kept_instructions",
    TiledLevels = "tiled_levels",
    TiledNotShared = "tiled_not_shared",
    TiledSegments = "tiled_segments",
    TiledWrites = "tiled_writes",
    TransientResolveColors = "transient_resolve_colors",
    TransientResolveDepth = "transient_resolve_depth",
    TransientResolveFailures = "transient_resolve_failures",
    TransientResolveInPlace = "transient_resolve_in_place",
    TransientResolveInterrupts = "transient_resolve_interrupts",
    TransientResolveOver = "transient_resolve_over",
    TransientResolveRecorders = "transient_resolve_recorders",
    TransientResolveSecondaryPool = "transient_resolve_secondary_pool",
    TwoPlaneHandleEdge = "two_plane_handle_edge",
    TwoPlaneHeapAlias = "two_plane_heap_alias",
    TwoPlaneHeapTarget = "two_plane_heap_target",
    TwoPlaneKernels = "two_plane_kernels",
    TwoPlaneMultiply = "two_plane_multiply",
    TwoPlaneOddTarget = "two_plane_odd_target",
    TwoPlaneReadHome = "two_plane_read_home",
    TwoPlaneRefusals = "two_plane_refusals",
    TwoPlaneSurface = "two_plane_surface",
    TwoPlaneSurfaceFetch = "two_plane_surface_fetch",
    TwoPlaneSurfaceFetchElements = "two_plane_surface_fetch_elements",
    TwoPlaneSurfaceUnread = "two_plane_surface_unread",
    TwoPlaneSurfaceView = "two_plane_surface_view",
    TwoPlaneSurfaceViewFormat = "two_plane_surface_view_format",
    TwoPlaneTargets = "two_plane_targets",
    TwoPlaneTexelPitch = "two_plane_texel_pitch",
    UnaliasedOvers = "unaliased_overs",
    UnattachedColors = "unattached_colors",
    UnknownUsageViews = "unknown_usage_views",
    UnrasterizedAnyPass = "unrasterized_any_pass",
    UploadCopyAfterCopy = "upload_copy_after_copy",
    UploadCut = "upload_cut",
    UploadHeldImage = "upload_held_image",
    UploadHeldLooks = "upload_held_looks",
    UploadLateReplace = "upload_late_replace",
    UsageReads = "usage_reads",
    UsageReadsDrawable = "usage_reads_drawable",
    UsageReadsExtended = "usage_reads_extended",
    UsageReadsHeap = "usage_reads_heap",
    UsageReadsOrder = "usage_reads_order",
    UsageReadsOwn = "usage_reads_own",
    UsageReadsRefused = "usage_reads_refused",
    UseHeap = "use_heap",
    VariantMakes = "variant_makes",
    VertexLoopEnables = "vertex_loop_enables",
    VertexReadAfterDraw = "vertex_read_after_draw",
    VertexReadBarrier = "vertex_read_barrier",
    VertexReadManagedViewed = "vertex_read_managed_viewed",
    VertexScaled = "vertex_scaled",
    VertexStaticReach = "vertex_static_reach",
    VertexStaticStrides = "vertex_static_strides",
    VertexStrides = "vertex_strides",
    VertexStridesUnfetched = "vertex_strides_unfetched",
    ViewLoopReads = "view_loop_reads",
    ViewRetention = "view_retention",
    ViewStorage = "view_storage",
    ViewStorageInPlace = "view_storage_in_place",
    ViewStorageKept = "view_storage_kept",
    ViewportDepths = "viewport_depths",
    ViewportMaps = "viewport_maps",
    ViewportPastBounds = "viewport_past_bounds",
    Viewports = "viewports",
    VisibilityAttachmentRead = "visibility_attachment_read",
    VisibilityBarrierInRendering = "visibility_barrier_in_rendering",
    VisibilityBuffer = "visibility_buffer",
    VisibilityCounts = "visibility_counts",
    VisibilityPages = "visibility_pages",
    VisibilityPools = "visibility_pools",
    VisibilityPoolsFlat = "visibility_pools_flat",
    VisibilityRefusals = "visibility_refusals",
    VisibilitySplit = "visibility_split",
    VisibilitySums = "visibility_sums",
    WgLattice = "wg_lattice",
    WholeCopyBetweenKeeps = "whole_copy_between_keeps",
    WholeCopyBetweenMoves = "whole_copy_between_moves",
    WholeCopyInLayouts = "whole_copy_in_layouts",
    WholeCopyInMoves = "whole_copy_in_moves",
    WholeCopyInRefills = "whole_copy_in_refills",
    WholeLevelClearKeeps = "whole_level_clear_keeps",
    WordBoundVariants = "word_bound_variants",
    WordHeapTargets = "word_heap_targets",
    WordTargetReads = "word_target_reads",
    WordTargetRefusals = "word_target_refusals",
    WordTargets = "word_targets",
    WordTargetsOverABuffer = "word_targets_over_a_buffer",
    WordTargetsWithoutTheExtendedImage = "word_targets_without_the_extended_image",
    WriteAfterRead = "write_after_read",
    WriteAfterReadBarriers = "write_after_read_barriers",
    YcbcrConvertedLoadedBox = "ycbcr_converted_loaded_box",
    YcbcrConvertedPlanesInPlace = "ycbcr_converted_planes_in_place",
    YcbcrConvertedStore = "ycbcr_converted_store",
    YcbcrConvertedUnstored = "ycbcr_converted_unstored",
    YcbcrIntegerGreen = "ycbcr_integer_green",
    YcbcrPlanesHalves = "ycbcr_planes_halves",
    YcbcrPlanesLoadStore = "ycbcr_planes_load_store",
    YcbcrPlanesLoadStoreSubsampled = "ycbcr_planes_load_store_subsampled",
    YcbcrPlanesOddTarget = "ycbcr_planes_odd_target",
    YcbcrPlanesMake = "ycbcr_planes_make",
    YcbcrPlanesNearestHalves = "ycbcr_planes_nearest_halves",
    YcbcrPlanesProbe = "ycbcr_planes_probe",
    YcbcrPlanesRenderSubsampled = "ycbcr_planes_render_subsampled",
    YcbcrPlanesRenderTarget = "ycbcr_planes_render_target",
    YcbcrPlanesUnrendered = "ycbcr_planes_unrendered",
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

/// Each name is a key part ([`is_key_part`]), no name ends in [`TWO_COPIES`], [`UNCALIBRATED`],
/// [`WITHOUT_STENCIL_EXPORT`], [`WITHOUT_FEEDBACK_LOOP`] or [`WITHOUT_GENERATED_COMMANDS`], and
/// the names and the second runs' labels ([`Label::two_copies`], [`Label::uncalibrated`],
/// [`Label::without_stencil_export`], [`Label::without_feedback_loop`],
/// [`Label::without_generated_commands`]) are all different: no two runs of a leg print under one
/// label, whichever tests the leg runs.
#[test]
fn every_label_is_a_key_part_of_its_own() {
    let mut problems = Vec::new();
    let mut seen = std::collections::BTreeMap::new();
    for &label in Label::ALL {
        let name = label.name();
        if !is_key_part(name) {
            problems.push(format!(
                "{label:?}: {name:?} is not a key part results.py reads: rename its row in \
                 labels.rs to lower-case letters, digits and _"
            ));
        }
        for suffix in [
            TWO_COPIES,
            UNCALIBRATED,
            WITHOUT_STENCIL_EXPORT,
            WITHOUT_FEEDBACK_LOOP,
            WITHOUT_GENERATED_COMMANDS,
        ] {
            if name.ends_with(suffix) {
                problems.push(format!(
                    "{label:?}: {name:?} ends in {suffix}, as a second run's label does: rename \
                     its row in labels.rs"
                ));
            }
        }
        let printed = [
            name.to_owned(),
            label.two_copies(),
            label.uncalibrated(),
            label.without_stencil_export(),
            label.without_feedback_loop(),
            label.without_generated_commands(),
        ];
        for printed in printed {
            if let Some(other) = seen.insert(printed.clone(), label) {
                problems.push(format!(
                    "{label:?} and {other:?} both print under {printed:?}: give one of them a \
                     name of its own in labels.rs"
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

/// A source's naming of a row: `Label::<variant>` at a line.
#[derive(Debug, PartialEq)]
struct Use {
    variant: String,
    line: usize,
    /// The function it is in and whether that is a test; none at a module's level.
    function: Option<(String, bool)>,
}

/// The lines of `text` that name a row as `Label::<variant>` ([`Use`]), line comments removed. The enclosing function is the
/// nearest `fn` line above the use, indented less than it, whose closing `}` at its own indent
/// (rustfmt's layout) is not above the use; a use at a module's level, as a test-making macro's
/// rows, has none.
fn uses(text: &str) -> Vec<Use> {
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
                out.push(Use {
                    variant,
                    line: at + 1,
                    function: function(at),
                });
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
    let mut named: std::collections::BTreeMap<String, Vec<(String, String)>> = Label::ALL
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
        for Use {
            variant,
            line,
            function,
        } in uses(&text)
        {
            let Some(places) = named.get_mut(&variant) else {
                continue;
            };
            let place = format!("{file}:{line}");
            if let Some((function, false)) = &function {
                problems.push(format!(
                    "{place}: Label::{variant} is named in {function}, which is not a test, so two \
                     tests could run under it: add a row to labels.rs for each test that calls \
                     {function}, name it in that test and pass it in"
                ));
            }
            let owner = function.map_or_else(|| "a macro's rows".to_owned(), |(name, _)| name);
            places.push((place, owner));
        }
    }
    for (variant, places) in &named {
        let Some(((first, owner), others)) = places.split_first() else {
            problems.push(format!(
                "Label::{variant} is named by no test: name it in the test that prints under it, \
                 or remove its row from labels.rs"
            ));
            continue;
        };
        for (place, test) in others {
            problems.push(format!(
                "{place}: Label::{variant} is already used by {owner} ({first}): {test} needs a \
                 label of its own: add a row to labels.rs and name it there"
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
        "records whose key does not start with a label: print each as `{{label}}/<name>` under \
         its test's row of labels.rs (add a row where the test has none): {problems:#?}"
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
    let named = |variant: &str, line, function: Option<(&str, bool)>| Use {
        variant: variant.to_owned(),
        line,
        function: function.map(|(name, test)| (name.to_owned(), test)),
    };
    assert_eq!(
        found,
        [
            named("Draws", 3, Some(("every_device_draws", true))),
            named("Helped", 7, Some(("helper", false))),
            named("Row", 11, None),
        ]
    );
}
