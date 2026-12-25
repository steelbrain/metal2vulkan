//! Metal's side of [`crate::case::Side::program_probe`] ([`crate::program_probes`]).

use super::api_probes::{
    run, words_dispatch, words_of, write_bytes, Buffer, CommandBuffer, Compute,
};
use super::resource_probes::{bind_texels, of_the_heap, over_the_texels, word_texture};
use super::{
    command_buffer_of, completion_channel, compute_encoder, new_queue, settled, settled_within,
    size,
};
use super::{order_probes::Handed, MetalSide};
use crate::api_probes::{ramp, Facts};
use crate::case::{Answer, Failure, Handle};
use crate::program_probes::{
    reached_bytes, ProgramProbe, BLOCKED, COLUMNS, EACH, EXTENT, LEVELS, RANGES, READ_TEXELS,
    SAMPLED_TEXELS, SIGNALLED, SOURCE, WORDS,
};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLDevice, MTLHazardTrackingMode, MTLHeap, MTLIndirectCommandBuffer,
    MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType, MTLIndirectRenderCommand,
    MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLResourceOptions, MTLResourceUsage, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage,
};
use std::ptr::NonNull;
use std::sync::mpsc;

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Render = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

/// `MTLResourceUsageSample`, which the headers mark deprecated and Metal takes.
const USAGE_SAMPLE: MTLResourceUsage = MTLResourceUsage(1 << 2);

/// One encoder that works on [`WORDS`] words of `buffer` in place.
fn in_place(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    state: &Compute,
    buffer: &Buffer,
    k: [u32; 2],
) -> Answer<()> {
    let encoder = compute_encoder(command_buffer)?;
    encoder.setComputePipelineState(state);
    words_dispatch(&encoder, (buffer, 0), (buffer, 0), k, WORDS);
    encoder.endEncoding();
    Ok(())
}

impl MetalSide {
    /// [`crate::case::Side::program_probe`].
    pub(super) fn answer_program_probe(
        &mut self,
        probe: ProgramProbe,
        library: Handle,
    ) -> Answer<Facts> {
        autoreleasepool(|_| match probe {
            ProgramProbe::EnqueuedInTurn => self.enqueued_in_turn(library),
            ProgramProbe::BehindADropped => self.behind_a_dropped(library),
            ProgramProbe::AwaitedBySeveral => self.awaited_by_several(library),
            ProgramProbe::HeapThroughArguments => self.heap_through_arguments(library),
            ProgramProbe::OverOneRange => self.over_one_range(library),
            ProgramProbe::RangeOfADraw => self.range_of_a_draw(library),
            ProgramProbe::LaneBarriers => self.lane_barriers(library),
            ProgramProbe::CountedThroughArguments => self.counted_through_arguments(library),
            ProgramProbe::ResetDescriptors => self.reset_descriptors(library),
            ProgramProbe::DispatchedDirectly => self.dispatched_directly(library),
            ProgramProbe::AliasedKinds => self.aliased_kinds(library),
        })
    }

    /// [`ProgramProbe::EnqueuedInTurn`].
    fn enqueued_in_turn(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apg_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        // A thread takes its turn from the one before it, twice: once to enqueue, in the threads'
        // order, and once to commit, in the reverse of it.
        let mut turns = Vec::new();
        let (enqueued, seen) = mpsc::channel::<Option<Handed<CommandBuffer>>>();
        let last = std::thread::scope(|scope| {
            for k in EACH {
                let (go, turn) = mpsc::channel::<()>();
                let enqueued = enqueued.clone();
                let own = Handed((queue.clone(), state.clone(), words.clone()));
                scope.spawn(move || {
                    let (queue, state, words) = own.take();
                    if turn.recv().is_err() {
                        return;
                    }
                    let made = command_buffer_of(&queue).ok();
                    if let Some(command_buffer) = &made {
                        command_buffer.enqueue();
                    }
                    let _ = enqueued.send(made.clone().map(Handed));
                    if turn.recv().is_err() {
                        return;
                    }
                    if let Some(command_buffer) = made {
                        let _ = in_place(&command_buffer, &state, &words, k);
                        command_buffer.commit();
                    }
                    let _ = enqueued.send(None);
                });
                turns.push(go);
            }
            let mut last = None;
            for turn in &turns {
                let _ = turn.send(());
                last = seen.recv().ok().flatten().map(Handed::take);
            }
            let last = last.map(|last: CommandBuffer| (completion_channel(&last), last));
            for turn in turns.iter().rev() {
                let _ = turn.send(());
                let _ = seen.recv();
            }
            last
        });
        let (done, last) = last.ok_or_else(|| Failure::named("CommandBuffer", "returned nil"))?;
        Ok(Facts::new()
            .value("status", settled(&done, &last).value())
            .words("words", &words_of(&words, WORDS)))
    }

    /// [`ProgramProbe::BehindADropped`].
    fn behind_a_dropped(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apg_words")?;
        let [dropped, behind] = [ramp(1, WORDS), ramp(2, WORDS)];
        let dropped = self.shared_words(&dropped, WORDS)?;
        let behind = self.shared_words(&behind, WORDS)?;
        autoreleasepool(|_| -> Answer<()> {
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            in_place(&command_buffer, &state, &dropped, EACH[0])?;
            command_buffer.enqueue();
            Ok(())
        })?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        in_place(&command_buffer, &state, &behind, EACH[1])?;
        let done = completion_channel(&command_buffer);
        command_buffer.commit();
        Ok(Facts::new()
            .value(
                "status",
                settled_within(BLOCKED, &done, &command_buffer).value(),
            )
            .words("dropped", &words_of(&dropped, WORDS))
            .words("behind", &words_of(&behind, WORDS)))
    }

    /// [`ProgramProbe::AwaitedBySeveral`].
    fn awaited_by_several(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "apg_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let source = self.probe_buffer(4 * WORDS as u64, MTLResourceOptions::StorageModePrivate)?;
        let out = self.shared_words(&[], EACH.len() * WORDS)?;
        let event =
            (self.device.newEvent()).ok_or_else(|| Failure::named("NewEvent", "returned nil"))?;
        let mut waiting = Vec::new();
        for (at, k) in EACH.into_iter().enumerate() {
            let queue = new_queue(&self.device)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            command_buffer.encodeWaitForEvent_value(&event, SIGNALLED);
            let encoder = compute_encoder(&command_buffer)?;
            encoder.setComputePipelineState(&state);
            words_dispatch(&encoder, (&out, 4 * WORDS * at), (&source, 0), k, WORDS);
            encoder.endEncoding();
            let done = completion_channel(&command_buffer);
            command_buffer.commit();
            waiting.push((done, command_buffer));
        }
        let queue = new_queue(&self.device)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        words_dispatch(&encoder, (&source, 0), (&given, 0), SOURCE, WORDS);
        encoder.endEncoding();
        command_buffer.encodeSignalEvent_value(&event, SIGNALLED);
        let mut facts = Facts::new().value("signalling/status", run(&command_buffer).value());
        for (at, (done, command_buffer)) in waiting.iter().enumerate() {
            let status = settled(done, command_buffer);
            facts = facts.value(format!("waiting/{at}/status"), status.value());
        }
        Ok(facts.words("words", &words_of(&out, EACH.len() * WORDS)))
    }

    /// [`ProgramProbe::HeapThroughArguments`].
    fn heap_through_arguments(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let fill = self.state_named(library, "apg_fill")?;
        let words = self.state_named(library, "apg_words")?;
        let reached = self.state_named(library, "apg_reached")?;
        let descriptor = word_texture();
        descriptor.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        let texture = (self.device).heapTextureSizeAndAlignWithDescriptor(&descriptor);
        let bytes = 4 * WORDS;
        let buffer = (self.device).heapBufferSizeAndAlignWithLength_options(bytes, of_the_heap());
        let at = texture.size.next_multiple_of(buffer.align);
        let heap =
            self.placement_heap((at + buffer.size) as u64, MTLHazardTrackingMode::Untracked)?;
        // SAFETY: each place is aligned as the device asks and ends inside the heap.
        let (texel, from) = unsafe {
            (
                heap.newTextureWithDescriptor_offset(&descriptor, 0),
                heap.newBufferWithLength_options_offset(bytes, of_the_heap(), at),
            )
        };
        let (Some(texel), Some(from)) = (texel, from) else {
            return Err(Failure::named("PlacedResource", "returned nil"));
        };
        let sampled = self.own_word_texture()?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let into = self.shared_words(&[], WORDS)?;
        let members = [
            from.gpuAddress(),
            into.gpuAddress(),
            texel.gpuResourceID().to_raw(),
            sampled.gpuResourceID().to_raw(),
        ];
        let arguments = reached_bytes(members);
        let held = self.shared_words(&[], arguments.len() / 4)?;
        write_bytes(&held, 0, &arguments);
        let fence =
            (self.device.newFence()).ok_or_else(|| Failure::named("NewFence", "returned nil"))?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&fill);
        for (texture, k) in [(&texel, READ_TEXELS), (&sampled, SAMPLED_TEXELS)] {
            // SAFETY: the kernel writes the 8x8 texture.
            unsafe { encoder.setTexture_atIndex(Some(texture), 0) };
            over_the_texels(&encoder, k);
        }
        encoder.setComputePipelineState(&words);
        words_dispatch(&encoder, (&from, 0), (&given, 0), EACH[0], WORDS);
        encoder.updateFence(&fence);
        encoder.endEncoding();
        let encoder = compute_encoder(&command_buffer)?;
        encoder.waitForFence(&fence);
        encoder.setComputePipelineState(&reached);
        encoder.useHeap(&heap);
        encoder.useResource_usage(
            ProtocolObject::from_ref(&*sampled),
            MTLResourceUsage::Read | USAGE_SAMPLE,
        );
        encoder.useResource_usage(ProtocolObject::from_ref(&*into), MTLResourceUsage::Write);
        // SAFETY: the kernel reads the argument buffer, whose resources the encoder was told of.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&held), 0, 0) };
        encoder.dispatchThreads_threadsPerThreadgroup(size([8, 8, 1]), size([8, 8, 1]));
        encoder.endEncoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer).value())
            .words("words", &words_of(&into, WORDS)))
    }

    /// [`ProgramProbe::OverOneRange`].
    fn over_one_range(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apg_words")?;
        let bytes = 4 * WORDS;
        let needs = (self.device).heapBufferSizeAndAlignWithLength_options(bytes, of_the_heap());
        let heap = self.placement_heap(needs.size as u64, MTLHazardTrackingMode::Untracked)?;
        let placed = || {
            // SAFETY: byte 0 of a heap of the buffer's own size.
            unsafe { heap.newBufferWithLength_options_offset(bytes, of_the_heap(), 0) }
                .ok_or_else(|| Failure::named("PlacedResource", "returned nil"))
        };
        let (first, second) = (placed()?, placed()?);
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let out = self.shared_words(&[], WORDS)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        for ((to, from), k) in [
            (&first, &given),
            (&second, &first),
            (&first, &second),
            (&out, &second),
        ]
        .into_iter()
        .zip(EACH)
        {
            words_dispatch(&encoder, (to, 0), (from, 0), k, WORDS);
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        encoder.endEncoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer).value())
            .words("words", &words_of(&out, WORDS)))
    }

    /// The pipeline of the columns with `fragment`, for indirect command buffers too.
    fn column_pipeline(&self, library: Handle, fragment: &str) -> Answer<Render> {
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&*self.function_of(library, "apg_column")?));
        descriptor.setFragmentFunction(Some(&*self.function_of(library, fragment)?));
        descriptor.setSupportIndirectCommandBuffers(true);
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setPixelFormat(MTLPixelFormat::R32Uint);
        (self.device)
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|error| Failure::named("NewRenderPipelineState", error.to_string()))
    }

    /// [`ProgramProbe::RangeOfADraw`].
    fn range_of_a_draw(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let drawn = self.column_pipeline(library, "apg_drawn")?;
        let ranged = self.column_pipeline(library, "apg_ranged")?;
        let texels = self.state_named(library, "apg_texels")?;
        let descriptor = MTLIndirectCommandBufferDescriptor::new();
        descriptor.setCommandTypes(MTLIndirectCommandType::Draw);
        descriptor.setInheritPipelineState(true);
        descriptor.setInheritBuffers(true);
        // SAFETY: the count is the commands the probe states.
        let commands = unsafe {
            (self.device).newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                &descriptor,
                COLUMNS as usize,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| Failure::named("NewIndirectCommandBuffer", "returned nil"))?;
        for column in 0..COLUMNS as usize {
            // SAFETY: the command is one of the buffer's, and its draw reads no buffer.
            unsafe {
                let command: Retained<ProtocolObject<dyn MTLIndirectRenderCommand>> =
                    commands.indirectRenderCommandAtIndex(column);
                command.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    1,
                    column,
                );
            }
        }
        let descriptor: Retained<MTLTextureDescriptor> = word_texture();
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        let target: Texture = (self.device.newTextureWithDescriptor(&descriptor))
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))?;
        let mut facts = Facts::new();
        for (frame, wanted) in RANGES.into_iter().enumerate() {
            let range = self.shared_words(&[], 2)?;
            let out = self.shared_words(&[], WORDS)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            for pass_at in 0..2 {
                let pass = MTLRenderPassDescriptor::renderPassDescriptor();
                // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
                let colour = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
                colour.setTexture(Some(&target));
                colour.setLoadAction(MTLLoadAction::Clear);
                colour.setClearColor(MTLClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 0.0,
                });
                colour.setStoreAction(MTLStoreAction::Store);
                let encoder: Retained<ProtocolObject<dyn MTLRenderCommandEncoder>> = command_buffer
                    .renderCommandEncoderWithDescriptor(&pass)
                    .ok_or_else(|| Failure::named("RenderCommandEncoder", "returned nil"))?;
                if pass_at == 0 {
                    encoder.setRenderPipelineState(&ranged);
                    let wanted: Vec<u8> = wanted.iter().flat_map(|w| w.to_le_bytes()).collect();
                    // SAFETY: the fragments write two words of `range` and read the copied two.
                    unsafe {
                        encoder.setFragmentBuffer_offset_atIndex(Some(&range), 0, 0);
                        encoder.setFragmentBytes_length_atIndex(
                            NonNull::from(&wanted[..]).cast(),
                            wanted.len(),
                            1,
                        );
                        encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                            MTLPrimitiveType::TriangleStrip,
                            0,
                            4,
                            COLUMNS as usize,
                        );
                    }
                } else {
                    encoder.setRenderPipelineState(&drawn);
                    // SAFETY: the buffer holds the range the pass before wrote, inside the
                    // commands.
                    unsafe {
                        encoder.executeCommandsInBuffer_indirectBuffer_indirectBufferOffset(
                            &commands, &range, 0,
                        );
                    }
                }
                encoder.endEncoding();
            }
            let encoder = compute_encoder(&command_buffer)?;
            encoder.setComputePipelineState(&texels);
            bind_texels(&encoder, &target, &out, 0);
            encoder.endEncoding();
            let status = run(&command_buffer);
            facts = facts
                .value(format!("frame/{frame}/status"), status.value())
                .words(format!("frame/{frame}/range"), &words_of(&range, 2))
                .words(format!("frame/{frame}/texels"), &words_of(&out, WORDS));
        }
        Ok(facts)
    }

    /// [`ProgramProbe::LaneBarriers`].
    fn lane_barriers(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apg_neighbours")?;
        let texture = self.own_word_texture()?;
        let words = self.shared_words(&[], WORDS)?;
        let out = self.shared_words(&[], WORDS)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        // SAFETY: the kernel writes a word a thread to each buffer and to threadgroup memory, and
        // a texel a thread.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&out), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&words), 0, 1);
            encoder.setTexture_atIndex(Some(&texture), 0);
            encoder.setThreadgroupMemoryLength_atIndex(4 * WORDS, 0);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size([8, 8, 1]), size([8, 8, 1]));
        encoder.endEncoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer).value())
            .words("right", &words_of(&out, WORDS)))
    }

    /// [`ProgramProbe::CountedThroughArguments`].
    fn counted_through_arguments(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let fill = self.state_named(library, "apg_fill")?;
        let counted = self.state_named(library, "apg_counted")?;
        let texels = self.state_named(library, "apg_texels")?;
        let descriptor = word_texture();
        descriptor.setUsage(
            MTLTextureUsage::ShaderRead
                | MTLTextureUsage::ShaderWrite
                | MTLTextureUsage::ShaderAtomic,
        );
        let counts: Texture = (self.device.newTextureWithDescriptor(&descriptor))
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))?;
        // SAFETY: a width and a height Metal takes.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Uint,
                EXTENT[0] as usize,
                EXTENT[1] as usize,
                false,
            )
        };
        // SAFETY: the extent has that many levels.
        unsafe { descriptor.setMipmapLevelCount(LEVELS as usize) };
        descriptor.setStorageMode(MTLStorageMode::Private);
        let levels: Texture = (self.device.newTextureWithDescriptor(&descriptor))
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))?;
        let ids = [
            counts.gpuResourceID().to_raw(),
            levels.gpuResourceID().to_raw(),
        ];
        let held = self.shared_words(&[], 4)?;
        write_bytes(&held, 0, ids.map(u64::to_le_bytes).as_flattened());
        let out = self.shared_words(&[], 2 * WORDS)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&fill);
        // SAFETY: the kernel writes the 8x8 texture.
        unsafe { encoder.setTexture_atIndex(Some(&counts), 0) };
        over_the_texels(&encoder, [0, 1]);
        encoder.setComputePipelineState(&counted);
        encoder.useResource_usage(
            ProtocolObject::from_ref(&*counts),
            MTLResourceUsage::Read | MTLResourceUsage::Write,
        );
        encoder.useResource_usage(ProtocolObject::from_ref(&*levels), MTLResourceUsage::Read);
        // SAFETY: the kernel reads the argument buffer, whose textures the encoder was told of,
        // and writes a word a thread.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&held), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&out), 4 * WORDS, 1);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size([8, 8, 1]), size([8, 8, 1]));
        encoder.setComputePipelineState(&texels);
        bind_texels(&encoder, &counts, &out, 0);
        encoder.endEncoding();
        let status = run(&command_buffer);
        let read = words_of(&out, 2 * WORDS);
        Ok(Facts::new()
            .value("status", status.value())
            .words("texels", &read[..WORDS])
            .words("levels", &read[WORDS..]))
    }
}
