//! Metal's side of [`crate::case::Side::chain_probe`] ([`crate::chain_probes`]).

use super::api_probes::{run, words_dispatch, words_of, Buffer, CommandBuffer, Compute};
use super::order_probes::Handed;
use super::{
    blit_encoder, command_buffer_of, completion_channel, compute_encoder, constant_values,
    new_queue, settled, size, MetalSide,
};
use crate::api_probes::{ramp, Facts, BOUND};
use crate::case::{Answer, Failure, Handle};
use crate::chain_probes::{
    constant, drawn, drawn_words, handed_on, ChainProbe, Child, AROUND, CHILDREN, ENDED, ORDERS,
    OVER_THEM, PLACED, PLACED_BYTES, QUEUES, REGIONS, SET_BY_THE_HANDLER, SIDE, STORED, THREADS,
    TURNS, WAITED, WORDS,
};
use crate::event_orders::Status;
use crate::function_facts::{ConstantAt, ConstantValue};
use metal2vulkan::metal::DataType;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlendFactor, MTLBlitCommandEncoder, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder,
    MTLCommandQueue, MTLCompareFunction, MTLComputeCommandEncoder, MTLCullMode,
    MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice, MTLEvent, MTLHeap,
    MTLHeapDescriptor, MTLLibrary, MTLLoadAction, MTLOrigin, MTLParallelRenderCommandEncoder,
    MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResource, MTLResourceOptions,
    MTLScissorRect, MTLSharedEvent, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage, MTLViewport,
};
use std::ptr::NonNull;
use std::sync::mpsc;

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Render = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type Encoder = Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>;
type Parallel = Retained<ProtocolObject<dyn MTLParallelRenderCommandEncoder>>;

/// The rectangle and the colour of `params`, drawn with `state`.
fn rectangle(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    state: &ProtocolObject<dyn MTLRenderPipelineState>,
    params: &Buffer,
) {
    encoder.setRenderPipelineState(state);
    // SAFETY: the vertex function reads 16 bytes at 0, the fragment function 16 at 16, of a buffer
    // of 32; the rectangle is six vertices.
    unsafe {
        encoder.setVertexBuffer_offset_atIndex(Some(params), 0, 0);
        encoder.setFragmentBuffer_offset_atIndex(Some(params), 16, 0);
        encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 6);
    }
}

/// Encodes one child and ends it.
fn encode_child(encoder: &Encoder, child: Child, state: &Render, params: Option<&Buffer>) {
    if child.left_half {
        let (width, height) = (SIDE as usize / 2, SIDE as usize);
        encoder.setViewport(MTLViewport {
            originX: 0.0,
            originY: 0.0,
            width: width as f64,
            height: height as f64,
            znear: 0.0,
            zfar: 1.0,
        });
        encoder.setScissorRect(MTLScissorRect {
            x: 0,
            y: 0,
            width,
            height,
        });
    }
    if let Some(params) = params {
        rectangle(encoder, state, params);
    }
    match child.culls {
        0 => {}
        1 => encoder.setCullMode(MTLCullMode::Front),
        _ => encoder.setCullMode(MTLCullMode::Back),
    }
    encoder.endEncoding();
}

/// One encoder that works on [`WORDS`] words, from `from` to `to`.
fn encode_words(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    state: &Compute,
    to: (&Buffer, usize),
    from: (&Buffer, usize),
    k: [u32; 2],
) -> Answer<()> {
    let encoder = compute_encoder(command_buffer)?;
    encoder.setComputePipelineState(state);
    words_dispatch(&encoder, to, from, k, WORDS);
    encoder.endEncoding();
    Ok(())
}

impl MetalSide {
    /// [`crate::case::Side::chain_probe`].
    pub(super) fn answer_chain_probe(
        &mut self,
        probe: ChainProbe,
        library: Handle,
    ) -> Answer<Facts> {
        autoreleasepool(|_| match probe {
            ChainProbe::ParallelChildren => self.parallel_children(library),
            ChainProbe::ParallelStores => self.parallel_stores(library),
            ChainProbe::ThreeQueues => self.three_queues(library),
            ChainProbe::SignalledTwice => self.signalled_twice(library),
            ChainProbe::ErrorBetween => self.error_between(library),
            ChainProbe::MadeAliasable => self.made_aliasable(library),
            ChainProbe::MadeOnThreads => self.made_on_threads(library),
        })
    }

    /// The pipeline of a rectangle and a colour that adds the source to the target taken by one
    /// minus the source's alpha, into `depth` where one is stated.
    fn adding_pipeline(&self, library: Handle, depth: MTLPixelFormat) -> Answer<Render> {
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&*self.function_of(library, "apr_rect")?));
        descriptor.setFragmentFunction(Some(&*self.function_of(library, "apr_colour")?));
        descriptor.setDepthAttachmentPixelFormat(depth);
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        colour.setBlendingEnabled(true);
        colour.setSourceRGBBlendFactor(MTLBlendFactor::One);
        colour.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        colour.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        colour.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        (self.device)
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|error| Failure::named("NewRenderPipelineState", error.to_string()))
    }

    /// A target of the probes' side.
    fn chain_target(&self, format: MTLPixelFormat, storage: MTLStorageMode) -> Answer<Texture> {
        // SAFETY: a width and a height Metal takes.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format,
                SIDE as usize,
                SIDE as usize,
                false,
            )
        };
        descriptor.setUsage(match storage {
            MTLStorageMode::Memoryless => MTLTextureUsage::RenderTarget,
            _ => MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead,
        });
        descriptor.setStorageMode(storage);
        (self.device.newTextureWithDescriptor(&descriptor))
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))
    }

    /// The texels of `target` as words, by a kernel behind what `command_buffer` holds, and the
    /// status it ended with.
    fn chain_texels(
        &self,
        library: Handle,
        command_buffer: &CommandBuffer,
        target: &Texture,
    ) -> Answer<(Status, Vec<u32>)> {
        let texels = self.state_named(library, "apr_texels")?;
        let out = self.shared_words(&[], WORDS)?;
        let encoder = compute_encoder(command_buffer)?;
        encoder.setComputePipelineState(&texels);
        // SAFETY: the kernel reads the 8x8 texture and writes a word a texel.
        unsafe {
            encoder.setTexture_atIndex(Some(target), 0);
            encoder.setBuffer_offset_atIndex(Some(&out), 0, 0);
        }
        let grid = size([SIDE, SIDE, 1]);
        encoder.dispatchThreads_threadsPerThreadgroup(grid, grid);
        encoder.endEncoding();
        Ok((run(command_buffer), words_of(&out, WORDS)))
    }

    /// A pass over `target`, cleared to nothing or loaded, whose store action is `store`.
    fn chain_pass(
        target: &Texture,
        load: MTLLoadAction,
        store: MTLStoreAction,
    ) -> Retained<MTLRenderPassDescriptor> {
        let pass = MTLRenderPassDescriptor::renderPassDescriptor();
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setTexture(Some(target));
        colour.setLoadAction(load);
        colour.setClearColor(MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        });
        colour.setStoreAction(store);
        pass
    }

    fn parallel(
        command_buffer: &CommandBuffer,
        pass: &MTLRenderPassDescriptor,
    ) -> Answer<Parallel> {
        (command_buffer.parallelRenderCommandEncoderWithDescriptor(pass))
            .ok_or_else(|| Failure::named("ParallelRenderCommandEncoder", "returned nil"))
    }

    fn child_of(parallel: &Parallel) -> Answer<Encoder> {
        (parallel.renderCommandEncoder())
            .ok_or_else(|| Failure::named("RenderCommandEncoder", "returned nil"))
    }

    /// [`ChainProbe::ParallelChildren`].
    fn parallel_children(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.adding_pipeline(library, MTLPixelFormat::Invalid)?;
        let mut facts = Facts::new();
        for order in ORDERS {
            let target = self.chain_target(MTLPixelFormat::RGBA8Unorm, MTLStorageMode::Private)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            let pass = Self::chain_pass(&target, MTLLoadAction::Clear, MTLStoreAction::Store);
            let parallel = Self::parallel(&command_buffer, &pass)?;
            let mut children = Vec::new();
            for child in CHILDREN {
                let params = match child.draws {
                    Some(drawn) => Some(self.shared_words(&drawn_words(drawn), 8)?),
                    None => None,
                };
                children.push((Self::child_of(&parallel)?, child, params));
            }
            let threads = order == "at-once";
            if order != "as-made" {
                children.reverse();
            }
            std::thread::scope(|scope| {
                for (encoder, child, params) in children {
                    let own = Handed((encoder, child, state.clone(), params));
                    let thread = scope.spawn(move || {
                        let (encoder, child, state, params) = own.take();
                        encode_child(&encoder, child, &state, params.as_ref());
                    });
                    if !threads {
                        let _ = thread.join();
                    }
                }
            });
            parallel.endEncoding();
            let (status, texels) = self.chain_texels(library, &command_buffer, &target)?;
            facts = drawn(facts, order, &status, &texels);
        }
        Ok(facts)
    }

    /// [`ChainProbe::ParallelStores`].
    fn parallel_stores(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.adding_pipeline(library, MTLPixelFormat::Depth32Float)?;
        let depths = |compare: MTLCompareFunction,
                      writes: bool|
         -> Answer<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
            let descriptor = MTLDepthStencilDescriptor::new();
            descriptor.setDepthCompareFunction(compare);
            descriptor.setDepthWriteEnabled(writes);
            (self.device.newDepthStencilStateWithDescriptor(&descriptor))
                .ok_or_else(|| Failure::named("NewDepthStencilState", "returned nil"))
        };
        let (writes, equal) = (
            depths(MTLCompareFunction::Always, true)?,
            depths(MTLCompareFunction::Equal, false)?,
        );
        let target = self.chain_target(MTLPixelFormat::RGBA8Unorm, MTLStorageMode::Private)?;
        let depth = self.chain_target(MTLPixelFormat::Depth32Float, MTLStorageMode::Private)?;
        let mut statuses = Vec::new();
        let first: CommandBuffer = command_buffer_of(&queue)?;
        let pass = Self::chain_pass(&target, MTLLoadAction::Clear, MTLStoreAction::Unknown);
        let held = pass.depthAttachment();
        held.setTexture(Some(&depth));
        held.setLoadAction(MTLLoadAction::Clear);
        held.setClearDepth(1.0);
        held.setStoreAction(MTLStoreAction::Unknown);
        let parallel = Self::parallel(&first, &pass)?;
        for drawn in STORED {
            let params = self.shared_words(&drawn_words(drawn), 8)?;
            let child = Self::child_of(&parallel)?;
            child.setDepthStencilState(Some(&writes));
            rectangle(&child, &state, &params);
            child.endEncoding();
        }
        // SAFETY: attachment 0 is the pass's.
        unsafe { parallel.setColorStoreAction_atIndex(MTLStoreAction::Store, 0) };
        parallel.setDepthStoreAction(MTLStoreAction::Store);
        parallel.endEncoding();
        statuses.push(run(&first));
        let second: CommandBuffer = command_buffer_of(&queue)?;
        let pass = Self::chain_pass(&target, MTLLoadAction::Load, MTLStoreAction::Store);
        let held = pass.depthAttachment();
        held.setTexture(Some(&depth));
        held.setLoadAction(MTLLoadAction::Load);
        held.setStoreAction(MTLStoreAction::DontCare);
        let encoder: Encoder = (second.renderCommandEncoderWithDescriptor(&pass))
            .ok_or_else(|| Failure::named("RenderCommandEncoder", "returned nil"))?;
        encoder.setDepthStencilState(Some(&equal));
        // The left half alone: the other child's rectangle keeps its colour.
        encoder.setScissorRect(MTLScissorRect {
            x: 0,
            y: 0,
            width: SIDE as usize / 2,
            height: SIDE as usize / 2,
        });
        let params = self.shared_words(&drawn_words(OVER_THEM), 8)?;
        rectangle(&encoder, &state, &params);
        encoder.endEncoding();
        let (status, texels) = self.chain_texels(library, &second, &target)?;
        let facts = Facts::new().value("children/status", statuses[0].value());
        Ok(drawn(facts, "loaded", &status, &texels))
    }

    /// [`ChainProbe::ThreeQueues`].
    fn three_queues(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "apr_words")?;
        let plain =
            (self.device.newEvent()).ok_or_else(|| Failure::named("NewEvent", "returned nil"))?;
        let shared = (self.device.newSharedEvent())
            .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))?;
        let events: [(&str, &ProtocolObject<dyn MTLEvent>); 2] = [
            ("event", &plain),
            ("shared-event", ProtocolObject::from_ref(&*shared)),
        ];
        let mut facts = Facts::new();
        for (name, event) in events {
            let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
            let mut made = Vec::new();
            for queue in 0..QUEUES {
                let of = new_queue(&self.device)?;
                for turn in 0..TURNS {
                    let command_buffer: CommandBuffer = command_buffer_of(&of)?;
                    let place = (QUEUES * turn + queue) as u64;
                    if place > 0 {
                        command_buffer.encodeWaitForEvent_value(event, place);
                    }
                    let whole = (&words, 0);
                    encode_words(
                        &command_buffer,
                        &state,
                        whole,
                        whole,
                        handed_on(turn, queue),
                    )?;
                    command_buffer.encodeSignalEvent_value(event, place + 1);
                    let done = completion_channel(&command_buffer);
                    made.push((queue, done, command_buffer));
                }
            }
            // The last queue's first, each queue's in its turns' order.
            for queue in (0..QUEUES).rev() {
                for (_, _, command_buffer) in made.iter().filter(|(of, ..)| *of == queue) {
                    command_buffer.commit();
                }
            }
            for (at, (_, done, command_buffer)) in made.iter().enumerate() {
                let status = settled(done, command_buffer);
                facts = facts.value(format!("{name}/{at}/status"), status.value());
            }
            facts = facts.words(format!("{name}/words"), &words_of(&words, WORDS));
        }
        Ok(facts)
    }

    /// [`ChainProbe::SignalledTwice`].
    fn signalled_twice(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let words = self.shared_words(&[], REGIONS.len() * WORDS)?;
        let shared = (self.device.newSharedEvent())
            .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))?;
        let event: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*shared);
        let region = |at: usize| (&words, 4 * WORDS * at);
        let mut waiting = Vec::new();
        for (at, (value, from)) in WAITED.into_iter().enumerate() {
            let command_buffer: CommandBuffer = command_buffer_of(&*new_queue(&self.device)?)?;
            command_buffer.encodeWaitForEvent_value(event, value);
            let k = REGIONS[2 + at];
            encode_words(&command_buffer, &state, region(2 + at), region(from), k)?;
            let done = completion_channel(&command_buffer);
            command_buffer.commit();
            waiting.push((done, command_buffer));
        }
        let signals: CommandBuffer = command_buffer_of(&*new_queue(&self.device)?)?;
        for (at, &k) in REGIONS[..2].iter().enumerate() {
            encode_words(&signals, &state, region(at), (&given, 0), k)?;
            signals.encodeSignalEvent_value(event, at as u64 + 1);
        }
        let raised = shared.clone();
        let block =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                raised.setSignaledValue(SET_BY_THE_HANDLER);
            });
        // SAFETY: Metal copies the block as it takes it.
        unsafe { signals.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };
        let status = run(&signals);
        let mut facts = Facts::new().value("signals/status", status.value());
        for (at, (done, command_buffer)) in waiting.iter().enumerate() {
            let status = settled(done, command_buffer);
            facts = facts.value(format!("waits/{at}/status"), status.value());
        }
        // Nothing stays held where the handler was not called.
        shared.setSignaledValue(SET_BY_THE_HANDLER);
        Ok(facts.words("words", &words_of(&words, REGIONS.len() * WORDS)))
    }

    /// [`ChainProbe::ErrorBetween`].
    fn error_between(&self, library: Handle) -> Answer<Facts> {
        let (queue, other) = (new_queue(&self.device)?, new_queue(&self.device)?);
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let words = self.shared_words(&[], AROUND.len() * WORDS)?;
        let rgba8 = MTLPixelFormat::RGBA8Unorm;
        let memoryless = self.chain_target(rgba8, MTLStorageMode::Memoryless)?;
        let kept = self.chain_target(rgba8, MTLStorageMode::Private)?;
        let region = |at: usize| (&words, 4 * WORDS * at);
        let (sender, called) = mpsc::channel::<u64>();
        let mut facts = Facts::new();
        for at in 0..ENDED {
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            match at {
                1 => {
                    encode_words(&command_buffer, &state, region(3), (&given, 0), AROUND[3])?;
                    let blit = blit_encoder(&command_buffer)?;
                    let origin = MTLOrigin { x: 0, y: 0, z: 0 };
                    // SAFETY: the region is the whole of both textures; Metal answers the
                    // memoryless one with the command buffer's error.
                    unsafe {
                        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                            &memoryless, 0, 0, origin, size([SIDE, SIDE, 1]), &kept, 0, 0, origin,
                        );
                    }
                    blit.endEncoding();
                }
                at => {
                    let k = AROUND[at / 2];
                    encode_words(&command_buffer, &state, region(at / 2), (&given, 0), k)?;
                }
            }
            let sender = sender.clone();
            let block =
                block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                    let _ = sender.send(at as u64);
                });
            // SAFETY: Metal copies the block as it takes it.
            unsafe { command_buffer.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };
            let done = completion_channel(&command_buffer);
            command_buffer.commit();
            if at == 1 {
                let beside: CommandBuffer = command_buffer_of(&other)?;
                encode_words(&beside, &state, region(2), (&given, 0), AROUND[2])?;
                let ended = completion_channel(&beside);
                beside.commit();
                facts = facts.value("other-queue/status", settled(&ended, &beside).value());
            }
            facts = facts
                .value(
                    format!("{at}/status"),
                    settled(&done, &command_buffer).value(),
                )
                .truth(format!("{at}/error"), command_buffer.error().is_some());
        }
        for place in 0..ENDED {
            let handler = called.recv_timeout(BOUND).ok();
            facts = facts.truth(
                format!("handlers/{place}/in-order"),
                handler == Some(place as u64),
            );
        }
        Ok(facts.words("words", &words_of(&words, AROUND.len() * WORDS)))
    }

    /// [`ChainProbe::MadeAliasable`].
    fn made_aliasable(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let options = MTLResourceOptions::StorageModePrivate;
        let bytes = PLACED_BYTES as usize;
        let needs = (self.device).heapBufferSizeAndAlignWithLength_options(bytes, options);
        let descriptor = MTLHeapDescriptor::new();
        descriptor.setStorageMode(MTLStorageMode::Private);
        // Room for one buffer and no second.
        descriptor.setSize(needs.size + needs.size / 2);
        let heap = (self.device.newHeapWithDescriptor(&descriptor))
            .ok_or_else(|| Failure::named("NewHeap", "returned nil"))?;
        let make = || heap.newBufferWithLength_options(bytes, options);
        let mut facts = Facts::new();
        let first = make().ok_or_else(|| Failure::named("NewHeapBuffer", "returned nil"))?;
        facts = facts
            .truth("second-beside-the-first/made", make().is_some())
            .truth("first/aliasable-as-made", first.isAliasable());
        let used = |facts: Facts, buffer: &Buffer, name: &str, k: [u32; 2]| -> Answer<Facts> {
            let out = self.shared_words(&[], WORDS)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            encode_words(&command_buffer, &state, (buffer, 0), (&given, 0), k)?;
            let status = run(&command_buffer);
            let copies: CommandBuffer = command_buffer_of(&queue)?;
            encode_words(&copies, &state, (&out, 0), (buffer, 0), [1, 0])?;
            Ok(facts
                .value(format!("{name}/written/status"), status.value())
                .value(format!("{name}/read/status"), run(&copies).value())
                .words(format!("{name}/words"), &words_of(&out, WORDS)))
        };
        facts = used(facts, &first, "first", PLACED[0])?;
        // SAFETY: the command buffers that use `first` have completed, and nothing reads it below.
        unsafe { first.makeAliasable() };
        facts = facts.truth("first/aliasable-once-made-so", first.isAliasable());
        let second = make();
        facts = facts.truth("second-in-its-place/made", second.is_some());
        if let Some(second) = second {
            facts = used(facts, &second, "second", PLACED[1])?;
        }
        Ok(facts)
    }

    /// [`ChainProbe::MadeOnThreads`].
    fn made_on_threads(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let library = self.held_library(library)?;
        let made = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..THREADS)
                .map(|thread| {
                    let own = Handed((self.device.clone(), queue.clone(), library.clone()));
                    scope.spawn(move || {
                        let (device, queue, library) = own.take();
                        let added = [ConstantValue {
                            at: ConstantAt::Index(0),
                            data_type: DataType::UInt,
                            bytes: constant(thread).to_le_bytes().to_vec(),
                        }];
                        let name = NSString::from_str("apr_constant");
                        let function = library
                            .newFunctionWithName_constantValues_error(
                                &name,
                                &constant_values(&added),
                            )
                            .ok()?;
                        let state = device
                            .newComputePipelineStateWithFunction_error(&function)
                            .ok()?;
                        let shared = MTLResourceOptions::StorageModeShared;
                        let given = device.newBufferWithLength_options(4 * WORDS, shared)?;
                        let out = device.newBufferWithLength_options(4 * WORDS, shared)?;
                        super::api_probes::write_words(&given, 0, &ramp(thread as u32, WORDS));
                        let command_buffer = queue.commandBuffer()?;
                        let encoder = command_buffer.computeCommandEncoder()?;
                        encoder.setComputePipelineState(&state);
                        // SAFETY: the kernel reads and writes a word a thread of two buffers of
                        // `WORDS`.
                        unsafe {
                            encoder.setBuffer_offset_atIndex(Some(&out), 0, 0);
                            encoder.setBuffer_offset_atIndex(Some(&given), 0, 1);
                        }
                        let threads = size([WORDS as u32, 1, 1]);
                        encoder.dispatchThreads_threadsPerThreadgroup(threads, size([8, 1, 1]));
                        encoder.endEncoding();
                        let status = run(&command_buffer);
                        Some((status, words_of(&out, WORDS)))
                    })
                })
                .collect();
            (threads.into_iter())
                .map(|thread| thread.join().ok().flatten())
                .collect::<Vec<_>>()
        });
        let mut facts = Facts::new();
        for (thread, made) in made.into_iter().enumerate() {
            facts = facts.truth(format!("{thread}/made"), made.is_some());
            if let Some((status, words)) = made {
                facts = facts
                    .value(format!("{thread}/status"), status.value())
                    .words(format!("{thread}/words"), &words);
            }
        }
        Ok(facts)
    }
}
