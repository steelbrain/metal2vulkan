//! Metal's side of [`crate::case::Side::api_probe`] ([`crate::api_probes`]).

use super::consumers_values::members;
use super::{
    blit_encoder, command_buffer_of, completion_channel, compute_encoder, constant_values,
    file_url, metal_binding, metal_pointer, metal_struct, new_queue, our_access, our_data_type,
    our_texture_type, settled, shared_bytes, size, xcrun, Made, MetalSide,
};
use crate::api_probes::{
    chain_words, listened, ramp, ApiProbe, Encoders, Facts, ADDED, ASKED_OF_THE_GPU, ASKED_REACHED,
    ASKED_TOGETHER, BOUND, CHANGED, DRAWING, FRAMES, GPU_SIGNALS, HELD_AT, HOST_SETS, KERNEL,
    MANAGED_BYTES, NESTED, NESTED_BUFFER, NEVER_REACHED, QUEUE_MAX, RELEASES, SAMPLE_COUNTS,
    SETTLING, SIDE, STEPS, TEXEL_WORDS, WORDS,
};
use crate::case::{Answer, Failure, Handle};
use crate::event_orders::Status;
use crate::function_bindings::{BindingFacts, BufferFacts, TextureFacts, ThreadgroupFacts, DEPTH};
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::transcript::Value;
use metal2vulkan::metal::{BindingType, DataType};
use objc2::rc::Retained;
use objc2::runtime::{NSObject, ProtocolObject};
use objc2::{extern_class, msg_send};
use objc2_foundation::{NSArray, NSError, NSRange, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBinding, MTLBindingAccess, MTLBindingType, MTLBlitCommandEncoder,
    MTLBuffer, MTLBufferBinding, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder,
    MTLCommandQueue, MTLCommandQueueDescriptor, MTLComputeCommandEncoder, MTLComputePassDescriptor,
    MTLComputePipelineReflection, MTLComputePipelineState, MTLCopyAllDevices, MTLDataType,
    MTLDevice, MTLDispatchType, MTLFence, MTLFunction, MTLFunctionDescriptor,
    MTLFunctionReflection, MTLHazardTrackingMode, MTLLibrary, MTLLoadAction, MTLPipelineOption,
    MTLPixelFormat, MTLPointerType, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineReflection,
    MTLRenderPipelineState, MTLRenderStages, MTLResourceOptions, MTLSharedEvent,
    MTLSharedEventListener, MTLStages, MTLStorageMode, MTLStoreAction, MTLStructType, MTLTexture,
    MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};
use std::ptr::NonNull;
use std::sync::mpsc;

extern_class!(
    /// `MTLArgument`, which `MTLBinding` replaced: this side's own declaration, whose properties
    /// are read by selector, as `objc2-metal` marks its own deprecated.
    #[unsafe(super(NSObject))]
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct MTLArgument;
);

pub(super) type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(super) type Compute = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub(super) type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// A block a shared event calls with itself and a value.
type ListenerBlock = block2::RcBlock<dyn Fn(NonNull<ProtocolObject<dyn MTLSharedEvent>>, u64)>;

/// A block a function's asynchronous creation calls.
type FunctionBlock = block2::RcBlock<dyn Fn(*mut ProtocolObject<dyn MTLFunction>, *mut NSError)>;

/// The storage of a chain's own resources: Private, and tracked by nothing but its fences or
/// barriers.
fn untracked() -> MTLResourceOptions {
    MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeUntracked
}

/// The steps of a chain, in order.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChainStep {
    Write,
    Draw,
    Read,
    Copy,
}

/// The stages each step waits for and works in.
fn stages(step: ChainStep) -> Option<(MTLStages, MTLStages)> {
    match step {
        ChainStep::Write => None,
        ChainStep::Draw => Some((MTLStages::Dispatch, MTLStages::Vertex | MTLStages::Fragment)),
        ChainStep::Read => Some((MTLStages::Fragment, MTLStages::Dispatch)),
        ChainStep::Copy => Some((MTLStages::Dispatch, MTLStages::Blit)),
    }
}

/// `MTLArgumentType`'s and `MTLBindingType`'s one list of ordinals, as the vocabulary's.
fn argument_type(raw: usize) -> Answer<BindingType> {
    BindingType::try_from(raw as u32)
        .map_err(|_| Failure::named("UnknownArgumentType", format!("MTLArgumentType({raw})")))
}

/// Every property of one `MTLArgument`, in the vocabulary [`metal_binding`] answers a binding in.
/// An argument has no `isArgument`: it is one.
fn argument_facts(argument: &MTLArgument) -> Answer<BindingFacts> {
    // SAFETY: each selector is a property `MTLArgument.h` declares on the class, answered in the
    // type the header gives it, and the ones of one kind of argument are read off that kind alone.
    unsafe {
        let name: Retained<NSString> = msg_send![argument, name];
        let kind: usize = msg_send![argument, type];
        let access: MTLBindingAccess = msg_send![argument, access];
        let index: usize = msg_send![argument, index];
        let used: bool = msg_send![argument, isActive];
        let mut facts = BindingFacts {
            name: name.to_string(),
            binding_type: argument_type(kind)?,
            access: our_access(access.0)?,
            index: index as u32,
            used,
            argument: true,
            buffer: None,
            threadgroup: None,
            texture: None,
            payload: None,
        };
        if kind == MTLBindingType::Buffer.0 as usize {
            let alignment: usize = msg_send![argument, bufferAlignment];
            let data_size: usize = msg_send![argument, bufferDataSize];
            let data_type: MTLDataType = msg_send![argument, bufferDataType];
            let struct_type: Option<Retained<MTLStructType>> =
                msg_send![argument, bufferStructType];
            let pointer_type: Option<Retained<MTLPointerType>> =
                msg_send![argument, bufferPointerType];
            facts.buffer = Some(BufferFacts {
                alignment: alignment as u64,
                data_size: data_size as u64,
                data_type: our_data_type(data_type.0)?,
                struct_type: (struct_type.as_deref())
                    .map(|held| metal_struct(held, DEPTH))
                    .transpose()?,
                pointer_type: (pointer_type.as_deref())
                    .map(|held| metal_pointer(held, DEPTH))
                    .transpose()?,
            });
        }
        if kind == MTLBindingType::ThreadgroupMemory.0 as usize {
            let alignment: usize = msg_send![argument, threadgroupMemoryAlignment];
            let data_size: usize = msg_send![argument, threadgroupMemoryDataSize];
            facts.threadgroup = Some(ThreadgroupFacts {
                alignment: alignment as u64,
                data_size: data_size as u64,
            });
        }
        if kind == MTLBindingType::Texture.0 as usize {
            let texture_type: MTLTextureType = msg_send![argument, textureType];
            let data_type: MTLDataType = msg_send![argument, textureDataType];
            let depth: bool = msg_send![argument, isDepthTexture];
            let array_length: usize = msg_send![argument, arrayLength];
            facts.texture = Some(TextureFacts {
                texture_type: our_texture_type(texture_type.0)?,
                data_type: our_data_type(data_type.0)?,
                depth,
                array_length: array_length as u32,
            });
        }
        Ok(facts)
    }
}

/// A list of arguments, a nil one as empty.
fn all_arguments(list: Option<&NSArray<MTLArgument>>) -> Answer<Vec<BindingFacts>> {
    let mut facts = Vec::new();
    for argument in list.into_iter().flatten() {
        facts.push(argument_facts(&argument)?);
    }
    Ok(facts)
}

/// One `apr_words` dispatch over `threads` threads: `to[i] = from[i] * k[0] + k[1]`.
pub(super) fn words_dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    (to, to_at): (&Buffer, usize),
    (from, from_at): (&Buffer, usize),
    k: [u32; 2],
    threads: usize,
) {
    let k: Vec<u8> = k.iter().flat_map(|word| word.to_le_bytes()).collect();
    // SAFETY: the kernel's pipeline is set; each buffer holds `threads` words from its offset, and
    // the constant's eight bytes are copied by the call.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(to), to_at, 0);
        encoder.setBuffer_offset_atIndex(Some(from), from_at, 1);
        encoder.setBytes_length_atIndex(NonNull::from(&k[..]).cast(), k.len(), 2);
    }
    encoder.dispatchThreads_threadsPerThreadgroup(
        size([threads as u32, 1, 1]),
        size([threads.min(8) as u32, 1, 1]),
    );
}

/// The command buffer a step of a chain goes into, and what orders it.
struct Ordered<'a> {
    command_buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
    /// The fence the step's encoder waits for, and the one it updates.
    wait: Option<&'a ProtocolObject<dyn MTLFence>>,
    update: Option<&'a ProtocolObject<dyn MTLFence>>,
    /// The stages of the queue's earlier work it waits for, and its own that wait.
    barrier: Option<(MTLStages, MTLStages)>,
}

/// A chain's compute step: `dispatch` with `state` set.
fn encode_compute(
    ordered: &Ordered<'_>,
    state: &ProtocolObject<dyn MTLComputePipelineState>,
    dispatch: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
) -> Answer<()> {
    let encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> =
        compute_encoder(ordered.command_buffer)?;
    if let Some(fence) = ordered.wait {
        encoder.waitForFence(fence);
    }
    if let Some((after, before)) = ordered.barrier {
        encoder.barrierAfterQueueStages_beforeStages(after, before);
    }
    encoder.setComputePipelineState(state);
    dispatch(&encoder);
    if let Some(fence) = ordered.update {
        encoder.updateFence(fence);
    }
    encoder.endEncoding();
    Ok(())
}

/// A chain's pass: the rectangle and the colour `params` holds, over a cleared `target`.
fn encode_draw(
    ordered: &Ordered<'_>,
    state: &ProtocolObject<dyn MTLRenderPipelineState>,
    target: &ProtocolObject<dyn MTLTexture>,
    params: &Buffer,
) -> Answer<()> {
    let pass = MTLRenderPassDescriptor::renderPassDescriptor();
    // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
    let colour = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    colour.setTexture(Some(target));
    colour.setLoadAction(MTLLoadAction::Clear);
    colour.setClearColor(MTLClearColor {
        red: 0.0,
        green: 0.0,
        blue: 0.0,
        alpha: 0.0,
    });
    colour.setStoreAction(MTLStoreAction::Store);
    let encoder: Retained<ProtocolObject<dyn MTLRenderCommandEncoder>> = (ordered.command_buffer)
        .renderCommandEncoderWithDescriptor(&pass)
        .ok_or_else(|| Failure::named("RenderCommandEncoder", "returned nil"))?;
    if let Some(fence) = ordered.wait {
        encoder.waitForFence_beforeStages(fence, MTLRenderStages::Vertex);
    }
    if let Some((after, before)) = ordered.barrier {
        encoder.barrierAfterQueueStages_beforeStages(after, before);
    }
    encoder.setRenderPipelineState(state);
    // SAFETY: the vertex function reads 16 bytes at 0, the fragment function 16 at 16, of a buffer
    // of 32; the rectangle is six vertices.
    unsafe {
        encoder.setVertexBuffer_offset_atIndex(Some(params), 0, 0);
        encoder.setFragmentBuffer_offset_atIndex(Some(params), 16, 0);
        encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 6);
    }
    if let Some(fence) = ordered.update {
        encoder.updateFence_afterStages(fence, MTLRenderStages::Fragment);
    }
    encoder.endEncoding();
    Ok(())
}

/// A chain's blit: a word a texel from `read` to `out`.
fn encode_copy(ordered: &Ordered<'_>, read: &Buffer, out: &Buffer) -> Answer<()> {
    let encoder: Retained<ProtocolObject<dyn MTLBlitCommandEncoder>> =
        blit_encoder(ordered.command_buffer)?;
    if let Some(fence) = ordered.wait {
        encoder.waitForFence(fence);
    }
    if let Some((after, before)) = ordered.barrier {
        encoder.barrierAfterQueueStages_beforeStages(after, before);
    }
    // SAFETY: both buffers hold a word a texel.
    unsafe {
        encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            read,
            0,
            out,
            0,
            4 * TEXEL_WORDS,
        );
    }
    encoder.endEncoding();
    Ok(())
}

/// The bytes of a Shared buffer as words.
pub(super) fn words_of(buffer: &Buffer, words: usize) -> Vec<u32> {
    let bytes = shared_bytes(buffer, 4 * words as u64);
    (bytes.as_chunks::<4>().0.iter())
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// Write `words` into a buffer the host reaches and no command uses, from `at` bytes.
pub(super) fn write_words(buffer: &Buffer, at: usize, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    write_bytes(buffer, at, &bytes);
}

/// The same, as bytes.
pub(super) fn write_bytes(buffer: &Buffer, at: usize, bytes: &[u8]) {
    let to = buffer.contents().as_ptr().cast::<u8>();
    // SAFETY: the probe made the buffer to hold these bytes from `at`.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to.add(at), bytes.len()) };
}

/// Commit `command_buffer` and answer the status it ends with.
pub(super) fn run(command_buffer: &ProtocolObject<dyn MTLCommandBuffer>) -> Status {
    let done = completion_channel(command_buffer);
    command_buffer.commit();
    settled(&done, command_buffer)
}

impl MetalSide {
    /// [`crate::case::Side::api_probe`].
    pub(super) fn answer_probe(&mut self, probe: ApiProbe, library: Handle) -> Answer<Facts> {
        objc2::rc::autoreleasepool(|_| match probe {
            ApiProbe::Fences(encoders) => self.encoder_chain(library, encoders, true),
            ApiProbe::StageBarriers(encoders) => self.encoder_chain(library, encoders, false),
            ApiProbe::ComputePasses => self.compute_passes(library),
            ApiProbe::QueueForms => self.queue_forms(library),
            ApiProbe::Listeners => self.listeners(),
            ApiProbe::Arguments => self.arguments(library),
            ApiProbe::LibraryReflection => self.library_reflection(library),
            ApiProbe::ExecutionWidth => self.execution_width(library),
            ApiProbe::DeviceQueries => Ok(self.queries()),
            ApiProbe::DeviceAndTypes => self.device_and_types(library),
            ApiProbe::FunctionHandlers => self.function_handlers(library),
            ApiProbe::HandlerCommits => self.handler_commits(library),
            ApiProbe::ModifiedRanges => self.modified_ranges(library),
            ApiProbe::HandlerReleases => self.handler_releases(library),
        })
    }

    /// The compute pipeline of a function.
    fn state_of(&self, function: &ProtocolObject<dyn MTLFunction>) -> Answer<Compute> {
        (self.device)
            .newComputePipelineStateWithFunction_error(function)
            .map_err(|error| Failure::named("NewComputePipelineState", error.to_string()))
    }

    /// The compute pipeline of the library's `entry`.
    pub(super) fn state_named(&self, library: Handle, entry: &str) -> Answer<Compute> {
        self.state_of(&*self.function_of(library, entry)?)
    }

    /// A Shared buffer of `count` words, `words` at its start.
    pub(super) fn shared_words(&self, words: &[u32], count: usize) -> Answer<Buffer> {
        let buffer = self.probe_buffer(4 * count as u64, MTLResourceOptions::StorageModeShared)?;
        write_words(&buffer, 0, words);
        Ok(buffer)
    }

    /// The chain of [`ApiProbe::Fences`] and [`ApiProbe::StageBarriers`].
    fn encoder_chain(&self, library: Handle, encoders: Encoders, by_fence: bool) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let words = self.state_named(library, "apr_words")?;
        let texels = self.state_named(library, "apr_texels")?;
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&*self.function_of(library, "apr_rect")?));
        descriptor.setFragmentFunction(Some(&*self.function_of(library, "apr_colour")?));
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        let drawing = (self.device)
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|error| Failure::named("NewRenderPipelineState", error.to_string()))?;
        let params = self.probe_buffer(32, untracked())?;
        let read = self.probe_buffer(4 * TEXEL_WORDS as u64, untracked())?;
        // SAFETY: a width and a height Metal takes.
        let target = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA8Unorm,
                SIDE as usize,
                SIDE as usize,
                false,
            )
        };
        target.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        target.setStorageMode(MTLStorageMode::Private);
        target.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        let target = (self.device)
            .newTextureWithDescriptor(&target)
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))?;
        let mut fences: Vec<Retained<ProtocolObject<dyn MTLFence>>> = Vec::new();
        for _ in 0..3 {
            fences.push(
                (self.device.newFence())
                    .ok_or_else(|| Failure::named("NewFence", "returned nil"))?,
            );
        }
        let mut facts = Facts::new();
        for frame in 0..FRAMES {
            let given = self.shared_words(&chain_words(frame), 8)?;
            let out = self.shared_words(&[], TEXEL_WORDS)?;
            let mut made: Vec<CommandBuffer> = vec![command_buffer_of(&queue)?];
            for (at, step) in [
                ChainStep::Write,
                ChainStep::Draw,
                ChainStep::Read,
                ChainStep::Copy,
            ]
            .into_iter()
            .enumerate()
            {
                if at > 0 && encoders == Encoders::OfTheirOwn {
                    made.push(command_buffer_of(&queue)?);
                }
                let ordered = Ordered {
                    command_buffer: made.last().expect("one was made above"),
                    wait: (at > 0 && by_fence).then(|| &*fences[at - 1]),
                    barrier: stages(step).filter(|_| !by_fence),
                    update: (by_fence && at < fences.len()).then(|| &*fences[at]),
                };
                match step {
                    ChainStep::Write => encode_compute(&ordered, &words, |encoder| {
                        words_dispatch(encoder, (&params, 0), (&given, 0), [1, 0], 8);
                    })?,
                    ChainStep::Draw => encode_draw(&ordered, &drawing, &target, &params)?,
                    ChainStep::Read => encode_compute(&ordered, &texels, |encoder| {
                        // SAFETY: the kernel reads the target's texels and writes a word for each
                        // into a buffer of that many.
                        unsafe {
                            encoder.setTexture_atIndex(Some(&target), 0);
                            encoder.setBuffer_offset_atIndex(Some(&read), 0, 0);
                        }
                        let side = size([SIDE, SIDE, 1]);
                        encoder.dispatchThreads_threadsPerThreadgroup(side, side);
                    })?,
                    ChainStep::Copy => encode_copy(&ordered, &read, &out)?,
                }
            }
            let (last, ahead) = made.split_last().expect("one was made above");
            for command_buffer in ahead {
                command_buffer.commit();
            }
            facts = facts
                .value(format!("frame/{frame}/status"), run(last).value())
                .words(
                    format!("frame/{frame}/texels"),
                    &words_of(&out, TEXEL_WORDS),
                );
        }
        Ok(facts)
    }

    /// [`ApiProbe::ComputePasses`].
    fn compute_passes(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let mut facts = Facts::new();
        for (name, asked) in [
            ("as-made", None),
            ("serial", Some(MTLDispatchType::Serial)),
            ("concurrent", Some(MTLDispatchType::Concurrent)),
        ] {
            let descriptor: Retained<MTLComputePassDescriptor> =
                MTLComputePassDescriptor::computePassDescriptor();
            if let Some(asked) = asked {
                descriptor.setDispatchType(asked);
            }
            let dispatch_type = descriptor.dispatchType();
            let between: [Buffer; 2] = [
                self.probe_buffer(4 * WORDS as u64, MTLResourceOptions::StorageModePrivate)?,
                self.probe_buffer(4 * WORDS as u64, MTLResourceOptions::StorageModePrivate)?,
            ];
            let out = self.shared_words(&[], WORDS)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            let encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> = command_buffer
                .computeCommandEncoderWithDescriptor(&descriptor)
                .ok_or_else(|| Failure::named("ComputeCommandEncoder", "returned nil"))?;
            encoder.setComputePipelineState(&state);
            let along = [&given, &between[0], &between[1], &out];
            for (at, k) in STEPS.into_iter().enumerate() {
                if at > 0 && dispatch_type == MTLDispatchType::Concurrent {
                    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                }
                words_dispatch(&encoder, (along[at + 1], 0), (along[at], 0), k, WORDS);
            }
            encoder.endEncoding();
            let word = match dispatch_type {
                MTLDispatchType::Serial => "Serial",
                MTLDispatchType::Concurrent => "Concurrent",
                _ => "Unknown",
            };
            facts = facts
                .value(format!("{name}/dispatch-type"), Value::unit_variant(word))
                .value(format!("{name}/status"), run(&command_buffer).value())
                .words(format!("{name}/words"), &words_of(&out, WORDS));
        }
        Ok(facts)
    }

    /// [`ApiProbe::QueueForms`].
    fn queue_forms(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "apr_words")?;
        let descriptor: Retained<MTLCommandQueueDescriptor> = MTLCommandQueueDescriptor::new();
        let as_made = descriptor.maxCommandBufferCount();
        // SAFETY: a count above 0, which is all Metal asks of it.
        unsafe { descriptor.setMaxCommandBufferCount(QUEUE_MAX as usize) };
        let queue = (self.device)
            .newCommandQueueWithDescriptor(&descriptor)
            .ok_or_else(|| Failure::named("NewCommandQueue", "returned nil"))?;
        let other = new_queue(&self.device)?;
        let limited = queue.clone();
        let slots = crate::queue_slots::probe(
            QUEUE_MAX + 2,
            move || {
                objc2::rc::autoreleasepool(|_| {
                    (limited.commandBuffer())
                        .map(Made)
                        .ok_or_else(|| Failure::named("CommandBuffer", "returned nil"))
                })
            },
            || objc2::rc::autoreleasepool(|_| other.commandBuffer().is_some()),
        )?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let out = self.shared_words(&[], WORDS)?;
        let half = WORDS / 2;
        objc2::rc::autoreleasepool(|_| -> Answer<()> {
            let dropped: CommandBuffer = command_buffer_of(&queue)?;
            let encoder = compute_encoder(&dropped)?;
            encoder.setComputePipelineState(&state);
            words_dispatch(&encoder, (&out, 0), (&given, 0), [1, 0], half);
            encoder.endEncoding();
            Ok(())
        })?;
        let unretained: CommandBuffer = (queue.commandBufferWithUnretainedReferences())
            .ok_or_else(|| Failure::named("CommandBuffer", "returned nil"))?;
        let encoder = compute_encoder(&unretained)?;
        encoder.setComputePipelineState(&state);
        let second = 4 * half;
        words_dispatch(&encoder, (&out, second), (&given, second), [2, 1], half);
        encoder.endEncoding();
        let status = run(&unretained);
        Ok(Facts::new()
            .count("max-as-made", as_made as u64)
            .count("max-as-set", descriptor.maxCommandBufferCount() as u64)
            .with(slots.node("made-for-two"))
            .value("unretained/status", status.value())
            .words("words", &words_of(&out, WORDS)))
    }

    /// [`ApiProbe::Listeners`].
    fn listeners(&self) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let event: Retained<ProtocolObject<dyn MTLSharedEvent>> = (self.device.newSharedEvent())
            .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))?;
        event.setSignaledValue(HELD_AT);
        let listener = MTLSharedEventListener::new();
        let (sender, handed) = mpsc::channel::<(usize, u64)>();
        let mut blocks: Vec<ListenerBlock> = Vec::new();
        let mut listen = |asked: u64| {
            let (at, sender) = (blocks.len(), sender.clone());
            let block: ListenerBlock = block2::RcBlock::new(
                move |_: NonNull<ProtocolObject<dyn MTLSharedEvent>>, value: u64| {
                    let _ = sender.send((at, value));
                },
            );
            // SAFETY: the block lives in `blocks` until the probe has heard every one it waits
            // for, and Metal keeps its own copy.
            unsafe {
                event.notifyListener_atValue_block(
                    &listener,
                    asked,
                    block2::RcBlock::as_ptr(&block),
                );
            }
            blocks.push(block);
        };
        listen(ASKED_REACHED);
        let reached = handed.recv_timeout(BOUND).ok();
        listen(ASKED_OF_THE_GPU);
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        command_buffer.encodeSignalEvent_value(ProtocolObject::from_ref(&*event), GPU_SIGNALS);
        let status = run(&command_buffer);
        let of_the_gpu = handed.recv_timeout(BOUND).ok();
        for asked in ASKED_TOGETHER {
            listen(asked);
        }
        listen(NEVER_REACHED);
        event.setSignaledValue(HOST_SETS);
        let mut together: Vec<Option<(usize, u64)>> = (ASKED_TOGETHER.iter())
            .map(|_| handed.recv_timeout(BOUND).ok())
            .collect();
        together.sort_unstable();
        let after = handed.recv_timeout(SETTLING).is_ok();
        Ok(listened(
            [reached, of_the_gpu],
            status,
            &together,
            after,
            event.signaledValue(),
        ))
    }

    /// [`ApiProbe::Arguments`].
    fn arguments(&self, library: Handle) -> Answer<Facts> {
        let kernel = self.function_of(library, KERNEL)?;
        let mut reflection = None;
        // SAFETY: the function is of this device's library, and `reflection` is this call's own
        // out-parameter.
        let state = unsafe {
            (self.device).newComputePipelineStateWithFunction_options_reflection_error(
                &kernel,
                MTLPipelineOption::BindingInfo,
                Some(&mut reflection),
            )
        }
        .map_err(|error| Failure::named("NewComputePipelineState", error.to_string()))?;
        let no_reflection = || Failure::named("NoReflection", "the creation answered none");
        let reflection: Retained<MTLComputePipelineReflection> =
            reflection.ok_or_else(no_reflection)?;
        // SAFETY: the deprecated property of the reflection, which answers an array of arguments.
        let arguments: Option<Retained<NSArray<MTLArgument>>> =
            unsafe { msg_send![&*reflection, arguments] };
        let kernel = all_arguments(arguments.as_deref())?;
        drop(state);
        let descriptor = MTLRenderPipelineDescriptor::new();
        let [vertex, fragment] = DRAWING;
        descriptor.setVertexFunction(Some(&*self.function_of(library, vertex)?));
        descriptor.setFragmentFunction(Some(&*self.function_of(library, fragment)?));
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        let mut reflection = None;
        let state = (self.device)
            .newRenderPipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::BindingInfo,
                Some(&mut reflection),
            )
            .map_err(|error| Failure::named("NewRenderPipelineState", error.to_string()))?;
        let reflection: Retained<MTLRenderPipelineReflection> =
            reflection.ok_or_else(no_reflection)?;
        // SAFETY: as the compute reflection's, one list a stage.
        let (vertex, fragment, tile) = unsafe {
            let vertex: Option<Retained<NSArray<MTLArgument>>> =
                msg_send![&*reflection, vertexArguments];
            let fragment: Option<Retained<NSArray<MTLArgument>>> =
                msg_send![&*reflection, fragmentArguments];
            let tile: Option<Retained<NSArray<MTLArgument>>> =
                msg_send![&*reflection, tileArguments];
            (vertex, fragment, tile)
        };
        drop(state);
        Ok(Facts::new()
            .bindings("kernel", &kernel)
            .bindings("vertex", &all_arguments(vertex.as_deref())?)
            .bindings("fragment", &all_arguments(fragment.as_deref())?)
            .bindings("tile", &all_arguments(tile.as_deref())?))
    }

    /// `library` linked anew by the compiler driver, whose linker writes the reflection a library
    /// answers from: `metallib` alone writes none, and such a library answers nil for every name.
    pub(super) fn reflecting_library(
        &self,
        library: Handle,
    ) -> Answer<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let air = self.scratch.dir().join(format!("{}.air", library.0));
        let linked = (self.scratch.dir()).join(format!("{}-reflected.metallib", library.0));
        xcrun(
            "metal",
            &[air.as_os_str(), "-o".as_ref(), linked.as_os_str()],
        )
        .map_err(|why| Failure::named("MetalToolFailed", why))?;
        (self.device)
            .newLibraryWithURL_error(&*file_url(&linked)?)
            .map_err(|error| Failure::named("NewLibraryWithURL", error.to_string()))
    }

    /// [`ApiProbe::LibraryReflection`].
    fn library_reflection(&self, library: Handle) -> Answer<Facts> {
        let library: Retained<ProtocolObject<dyn MTLLibrary>> = self.reflecting_library(library)?;
        let [vertex, fragment] = DRAWING;
        let mut facts = Facts::new();
        for (name, entry) in [
            ("kernel", KERNEL),
            ("vertex", vertex),
            ("fragment", fragment),
        ] {
            let reflection: Option<Retained<MTLFunctionReflection>> =
                library.reflectionForFunctionWithName(&NSString::from_str(entry));
            let reflection: Retained<MTLFunctionReflection> =
                reflection.ok_or_else(|| Failure::named("NoReflection", entry))?;
            let bindings: Retained<NSArray<ProtocolObject<dyn MTLBinding>>> = reflection.bindings();
            let mut held = Vec::new();
            for binding in &bindings {
                held.push(metal_binding(&binding)?);
            }
            facts = facts.bindings(name, &held);
        }
        let absent = library.reflectionForFunctionWithName(&NSString::from_str("apr_absent"));
        Ok(facts.truth("of-a-name-it-lacks", absent.is_some()))
    }

    /// [`ApiProbe::ExecutionWidth`].
    fn execution_width(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state: Compute = self.state_named(library, "apr_width")?;
        let width = state.threadExecutionWidth();
        let words = 8 * width;
        let out = self.shared_words(&[], words)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        // SAFETY: the kernel writes four words a thread, and the buffer holds them.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&out), 0, 0) };
        let threads = size([2 * width as u32, 1, 1]);
        encoder.dispatchThreads_threadsPerThreadgroup(threads, threads);
        encoder.endEncoding();
        let status = run(&command_buffer);
        Ok(Facts::new()
            .value("status", status.value())
            .width(width as u32, &words_of(&out, words)))
    }

    /// [`ApiProbe::DeviceQueries`].
    fn queries(&self) -> Facts {
        let mut facts = Facts::new();
        for count in SAMPLE_COUNTS {
            facts = facts.truth(
                format!("sample-count/{count}"),
                self.device.supportsTextureSampleCount(count as usize),
            );
        }
        for (name, format) in [
            ("r8unorm", MTLPixelFormat::R8Unorm),
            ("rgba8unorm", MTLPixelFormat::RGBA8Unorm),
            ("r32uint", MTLPixelFormat::R32Uint),
            ("rgba32float", MTLPixelFormat::RGBA32Float),
        ] {
            let alignment = self
                .device
                .minimumTextureBufferAlignmentForPixelFormat(format);
            facts = facts.truth(
                format!("texture-buffer-alignment/{name}/is-a-power-of-two-up-to-256"),
                alignment.is_power_of_two() && alignment <= 256,
            );
        }
        let threadgroup = self.device.maxThreadgroupMemoryLength();
        facts
            .truth(
                "threadgroup-memory/is-a-multiple-of-16",
                threadgroup.is_multiple_of(16),
            )
            .truth(
                "threadgroup-memory/is-16-kib-or-more",
                threadgroup >= 16 << 10,
            )
            .truth("function-pointers", self.device.supportsFunctionPointers())
            .truth(
                "function-pointers-from-render",
                self.device.supportsFunctionPointersFromRender(),
            )
    }

    /// [`ApiProbe::DeviceAndTypes`].
    fn device_and_types(&self, library: Handle) -> Answer<Facts> {
        let device = &self.device;
        let listed = (MTLCopyAllDevices().iter())
            .filter(|listed| listed.registryID() == device.registryID())
            .count();
        let facts = Facts::new()
            .truth(
                "device/programmable-sample-positions",
                device.areProgrammableSamplePositionsSupported(),
            )
            .truth("device/unified-memory", device.hasUnifiedMemory())
            .truth(
                "device/float32-filtering",
                device.supports32BitFloatFiltering(),
            )
            .count("device/times-listed", listed as u64);
        let kernel = self.function_of(library, NESTED)?;
        let mut reflection = None;
        // SAFETY: the function is of this device's library, and `reflection` is this call's own
        // out-parameter.
        unsafe {
            device.newComputePipelineStateWithFunction_options_reflection_error(
                &kernel,
                MTLPipelineOption::BindingInfo | MTLPipelineOption::BufferTypeInfo,
                Some(&mut reflection),
            )
        }
        .map_err(|error| Failure::named("NewComputePipelineState", error.to_string()))?;
        let reflection: Retained<MTLComputePipelineReflection> =
            reflection.ok_or_else(|| Failure::named("NoReflection", NESTED))?;
        let bindings: Retained<NSArray<ProtocolObject<dyn MTLBinding>>> = reflection.bindings();
        let named = (bindings.iter())
            .find(|binding| binding.name().to_string() == NESTED_BUFFER)
            .ok_or_else(|| Failure::named("NoBinding", NESTED_BUFFER))?;
        // SAFETY: `args` is a buffer of the kernel, whose binding is an `MTLBufferBinding`.
        let buffer: Retained<ProtocolObject<dyn MTLBufferBinding>> =
            unsafe { Retained::cast_unchecked(named) };
        let whole: Retained<MTLStructType> = (buffer.bufferStructType())
            .ok_or_else(|| Failure::named("NoStructType", NESTED_BUFFER))?;
        Ok(members(facts, "types", &whole))
    }

    /// [`ApiProbe::FunctionHandlers`].
    fn function_handlers(&self, library: Handle) -> Answer<Facts> {
        let library: Retained<ProtocolObject<dyn MTLLibrary>> = self.held_library(library)?;
        let added = [ConstantValue {
            at: ConstantAt::Index(0),
            data_type: DataType::UInt,
            bytes: ADDED.to_le_bytes().to_vec(),
        }];
        type Handed = (Option<Retained<ProtocolObject<dyn MTLFunction>>>, bool);
        let (sender, handed) = mpsc::channel::<Handed>();
        let block: FunctionBlock = block2::RcBlock::new(
            move |function: *mut ProtocolObject<dyn MTLFunction>, error: *mut NSError| {
                // SAFETY: Metal hands the block a function it retains for the call, or nil, and
                // the block retains it for the probe.
                let function = unsafe { Retained::retain(function) };
                let _ = sender.send((function, !error.is_null()));
            },
        );
        let name = NSString::from_str("apr_constant");
        library.newFunctionWithName_constantValues_completionHandler(
            &name,
            &constant_values(&added),
            &block,
        );
        let by_name = handed.recv_timeout(BOUND).ok();
        let descriptor: Retained<MTLFunctionDescriptor> =
            MTLFunctionDescriptor::functionDescriptor();
        descriptor.setName(Some(&name));
        descriptor.setConstantValues(Some(&constant_values(&added)));
        library.newFunctionWithDescriptor_completionHandler(&descriptor, &block);
        let by_descriptor = handed.recv_timeout(BOUND).ok();
        library.newFunctionWithName_constantValues_completionHandler(
            &NSString::from_str("apr_absent"),
            &constant_values(&added),
            &block,
        );
        let absent = handed.recv_timeout(BOUND).ok();
        let queue = new_queue(&self.device)?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let mut facts = Facts::new();
        for (name, handed) in [("by-name", by_name), ("by-descriptor", by_descriptor)] {
            let Some((Some(function), error)) = handed else {
                facts = facts.truth(format!("{name}/handed"), false);
                continue;
            };
            let state = self.state_of(&function)?;
            let out = self.shared_words(&[], WORDS)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            let encoder = compute_encoder(&command_buffer)?;
            encoder.setComputePipelineState(&state);
            // SAFETY: the kernel reads and writes a word a thread of buffers of that many.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&out), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(&given), 0, 1);
            }
            let threads = size([WORDS as u32, 1, 1]);
            encoder.dispatchThreads_threadsPerThreadgroup(threads, size([8, 1, 1]));
            encoder.endEncoding();
            facts = facts
                .truth(format!("{name}/handed"), true)
                .truth(format!("{name}/error"), error)
                .value(
                    format!("{name}/name"),
                    Value::unit_variant(function.name().to_string()),
                )
                .value(format!("{name}/status"), run(&command_buffer).value())
                .words(format!("{name}/words"), &words_of(&out, WORDS));
        }
        let (function, error) = absent.unwrap_or((None, false));
        Ok(facts
            .truth("absent/handed", function.is_some())
            .truth("absent/error", error))
    }

    /// [`ApiProbe::HandlerCommits`].
    fn handler_commits(&self, library: Handle) -> Answer<Facts> {
        let (queue, other) = (new_queue(&self.device)?, new_queue(&self.device)?);
        let state: Compute = self.state_named(library, "apr_words")?;
        let third_of = 4 * WORDS;
        let words = self.shared_words(&ramp(1, WORDS), 4 * WORDS)?;
        let event: Retained<ProtocolObject<dyn MTLSharedEvent>> = (self.device.newSharedEvent())
            .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))?;
        let waiting: CommandBuffer = command_buffer_of(&other)?;
        waiting.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
        let encoder = compute_encoder(&waiting)?;
        encoder.setComputePipelineState(&state);
        words_dispatch(
            &encoder,
            (&words, 3 * third_of),
            (&words, 2 * third_of),
            STEPS[2],
            WORDS,
        );
        encoder.endEncoding();
        let done = completion_channel(&waiting);
        waiting.commit();
        let first: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&first)?;
        encoder.setComputePipelineState(&state);
        words_dispatch(&encoder, (&words, third_of), (&words, 0), STEPS[0], WORDS);
        encoder.endEncoding();
        let (sender, second_made) = mpsc::channel();
        let (own_queue, own_event) = (queue.clone(), event.clone());
        let own_words = words.clone();
        let handler =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let event = own_event.clone();
                let raise = block2::RcBlock::new(
                    move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                        event.setSignaledValue(1);
                    },
                );
                let made = command_buffer_of(&own_queue).and_then(|second| {
                    let encoder = compute_encoder(&second)?;
                    encoder.setComputePipelineState(&state);
                    words_dispatch(
                        &encoder,
                        (&own_words, 2 * third_of),
                        (&own_words, third_of),
                        STEPS[1],
                        WORDS,
                    );
                    encoder.endEncoding();
                    // SAFETY: Metal copies the block as it takes it.
                    unsafe { second.addCompletedHandler(block2::RcBlock::as_ptr(&raise)) };
                    second.commit();
                    Ok(())
                });
                let _ = sender.send(made.is_ok());
            });
        // SAFETY: the block lives in `handler` until the last command buffer's end was waited for.
        unsafe { first.addCompletedHandler(block2::RcBlock::as_ptr(&handler)) };
        let first = run(&first);
        let second = second_made.recv_timeout(BOUND).unwrap_or(false);
        let last = settled(&done, &waiting);
        // A command buffer still held is released before the probe returns.
        event.setSignaledValue(1);
        Ok(Facts::new()
            .value("first/status", first.value())
            .truth("second/committed-in-the-handler", second)
            .value("waiting/status", last.value())
            .words("words", &words_of(&words, 4 * WORDS)))
    }

    /// [`ApiProbe::HandlerReleases`].
    fn handler_releases(&self, library: Handle) -> Answer<Facts> {
        let other = new_queue(&self.device)?;
        let half = 4 * WORDS;
        let event: Retained<ProtocolObject<dyn MTLSharedEvent>> = (self.device.newSharedEvent())
            .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))?;
        let listener = MTLSharedEventListener::new();
        let kept: Compute = self.state_named(library, "apr_words")?;
        let mut facts = Facts::new();
        for (at, value) in (1u64..).step_by(2).take(RELEASES).enumerate() {
            let words = self.shared_words(&ramp(value as u32, WORDS), 3 * WORDS)?;
            let waiting: CommandBuffer = command_buffer_of(&other)?;
            waiting.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), value);
            let encoder = compute_encoder(&waiting)?;
            encoder.setComputePipelineState(&kept);
            let (from, to) = ((&words, half), (&words, 2 * half));
            words_dispatch(&encoder, to, from, STEPS[1], WORDS);
            encoder.endEncoding();
            waiting.encodeSignalEvent_value(ProtocolObject::from_ref(&*event), value + 1);
            let done = completion_channel(&waiting);
            waiting.commit();
            let (sender, heard) = mpsc::channel();
            let block: ListenerBlock = block2::RcBlock::new(
                move |_: NonNull<ProtocolObject<dyn MTLSharedEvent>>, value: u64| {
                    let _ = sender.send(value);
                },
            );
            // SAFETY: the block lives in `block` until its call was waited for, and Metal keeps its
            // own copy.
            unsafe {
                event.notifyListener_atValue_block(
                    &listener,
                    value + 1,
                    block2::RcBlock::as_ptr(&block),
                );
            }

            let queue = new_queue(&self.device)?;
            let state: Compute = self.state_named(library, "apr_words")?;
            let first: CommandBuffer = command_buffer_of(&queue)?;
            let encoder = compute_encoder(&first)?;
            encoder.setComputePipelineState(&state);
            words_dispatch(&encoder, (&words, half), (&words, 0), STEPS[0], WORDS);
            encoder.endEncoding();
            let own_event = event.clone();
            let held = std::sync::Mutex::new(Some((queue, state)));
            let handler =
                block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                    drop(held.lock().ok().and_then(|mut held| held.take()));
                    own_event.setSignaledValue(value);
                });
            // SAFETY: Metal copies the block as it takes it, and `handler` lives past its call.
            unsafe { first.addCompletedHandler(block2::RcBlock::as_ptr(&handler)) };
            let ended = run(&first);
            drop(first);
            let told = heard.recv_timeout(BOUND).unwrap_or(0);
            let last = settled(&done, &waiting);
            // A command buffer still held is released before the next queue's.
            event.setSignaledValue(event.signaledValue().max(value + 1));
            let round = Facts::new()
                .value("status", ended.value())
                .value("waiting", last.value())
                .count("heard", told)
                .words("words", &words_of(&words, 3 * WORDS));
            facts = facts.with(round.node(at.to_string()));
        }
        Ok(facts)
    }

    /// [`ApiProbe::ModifiedRanges`].
    fn modified_ranges(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apr_words")?;
        let managed = self.probe_buffer(MANAGED_BYTES, MTLResourceOptions::StorageModeManaged)?;
        let out = self.shared_words(&[], 3 * WORDS)?;
        let named = |bytes: std::ops::Range<u64>, first: u32| {
            let count = (bytes.end - bytes.start) as usize / 4;
            write_words(&managed, bytes.start as usize, &ramp(first, count));
            let range = NSRange::new(bytes.start as usize, 4 * count);
            managed.didModifyRange(range);
        };
        let mut facts = Facts::new();
        for (at, (bytes, first)) in [(0..MANAGED_BYTES, 1), (CHANGED, 1000)]
            .into_iter()
            .enumerate()
        {
            named(bytes, first);
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            let encoder = compute_encoder(&command_buffer)?;
            encoder.setComputePipelineState(&state);
            words_dispatch(
                &encoder,
                (&out, at * 4 * WORDS),
                (&managed, 0),
                [1, 0],
                WORDS,
            );
            encoder.endEncoding();
            if at == 1 {
                let blit = blit_encoder(&command_buffer)?;
                // SAFETY: the managed buffer's bytes, into the last third of the Shared one.
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        &managed,
                        0,
                        &out,
                        8 * WORDS,
                        MANAGED_BYTES as usize,
                    );
                }
                blit.endEncoding();
            }
            facts = facts.value(format!("status/{at}"), run(&command_buffer).value());
        }
        Ok(facts.words("words", &words_of(&out, 3 * WORDS)))
    }
}
