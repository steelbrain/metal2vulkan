//! Metal's side of [`crate::case::Side::resource_probe`] ([`crate::resource_probes`]).

use super::api_probes::{run, words_dispatch, words_of, write_words, Buffer, CommandBuffer};
use super::{
    blit_encoder, command_buffer_of, completion_channel, compute_encoder, new_queue, settled, size,
    MetalSide,
};
use crate::api_probes::{ramp, Encoders, Facts, BOUND, SETTLING};
use crate::case::{Answer, Failure, Handle};
use crate::event_orders::Status;
use crate::host_pages::HostPages;
use crate::resource_probes::{
    deallocated, held_bytes, link_bytes, ragged, written, InTurn, ResourceProbe, ADDED,
    BOUND_TEXEL, CONSTANTS, DEPTH, FILLED, HEAP_BYTES, HELD_BYTES, LAST_THREADS, LENGTHS,
    MANAGED_ROUNDS, MANAGED_WORDS, OVERWRITERS, OVERWRITTEN, PAST_A_WIDTH, READ_TEXELS, ROUNDS,
    SECOND_RANGE, SHORT_DISPATCHES, SIDE, SLOT_FIRST, SLOT_NAMES, SLOT_WORDS, STEPS, TEXELS,
    UNBOUND_WORDS,
};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLDispatchType, MTLEvent,
    MTLFence, MTLHazardTrackingMode, MTLHeap, MTLHeapDescriptor, MTLHeapType, MTLOrigin,
    MTLPixelFormat, MTLRegion, MTLResource, MTLResourceOptions, MTLResourceUsage, MTLSharedEvent,
    MTLSize, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use std::ptr::NonNull;
use std::sync::{mpsc, Arc};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Heap = Retained<ProtocolObject<dyn MTLHeap>>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

/// `MTLResourceUsageSample`, which `objc2-metal` marks deprecated, by its number.
const USAGE_SAMPLE: MTLResourceUsage = MTLResourceUsage(1 << 2);

/// The options of a buffer of an untracked Private heap.
pub(super) fn of_the_heap() -> MTLResourceOptions {
    MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeUntracked
}

/// A Private 8x8 texture of words a kernel reads and writes.
pub(super) fn word_texture() -> Retained<MTLTextureDescriptor> {
    // SAFETY: a width and a height Metal takes.
    let descriptor = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::R32Uint,
            SIDE as usize,
            SIDE as usize,
            false,
        )
    };
    descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    descriptor.setStorageMode(MTLStorageMode::Private);
    descriptor
}

/// The constant pair at slot 0, `threads` over an 8-wide grid of texels.
pub(super) fn over_the_texels(encoder: &Encoder, k: [u32; 2]) {
    let k: Vec<u8> = k.iter().flat_map(|word| word.to_le_bytes()).collect();
    // SAFETY: the call copies the eight bytes the kernel reads at slot 0.
    unsafe { encoder.setBytes_length_atIndex(NonNull::from(&k[..]).cast(), k.len(), 0) };
    encoder.dispatchThreads_threadsPerThreadgroup(size([SIDE, SIDE, 1]), size([SIDE, SIDE, 1]));
}

/// The words of a buffer or a texture copied into `out` at byte `at`: `texels` is the pipeline
/// that reads a texture.
pub(super) fn bind_texels(encoder: &Encoder, texture: &Texture, out: &Buffer, at: usize) {
    // SAFETY: the kernel reads the 8x8 texture and writes a word a texel, which `out` holds from
    // `at`.
    unsafe {
        encoder.setTexture_atIndex(Some(texture), 0);
        encoder.setBuffer_offset_atIndex(Some(out), at, 0);
    }
    encoder.dispatchThreads_threadsPerThreadgroup(size([SIDE, SIDE, 1]), size([SIDE, SIDE, 1]));
}

/// The three kernels a heap's resources are written and read with.
struct HeapKernels {
    fill: super::api_probes::Compute,
    texels: super::api_probes::Compute,
    words: super::api_probes::Compute,
}

/// Encode the write of resource `at` of a heap (0 and 1 are `textures`, 2 is `buffer`) with
/// `k`, and the read of it into `out` behind a barrier.
fn write_and_read(
    encoder: &Encoder,
    kernels: &HeapKernels,
    (textures, buffer): (&[Texture; 2], &Buffer),
    at: usize,
    k: [u32; 2],
    (given, out, out_at): (&Buffer, &Buffer, usize),
) {
    write_one(encoder, kernels, (textures, buffer), at, k, given);
    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers | MTLBarrierScope::Textures);
    read_one(encoder, kernels, (textures, buffer), at, (out, out_at));
}

fn write_one(
    encoder: &Encoder,
    kernels: &HeapKernels,
    (textures, buffer): (&[Texture; 2], &Buffer),
    at: usize,
    k: [u32; 2],
    given: &Buffer,
) {
    if let Some(texture) = textures.get(at) {
        encoder.setComputePipelineState(&kernels.fill);
        // SAFETY: the kernel writes the 8x8 texture.
        unsafe { encoder.setTexture_atIndex(Some(texture), 0) };
        over_the_texels(encoder, k);
    } else {
        encoder.setComputePipelineState(&kernels.words);
        words_dispatch(encoder, (buffer, 0), (given, 0), k, TEXELS);
    }
}

fn read_one(
    encoder: &Encoder,
    kernels: &HeapKernels,
    (textures, buffer): (&[Texture; 2], &Buffer),
    at: usize,
    (out, out_at): (&Buffer, usize),
) {
    if let Some(texture) = textures.get(at) {
        encoder.setComputePipelineState(&kernels.texels);
        bind_texels(encoder, texture, out, out_at);
    } else {
        encoder.setComputePipelineState(&kernels.words);
        words_dispatch(encoder, (out, out_at), (buffer, 0), [1, 0], TEXELS);
    }
}

/// A concurrent compute encoder.
fn concurrent(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
) -> Answer<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>> {
    (command_buffer.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent))
        .ok_or_else(|| Failure::named("ComputeCommandEncoder", "returned nil"))
}

impl MetalSide {
    /// [`crate::case::Side::resource_probe`].
    pub(super) fn answer_resource_probe(
        &mut self,
        probe: ResourceProbe,
        library: Handle,
    ) -> Answer<Facts> {
        autoreleasepool(|_| match probe {
            ResourceProbe::HeapPlaces => self.heap_places(library),
            ResourceProbe::HeapAliases(in_turn) => self.heap_aliases(library, in_turn),
            ResourceProbe::ReleasedInUse => self.released_in_use(library),
            ResourceProbe::ArgumentBuffers => self.argument_buffers(library),
            ResourceProbe::ConstantsSet => self.constants_set(library),
            ResourceProbe::ThreadgroupLengths => self.threadgroup_lengths(library),
            ResourceProbe::RaggedGroups => self.ragged_groups(library),
            ResourceProbe::DeepThreadgroup => self.deep_threadgroup(library),
            ResourceProbe::TextureBarriers => self.texture_barriers(library),
            ResourceProbe::UnboundTextures => self.unbound_textures(library),
            ResourceProbe::Deallocator => self.deallocator(library),
            ResourceProbe::ManagedInTurn => self.managed_in_turn(library),
            ResourceProbe::Nils => self.nils(),
        })
    }

    fn heap_kernels(&self, library: Handle) -> Answer<HeapKernels> {
        Ok(HeapKernels {
            fill: self.state_named(library, "arp_fill")?,
            texels: self.state_named(library, "arp_texels")?,
            words: self.state_named(library, "arp_words")?,
        })
    }

    /// A Private placement heap of `bytes`.
    pub(super) fn placement_heap(
        &self,
        bytes: u64,
        tracking: MTLHazardTrackingMode,
    ) -> Answer<Heap> {
        let descriptor: Retained<MTLHeapDescriptor> = MTLHeapDescriptor::new();
        descriptor.setType(MTLHeapType::Placement);
        descriptor.setStorageMode(MTLStorageMode::Private);
        descriptor.setHazardTrackingMode(tracking);
        descriptor.setSize(bytes as usize);
        (self.device.newHeapWithDescriptor(&descriptor))
            .ok_or_else(|| Failure::named("NewHeap", "returned nil"))
    }

    /// The Private texture of words of the device's own memory.
    pub(super) fn own_word_texture(&self) -> Answer<Texture> {
        (self.device.newTextureWithDescriptor(&word_texture()))
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))
    }

    /// Two textures and a buffer of 64 words in a heap, `apart` or over the same bytes.
    fn placed(&self, apart: bool) -> Answer<([Texture; 2], Buffer)> {
        let tracking = match apart {
            true => MTLHazardTrackingMode::Tracked,
            false => MTLHazardTrackingMode::Untracked,
        };
        let descriptor = word_texture();
        descriptor.setHazardTrackingMode(tracking);
        let texture = self
            .device
            .heapTextureSizeAndAlignWithDescriptor(&descriptor);
        let length = 4 * TEXELS;
        let options = match apart {
            true => {
                MTLResourceOptions::StorageModePrivate
                    | MTLResourceOptions::HazardTrackingModeTracked
            }
            false => of_the_heap(),
        };
        let buffer = (self.device).heapBufferSizeAndAlignWithLength_options(length, options);
        let step = texture.size.next_multiple_of(texture.align);
        let at = match apart {
            true => [0, step, (2 * step).next_multiple_of(buffer.align)],
            false => [0; 3],
        };
        let end = (at[1] + texture.size).max(at[2] + buffer.size);
        let heap: Heap = self.placement_heap(end as u64, tracking)?;
        // SAFETY: each place is aligned as the device asks and ends inside the heap.
        let (first, second, words) = unsafe {
            (
                heap.newTextureWithDescriptor_offset(&descriptor, at[0]),
                heap.newTextureWithDescriptor_offset(&descriptor, at[1]),
                heap.newBufferWithLength_options_offset(length, options, at[2]),
            )
        };
        match (first, second, words) {
            (Some(first), Some(second), Some(words)) => Ok(([first, second], words)),
            _ => Err(Failure::named("PlacedResource", "returned nil")),
        }
    }

    /// [`ResourceProbe::HeapPlaces`].
    fn heap_places(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let kernels = self.heap_kernels(library)?;
        let (textures, buffer) = self.placed(true)?;
        let held = (&textures, &buffer);
        let given = self.shared_words(&ramp(1, TEXELS), TEXELS)?;
        let out = self.shared_words(&[], 3 * TEXELS)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        for at in 0..3 {
            write_one(&encoder, &kernels, held, at, written(0, at), &given);
        }
        // The first is written anew, which the others' bytes do not see.
        write_one(&encoder, &kernels, held, 0, written(1, 0), &given);
        for at in 0..3 {
            read_one(&encoder, &kernels, held, at, (&out, 4 * TEXELS * at));
        }
        encoder.endEncoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer).value())
            .words("words", &words_of(&out, 3 * TEXELS)))
    }

    /// [`ResourceProbe::HeapAliases`].
    fn heap_aliases(&self, library: Handle, in_turn: InTurn) -> Answer<Facts> {
        let queues = [new_queue(&self.device)?, new_queue(&self.device)?];
        let kernels = self.heap_kernels(library)?;
        let (textures, buffer) = self.placed(false)?;
        let given = self.shared_words(&ramp(1, TEXELS), TEXELS)?;
        let steps = 3 * ROUNDS;
        let out = self.shared_words(&[], steps * TEXELS)?;
        let fence: Retained<ProtocolObject<dyn MTLFence>> =
            (self.device.newFence()).ok_or_else(|| Failure::named("NewFence", "returned nil"))?;
        let event: Retained<ProtocolObject<dyn MTLEvent>> =
            (self.device.newEvent()).ok_or_else(|| Failure::named("NewEvent", "returned nil"))?;
        let mut made: Vec<CommandBuffer> = Vec::new();
        for step in 0..steps {
            if step == 0 || in_turn != InTurn::OneQueue(Encoders::OfOne) {
                let queue = match in_turn {
                    InTurn::TwoQueues => &queues[step % 2],
                    InTurn::OneQueue(_) => &queues[0],
                };
                made.push(command_buffer_of(queue)?);
            }
            let command_buffer = made.last().expect("one was made above");
            let by_event = in_turn == InTurn::TwoQueues;
            if by_event && step > 0 {
                command_buffer.encodeWaitForEvent_value(&event, step as u64);
            }
            let encoder = concurrent(command_buffer)?;
            if !by_event && step > 0 {
                encoder.waitForFence(&fence);
            }
            let (round, at) = (step / 3, step % 3);
            write_and_read(
                &encoder,
                &kernels,
                (&textures, &buffer),
                at,
                written(round, at),
                (&given, &out, 4 * TEXELS * step),
            );
            if !by_event {
                encoder.updateFence(&fence);
            }
            encoder.endEncoding();
            if by_event {
                command_buffer.encodeSignalEvent_value(&event, step as u64 + 1);
            }
        }
        let (last, ahead) = made.split_last().expect("one was made above");
        for command_buffer in ahead {
            command_buffer.commit();
        }
        Ok(Facts::new()
            .value("status", run(last).value())
            .words("words", &words_of(&out, steps * TEXELS)))
    }

    /// Run a command buffer `encode` fills, held behind a shared event while `meanwhile` runs, and
    /// answer its status and what `meanwhile` answered.
    fn held_during<T>(
        &self,
        encode: impl FnOnce(&ProtocolObject<dyn MTLCommandBuffer>) -> Answer<()>,
        meanwhile: impl FnOnce() -> Answer<T>,
    ) -> Answer<(Status, T)> {
        let queue = new_queue(&self.device)?;
        let event: Retained<ProtocolObject<dyn MTLSharedEvent>> = (self.device.newSharedEvent())
            .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        command_buffer.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
        encode(&command_buffer)?;
        let done = completion_channel(&command_buffer);
        command_buffer.commit();
        let answer = autoreleasepool(|_| meanwhile());
        // Set whatever `meanwhile` answered, so nothing stays held.
        event.setSignaledValue(1);
        let status = settled(&done, &command_buffer);
        Ok((status, answer?))
    }

    /// [`ResourceProbe::ReleasedInUse`].
    fn released_in_use(&self, library: Handle) -> Answer<Facts> {
        let out = self.shared_words(&[], 3 * TEXELS)?;
        let encode = |command_buffer: &ProtocolObject<dyn MTLCommandBuffer>| {
            autoreleasepool(|_| {
                let kernels = self.heap_kernels(library)?;
                let (textures, buffer) = self.placed(true)?;
                let own = self.own_word_texture()?;
                let given = self.shared_words(&ramp(1, TEXELS), TEXELS)?;
                let encoder = compute_encoder(command_buffer)?;
                let textures = [textures[0].clone(), own];
                for at in 0..3 {
                    let held = (&textures, &buffer);
                    write_one(&encoder, &kernels, held, at, written(0, at), &given);
                    read_one(&encoder, &kernels, held, at, (&out, 4 * TEXELS * at));
                }
                encoder.endEncoding();
                Ok(())
            })
        };
        let overwrite = || {
            let bytes = 4 * TEXELS as u64;
            for _ in 0..OVERWRITERS {
                let buffer = self.probe_buffer(bytes, MTLResourceOptions::StorageModeShared)?;
                write_words(&buffer, 0, &[OVERWRITTEN; TEXELS]);
            }
            Ok(())
        };
        let (status, ()) = self.held_during(encode, overwrite)?;
        Ok(Facts::new()
            .value("status", status.value())
            .words("words", &words_of(&out, 3 * TEXELS)))
    }

    /// [`ResourceProbe::ArgumentBuffers`].
    fn argument_buffers(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let kernels = self.heap_kernels(library)?;
        let held = self.state_named(library, "arp_held")?;
        let hand_on = self.state_named(library, "arp_hand_on")?;
        let links = self.shared_words(&[], 4 * crate::resource_probes::LINKS.len())?;
        super::api_probes::write_bytes(&links, 0, &link_bytes(links.gpuAddress()));
        let read = self.own_word_texture()?;
        let mut facts = Facts::new();
        for (way, added) in ADDED.into_iter().enumerate() {
            let to = self.own_word_texture()?;
            let out = self.shared_words(&[], TEXELS)?;
            let texels = self.shared_words(&[], TEXELS)?;
            let members = [
                out.gpuAddress(),
                links.gpuAddress(),
                read.gpuResourceID().to_raw(),
                to.gpuResourceID().to_raw(),
            ];
            let by_the_host = self.shared_words(&[], HELD_BYTES / 4)?;
            super::api_probes::write_bytes(&by_the_host, 0, &held_bytes(members, added));
            let private =
                self.probe_buffer(HELD_BYTES as u64, MTLResourceOptions::StorageModePrivate)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            if way == 2 {
                let blit = blit_encoder(&command_buffer)?;
                // SAFETY: both hold the argument buffer's bytes.
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        &by_the_host,
                        0,
                        &private,
                        0,
                        HELD_BYTES,
                    );
                }
                blit.endEncoding();
            }
            let encoder = compute_encoder(&command_buffer)?;
            encoder.setComputePipelineState(&kernels.fill);
            // SAFETY: the kernel writes the 8x8 texture.
            unsafe { encoder.setTexture_atIndex(Some(&read), 0) };
            over_the_texels(&encoder, READ_TEXELS);
            if way == 1 {
                encoder.setComputePipelineState(&hand_on);
                // SAFETY: the kernel copies the members of one argument buffer into the other.
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(&private), 0, 0);
                    encoder.setBuffer_offset_atIndex(Some(&by_the_host), 0, 1);
                }
                encoder.dispatchThreads_threadsPerThreadgroup(size([1, 1, 1]), size([1, 1, 1]));
            }
            encoder.setComputePipelineState(&held);
            let arguments = if way == 0 { &by_the_host } else { &private };
            // SAFETY: the kernel reads the argument buffer, whose pointers and textures the
            // encoder is told of below.
            unsafe { encoder.setBuffer_offset_atIndex(Some(arguments), 0, 0) };
            let resource = |buffer: &Buffer, usage| {
                encoder.useResource_usage(ProtocolObject::from_ref(&**buffer), usage);
            };
            resource(&out, MTLResourceUsage::Write);
            resource(&links, MTLResourceUsage::Read);
            encoder.useResource_usage(
                ProtocolObject::from_ref(&*read),
                MTLResourceUsage::Read | USAGE_SAMPLE,
            );
            encoder.useResource_usage(ProtocolObject::from_ref(&*to), MTLResourceUsage::Write);
            let grid = size([SIDE, SIDE, 1]);
            encoder.dispatchThreads_threadsPerThreadgroup(grid, grid);
            encoder.setComputePipelineState(&kernels.texels);
            bind_texels(&encoder, &to, &texels, 0);
            encoder.endEncoding();
            let name = FILLED[way];
            facts = facts
                .value(format!("{name}/status"), run(&command_buffer).value())
                .words(format!("{name}/words"), &words_of(&out, TEXELS))
                .words(format!("{name}/texels"), &words_of(&texels, TEXELS));
        }
        Ok(facts)
    }

    /// [`ResourceProbe::ConstantsSet`].
    fn constants_set(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let constants = self.state_named(library, "arp_constants")?;
        let words = self.state_named(library, "arp_words")?;
        let whole = self.shared_words(&[], CONSTANTS)?;
        let slots = self.shared_words(&[], SLOT_NAMES.len() * SLOT_WORDS)?;
        let short = self.shared_words(&[], SHORT_DISPATCHES)?;
        let given = self.shared_words(&ramp(1, 1), 1)?;
        let ranges = self.shared_words(&ramp(SLOT_FIRST[1], SLOT_WORDS), 2 * SLOT_WORDS)?;
        write_words(&ranges, SECOND_RANGE, &ramp(SLOT_FIRST[2], SLOT_WORDS));
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        let set = |first: u32, count: usize| {
            let bytes: Vec<u8> = (ramp(first, count).iter())
                .flat_map(|word| word.to_le_bytes())
                .collect();
            // SAFETY: the call copies the words, at most 4 KiB.
            unsafe {
                encoder.setBytes_length_atIndex(NonNull::from(&bytes[..]).cast(), bytes.len(), 1);
            }
        };
        encoder.setComputePipelineState(&constants);
        // SAFETY: the kernel writes a word a thread, which the buffer holds.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&whole), 0, 0) };
        set(1, CONSTANTS);
        encoder.dispatchThreads_threadsPerThreadgroup(
            size([CONSTANTS as u32, 1, 1]),
            size([SLOT_WORDS as u32, 1, 1]),
        );
        for (at, first) in SLOT_FIRST.into_iter().enumerate() {
            // SAFETY: the kernel reads and writes 64 words, which each range holds.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&slots), 4 * SLOT_WORDS * at, 0);
                match at {
                    1 => encoder.setBuffer_offset_atIndex(Some(&ranges), 0, 1),
                    2 => encoder.setBufferOffset_atIndex(SECOND_RANGE, 1),
                    _ => set(first, SLOT_WORDS),
                }
            }
            let threads = size([SLOT_WORDS as u32, 1, 1]);
            encoder.dispatchThreads_threadsPerThreadgroup(threads, threads);
        }
        encoder.setComputePipelineState(&words);
        for at in 0..SHORT_DISPATCHES {
            words_dispatch(&encoder, (&short, 4 * at), (&given, 0), [at as u32, 3], 1);
        }
        encoder.endEncoding();
        let mut facts = Facts::new()
            .value("status", run(&command_buffer).value())
            .words("4-kib", &words_of(&whole, CONSTANTS));
        let slots = words_of(&slots, SLOT_NAMES.len() * SLOT_WORDS);
        for (name, words) in SLOT_NAMES.into_iter().zip(slots.chunks(SLOT_WORDS)) {
            facts = facts.words(name, words);
        }
        Ok(facts.words("256-dispatches", &words_of(&short, SHORT_DISPATCHES)))
    }

    /// [`ResourceProbe::ThreadgroupLengths`].
    fn threadgroup_lengths(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "arp_passed")?;
        let out = self.shared_words(&[], LENGTHS.len() * TEXELS)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        for (at, (threads, bytes)) in LENGTHS.into_iter().enumerate() {
            let first = (100 * at as u32).to_le_bytes();
            // SAFETY: the kernel writes 64 words from the offset, reads the four bytes the call
            // copies, and uses a word of threadgroup memory a thread, which the length holds.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&out), 4 * TEXELS * at, 0);
                encoder.setBytes_length_atIndex(NonNull::from(&first[..]).cast(), 4, 1);
                encoder.setThreadgroupMemoryLength_atIndex(bytes as usize, 0);
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                size([TEXELS as u32, 1, 1]),
                size([threads, 1, 1]),
            );
        }
        encoder.endEncoding();
        let mut facts = Facts::new().value("status", run(&command_buffer).value());
        let words = words_of(&out, LENGTHS.len() * TEXELS);
        for ((threads, bytes), words) in LENGTHS.into_iter().zip(words.chunks(TEXELS)) {
            facts = facts.words(format!("{threads}-threads-{bytes}-bytes"), words);
        }
        Ok(facts)
    }

    /// [`ResourceProbe::RaggedGroups`].
    fn ragged_groups(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "arp_lanes")?;
        let width = state.threadExecutionWidth() as u32;
        let per_group = width + PAST_A_WIDTH;
        let threads = 2 * per_group + LAST_THREADS;
        let out = self.shared_words(&[], 4 * threads as usize)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        // SAFETY: the kernel writes four words a thread, which the buffer holds.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&out), 0, 0) };
        encoder
            .dispatchThreads_threadsPerThreadgroup(size([threads, 1, 1]), size([per_group, 1, 1]));
        encoder.endEncoding();
        let status = run(&command_buffer);
        let words = words_of(&out, 4 * threads as usize);
        Ok((Facts::new().value("status", status.value()))
            .with(ragged(width, per_group, &words).node("simd-groups")))
    }

    /// [`ResourceProbe::DeepThreadgroup`].
    fn deep_threadgroup(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "arp_depth")?;
        let words = 2 * DEPTH as usize;
        let out = self.shared_words(&[], words)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        // SAFETY: the kernel writes two words a thread, which the buffer holds.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&out), 0, 0) };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size([1, 1, 1]), size([1, 1, DEPTH]));
        encoder.endEncoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer).value())
            .words("words", &words_of(&out, words)))
    }

    /// [`ResourceProbe::TextureBarriers`].
    fn texture_barriers(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let kernels = self.heap_kernels(library)?;
        let step = self.state_named(library, "arp_step")?;
        let texture = self.own_word_texture()?;
        let out = self.shared_words(&[], TEXELS)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = concurrent(&command_buffer)?;
        // SAFETY: each kernel reads or writes the 8x8 texture at slot 0.
        unsafe { encoder.setTexture_atIndex(Some(&texture), 0) };
        for (at, k) in STEPS.into_iter().enumerate() {
            if at == 0 {
                encoder.setComputePipelineState(&kernels.fill);
            } else {
                encoder.setComputePipelineState(&step);
            }
            over_the_texels(&encoder, k);
            if at == 1 {
                let named: [NonNull<ProtocolObject<dyn MTLResource>>; 1] =
                    [NonNull::from(ProtocolObject::from_ref(&*texture))];
                // SAFETY: one resource, which lives through the call.
                unsafe {
                    encoder.memoryBarrierWithResources_count(NonNull::from(&named[..]).cast(), 1);
                }
            } else {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Textures);
            }
        }
        encoder.setComputePipelineState(&kernels.texels);
        bind_texels(&encoder, &texture, &out, 0);
        encoder.endEncoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer).value())
            .words("texels", &words_of(&out, TEXELS)))
    }

    /// [`ResourceProbe::UnboundTextures`].
    fn unbound_textures(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "arp_unbound")?;
        // SAFETY: a width and a height Metal takes.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA8Unorm,
                1,
                1,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let bound = (self.device.newTextureWithDescriptor(&descriptor))
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))?;
        let texel = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        };
        // SAFETY: the texture is one texel of the four bytes the call copies.
        unsafe {
            bound.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                texel,
                0,
                NonNull::from(&BOUND_TEXEL[..]).cast(),
                4,
            );
        }
        let out = self.shared_words(&[OVERWRITTEN; UNBOUND_WORDS.len()], UNBOUND_WORDS.len())?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        // SAFETY: the kernel writes eight words; its textures are one bound, one bound and then
        // set to nil, and two never set, which Metal's nil texture stands for.
        unsafe {
            encoder.setTexture_atIndex(Some(&bound), 0);
            encoder.setTexture_atIndex(Some(&bound), 1);
            encoder.setTexture_atIndex(None, 1);
            encoder.setBuffer_offset_atIndex(Some(&out), 0, 0);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size([1, 1, 1]), size([1, 1, 1]));
        encoder.endEncoding();
        let mut facts = Facts::new().value("status", run(&command_buffer).value());
        for (name, word) in (UNBOUND_WORDS.into_iter()).zip(words_of(&out, UNBOUND_WORDS.len())) {
            facts = facts.count(name, word.into());
        }
        Ok(facts)
    }

    /// [`ResourceProbe::Deallocator`].
    fn deallocator(&self, library: Handle) -> Answer<Facts> {
        // Two of the largest page any Mac has.
        let length = 32 << 10;
        let pages = HostPages::of(length, 0).map(Arc::new);
        let pages = pages.ok_or_else(|| Failure::named("MmapFailed", format!("{length} bytes")))?;
        let start = pages.pointer();
        let state = self.state_named(library, "arp_words")?;
        let given = self.shared_words(&ramp(1, TEXELS), TEXELS)?;
        let (sender, called) = mpsc::channel::<bool>();
        // The block holds the pages, and Metal the block while a buffer is over them.
        let own = Arc::clone(&pages);
        let block =
            block2::RcBlock::new(move |pointer: NonNull<std::ffi::c_void>, length: usize| {
                let its_own = pointer.addr() == own.pointer().addr() && length == own.length();
                let _ = sender.send(its_own);
            });
        let encode = |command_buffer: &ProtocolObject<dyn MTLCommandBuffer>| {
            autoreleasepool(|_| {
                // SAFETY: whole pages, mapped while the block or this side holds them.
                let buffer = unsafe {
                    (self.device).newBufferWithBytesNoCopy_length_options_deallocator(
                        start.cast(),
                        length,
                        MTLResourceOptions::StorageModeShared,
                        Some(&block),
                    )
                }
                .ok_or_else(|| Failure::named("NewBufferWithBytesNoCopy", "returned nil"))?;
                let encoder = compute_encoder(command_buffer)?;
                encoder.setComputePipelineState(&state);
                words_dispatch(&encoder, (&buffer, 0), (&given, 0), STEPS[1], TEXELS);
                encoder.endEncoding();
                Ok(())
            })
        };
        let (status, while_held) = autoreleasepool(|_| {
            self.held_during(encode, || Ok(called.recv_timeout(SETTLING).is_ok()))
        })?;
        let handed = called.recv_timeout(BOUND).ok();
        let again = called.recv_timeout(SETTLING).is_ok();
        let calls = u64::from(while_held) + u64::from(handed.is_some()) + u64::from(again);
        let bytes = pages.bytes()[..4 * TEXELS].to_vec();
        Ok((Facts::new().value("status", status.value()))
            .with(deallocated(while_held, calls, handed == Some(true)).node("deallocator"))
            .bytes("words", bytes))
    }

    /// [`ResourceProbe::ManagedInTurn`].
    fn managed_in_turn(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "arp_words")?;
        let bytes = 4 * MANAGED_WORDS;
        let managed = self.probe_buffer(bytes as u64, MTLResourceOptions::StorageModeManaged)?;
        let mut facts = Facts::new();
        for (round, k) in MANAGED_ROUNDS.into_iter().enumerate() {
            // The first round writes the whole buffer, each later one its first half: the other
            // half is the GPU's own of the round before.
            let count = if round == 0 {
                MANAGED_WORDS
            } else {
                MANAGED_WORDS / 2
            };
            write_words(&managed, 0, &ramp(1000 * round as u32, count));
            managed.didModifyRange(NSRange::new(0, 4 * count));
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            let encoder = compute_encoder(&command_buffer)?;
            encoder.setComputePipelineState(&state);
            words_dispatch(&encoder, (&managed, 0), (&managed, 0), k, MANAGED_WORDS);
            encoder.endEncoding();
            let blit = blit_encoder(&command_buffer)?;
            blit.synchronizeResource(ProtocolObject::from_ref(&*managed));
            blit.endEncoding();
            facts = facts
                .value(format!("{round}/status"), run(&command_buffer).value())
                .words(format!("{round}/words"), &words_of(&managed, MANAGED_WORDS));
        }
        Ok(facts)
    }

    /// [`ResourceProbe::Nils`].
    fn nils(&self) -> Answer<Facts> {
        let shared = MTLResourceOptions::StorageModeShared;
        let longest = self.device.maxBufferLength();
        let made = |length: usize| self.device.newBufferWithLength_options(length, shared);
        let heap: Heap = self.placement_heap(HEAP_BYTES, MTLHazardTrackingMode::Untracked)?;
        let place = |length: usize, at: usize| {
            // SAFETY: an aligned offset; a buffer past the heap's end is what is asked about.
            unsafe { heap.newBufferWithLength_options_offset(length, of_the_heap(), at) }
        };
        let end = HEAP_BYTES as usize;
        let descriptor = word_texture();
        descriptor.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        let align = (self.device)
            .heapTextureSizeAndAlignWithDescriptor(&descriptor)
            .align;
        let past = end.next_multiple_of(align);
        // SAFETY: an aligned offset past the heap's end is what is asked about.
        let texture = unsafe { heap.newTextureWithDescriptor_offset(&descriptor, past) };
        Ok(Facts::new()
            .truth("no-bytes/made", made(0).is_some())
            .truth("past-the-longest/made", made(longest + 4096).is_some())
            .truth("heap/last-bytes/made", place(4096, end - 4096).is_some())
            .truth("heap/over-its-end/made", place(8192, end - 4096).is_some())
            .truth("heap/past-its-end/made", place(4096, end).is_some())
            .truth("heap/texture-past-its-end/made", texture.is_some()))
    }
}
