//! Metal's side of [`crate::case::Side::memory_probe`] ([`crate::memory_probes`]).

use super::api_probes::{
    run, words_dispatch, words_of, write_bytes, write_words, Buffer, CommandBuffer, Compute,
};
use super::{
    blit_encoder, command_buffer_of, completion_channel, compute_encoder, new_queue, settled, size,
    status_word, MetalSide,
};
use crate::api_probes::{chain_words, ramp, Facts, BOUND, SETTLING};
use crate::case::{Answer, Failure, Handle};
use crate::event_orders::COMPLETED;
use crate::host_pages::HostPages;
use crate::memory_probes::{
    over_texels, read_grid, read_words, texels, written, Calls, MemoryProbe, AT_EVENTS, BYTES,
    COPIED, FILL, FILLED, GROUP, LOWER, MAPPINGS, NOTHING, OVER_ROUNDS, OVER_ROW, PAGES, PART_AT,
    PART_SIDE, PATTERN, READERS, READ_ACROSS, READ_DRAWN, READ_FIRST, READ_GRID, READ_LAST,
    READ_ROUNDS, ROW, SIDE, SPOILT, STEPS, TEXTURE, TURNS, TWO_QUEUES, UNCOMMITTED, WORDS,
    WRITTEN_AFTER, WRITTEN_BY_KERNEL,
};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLDevice, MTLLoadAction, MTLOrigin, MTLPixelFormat,
    MTLPrimitiveType, MTLRegion, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResource, MTLResourceOptions,
    MTLSharedEvent, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage,
};
use std::ptr::NonNull;
use std::sync::{mpsc, Arc};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

/// A shared event at 0, raised to 1 when dropped: the command buffer it holds goes on wherever the
/// probe returns.
struct Raise(Retained<ProtocolObject<dyn MTLSharedEvent>>);

impl Drop for Raise {
    fn drop(&mut self) {
        self.0.setSignaledValue(1);
    }
}

/// The program's pages, every byte [`PATTERN`].
fn own_pages() -> Answer<Arc<HostPages>> {
    (HostPages::of(PAGES, PATTERN).map(Arc::new))
        .ok_or_else(|| Failure::named("MmapFailed", format!("{PAGES} bytes")))
}

/// Write `words` into `pages` from byte `at`.
fn put(pages: &HostPages, at: usize, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    pages.write(at, &bytes);
}

/// An 8x8 `RGBA8Unorm` texture's descriptor.
fn described(storage: MTLStorageMode, usage: MTLTextureUsage) -> Retained<MTLTextureDescriptor> {
    // SAFETY: a width and a height Metal takes.
    let descriptor = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::RGBA8Unorm,
            SIDE as usize,
            SIDE as usize,
            false,
        )
    };
    descriptor.setStorageMode(storage);
    descriptor.setUsage(usage);
    descriptor
}

/// The region of a texture `extent` texels a side from `[at, at]`.
fn square(at: u32, extent: u32) -> MTLRegion {
    MTLRegion {
        origin: MTLOrigin {
            x: at as usize,
            y: at as usize,
            z: 0,
        },
        size: size([extent, extent, 1]),
    }
}

/// `replaceRegion:mipmapLevel:withBytes:bytesPerRow:` of `region` from `bytes`, rows [`ROW`] bytes
/// apart.
fn replace(texture: &Texture, region: MTLRegion, bytes: &[u8]) {
    assert!(bytes.len() >= ROW as usize * region.size.height);
    // SAFETY: the bytes hold the region's rows, checked just above.
    unsafe {
        texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
            region,
            0,
            NonNull::from(bytes).cast(),
            ROW as usize,
        );
    }
}

/// `getBytes:bytesPerRow:fromRegion:mipmapLevel:` of the whole texture.
fn get(texture: &Texture) -> Vec<u8> {
    let mut bytes = vec![0; BYTES];
    // SAFETY: the bytes hold eight rows of eight texels.
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            NonNull::from(&mut bytes[..]).cast(),
            ROW as usize,
            square(0, SIDE),
            0,
        );
    }
    bytes
}

/// One encoder of `command_buffer` in which `state`, `apr_texels`, writes `texture`'s texels to
/// `out` from byte `at`.
fn read_texels(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    state: &Compute,
    texture: &Texture,
    out: &Buffer,
    at: usize,
) -> Answer<()> {
    let encoder = compute_encoder(command_buffer)?;
    encoder.setComputePipelineState(state);
    // SAFETY: the kernel reads the texture's texels and writes a word for each into a buffer that
    // holds them from `at`.
    unsafe {
        encoder.setTexture_atIndex(Some(texture), 0);
        encoder.setBuffer_offset_atIndex(Some(out), at, 0);
    }
    let side = size([SIDE, SIDE, 1]);
    encoder.dispatchThreads_threadsPerThreadgroup(side, side);
    encoder.endEncoding();
    Ok(())
}

/// One encoder of `command_buffer` with one `apr_words` dispatch of 64 threads.
fn one_dispatch(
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

/// One blit encoder of `command_buffer` that copies 64 words.
fn copy_words(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    (from, from_at): (&Buffer, usize),
    (to, to_at): (&Buffer, usize),
) -> Answer<()> {
    let blit = blit_encoder(command_buffer)?;
    // SAFETY: both buffers hold the words from their offsets.
    unsafe {
        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            from, from_at, to, to_at, BYTES,
        );
    }
    blit.endEncoding();
    Ok(())
}

impl MetalSide {
    /// [`crate::case::Side::memory_probe`].
    pub(super) fn answer_memory(&mut self, probe: MemoryProbe, library: Handle) -> Answer<Facts> {
        autoreleasepool(|_| match probe {
            MemoryProbe::GpuReads => self.gpu_reads(library),
            MemoryProbe::GpuWrites => self.gpu_writes(library),
            MemoryProbe::Holders => self.holders(library),
            MemoryProbe::AtEvents => self.at_events(library),
            MemoryProbe::InTurn => self.no_copy_in_turn(library),
            MemoryProbe::MappedAnew => self.mapped_anew(library),
            MemoryProbe::ReplaceRegion => self.replaced_ahead(library),
            MemoryProbe::WhileHeld => self.while_held(library),
            MemoryProbe::ManagedTexture => self.managed_texture(library),
            MemoryProbe::TextureAtEvents => self.texture_at_events(library),
        })
    }

    /// A no-copy buffer over all of `pages`, and its deallocator's calls. Its block holds the pages,
    /// so they stay mapped while Metal keeps the buffer, whatever the probe does.
    fn no_copy(&self, pages: &Arc<HostPages>) -> Answer<(Buffer, Calls)> {
        let (sender, calls) = mpsc::channel();
        let own = Arc::clone(pages);
        let block = block2::RcBlock::new(move |_: NonNull<std::ffi::c_void>, _: usize| {
            let _held = &own;
            let _ = sender.send(());
        });
        // SAFETY: whole pages, mapped while the block holds them.
        let buffer = unsafe {
            (self.device).newBufferWithBytesNoCopy_length_options_deallocator(
                pages.pointer().cast(),
                pages.length(),
                MTLResourceOptions::StorageModeShared,
                Some(&block),
            )
        };
        let buffer =
            buffer.ok_or_else(|| Failure::named("NewBufferWithBytesNoCopy", "returned nil"))?;
        Ok((buffer, Calls(calls)))
    }

    /// A shared event at 0.
    fn held_event(&self) -> Answer<Raise> {
        (self.device.newSharedEvent().map(Raise))
            .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))
    }

    /// An 8x8 texture a kernel reads.
    fn read_texture_of(&self, storage: MTLStorageMode) -> Answer<Texture> {
        (self.device)
            .newTextureWithDescriptor(&described(storage, MTLTextureUsage::ShaderRead))
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))
    }

    /// The pipeline of the rectangle and its colour.
    pub(super) fn rectangle(
        &self,
        library: Handle,
    ) -> Answer<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&*self.function_of(library, "apr_rect")?));
        descriptor.setFragmentFunction(Some(&*self.function_of(library, "apr_colour")?));
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        (self.device)
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|error| Failure::named("NewRenderPipelineState", error.to_string()))
    }

    /// [`MemoryProbe::GpuReads`].
    fn gpu_reads(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let words = self.state_named(library, "apr_words")?;
        let texels = self.state_named(library, "apr_texels")?;
        let drawing = self.rectangle(library)?;
        let usage = MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead;
        let target: Texture = (self.device)
            .newTextureWithDescriptor(&described(MTLStorageMode::Private, usage))
            .ok_or_else(|| Failure::named("NewTexture", "returned nil"))?;
        let pages = own_pages()?;
        let write = |round: usize| {
            for (at, words) in read_words(round) {
                put(&pages, at, &words);
            }
            put(&pages, READ_DRAWN, &chain_words(round));
            put(&pages, READ_GRID, &read_grid(round));
        };
        write(0);
        let (buffer, _calls) = self.no_copy(&pages)?;
        let own = buffer.contents().addr() == pages.pointer().addr();
        let mut facts = Facts::new()
            .truth("contents-are-the-pages", own)
            .count("length", buffer.length() as u64);
        for round in 0..READ_ROUNDS {
            let out = self.shared_words(&[], READERS.len() * WORDS)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            let encoder = compute_encoder(&command_buffer)?;
            encoder.setComputePipelineState(&words);
            words_dispatch(&encoder, (&out, 0), (&buffer, READ_FIRST), [1, 0], WORDS);
            words_dispatch(&encoder, (&out, BYTES), (&buffer, READ_LAST), [1, 0], WORDS);
            // SAFETY: the kernel's words and constants as the dispatches above, and three words of
            // the grid, at most eight threadgroups of eight threads.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&out), 3 * BYTES, 0);
                encoder.setBuffer_offset_atIndex(Some(&buffer), READ_FIRST, 1);
                encoder
                    .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &buffer,
                        READ_GRID,
                        size([GROUP, 1, 1]),
                    );
            }
            encoder.endEncoding();
            copy_words(&command_buffer, (&buffer, READ_ACROSS), (&out, 2 * BYTES))?;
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
            let encoder = (command_buffer.renderCommandEncoderWithDescriptor(&pass))
                .ok_or_else(|| Failure::named("RenderCommandEncoder", "returned nil"))?;
            encoder.setRenderPipelineState(&drawing);
            // SAFETY: the vertex function reads 16 bytes of the pages, the fragment function the
            // 16 after them; the rectangle is six vertices.
            unsafe {
                encoder.setVertexBuffer_offset_atIndex(Some(&buffer), READ_DRAWN, 0);
                encoder.setFragmentBuffer_offset_atIndex(Some(&buffer), READ_DRAWN + 16, 0);
                encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 6);
            }
            encoder.endEncoding();
            read_texels(&command_buffer, &texels, &target, &out, 4 * BYTES)?;
            if round > 0 {
                write(round);
            }
            facts = facts.value(
                format!("round/{round}/status"),
                run(&command_buffer).value(),
            );
            let read = words_of(&out, READERS.len() * WORDS);
            for (reader, words) in READERS.iter().zip(read.chunks(WORDS)) {
                facts = facts.words(format!("round/{round}/{reader}"), words);
            }
        }
        Ok(facts)
    }

    /// [`MemoryProbe::GpuWrites`].
    fn gpu_writes(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let pages = own_pages()?;
        let (buffer, _calls) = self.no_copy(&pages)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let to = (&buffer, WRITTEN_BY_KERNEL);
        one_dispatch(&command_buffer, &state, to, (&given, 0), STEPS[0])?;
        let blit = blit_encoder(&command_buffer)?;
        let filled = NSRange::new(FILLED.start, FILLED.len());
        blit.fillBuffer_range_value(&buffer, filled, FILL);
        blit.endEncoding();
        copy_words(&command_buffer, (&given, 0), (&buffer, COPIED))?;
        let (sender, seen) = mpsc::channel();
        let own = Arc::clone(&pages);
        let handler =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let _ = sender.send(own.bytes().to_vec());
            });
        // SAFETY: the block lives until the probe returns, which waits for its call.
        unsafe { command_buffer.addCompletedHandler(block2::RcBlock::as_ptr(&handler)) };
        let mut facts = Facts::new().value("status", run(&command_buffer).value());
        let seen = seen.recv_timeout(BOUND).ok();
        facts = facts.truth("completed-handler/ran", seen.is_some());
        if let Some(seen) = seen {
            facts = written(facts, "in-the-completed-handler", &seen);
        }
        facts = written(facts, "after-completion", pages.bytes());
        put(&pages, WRITTEN_BY_KERNEL, &ramp(9_000, WORDS));
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let (to, from) = ((&buffer, WRITTEN_AFTER), (&buffer, WRITTEN_BY_KERNEL));
        one_dispatch(&command_buffer, &state, to, from, STEPS[1])?;
        let status = run(&command_buffer);
        let after = pages.bytes()[WRITTEN_AFTER..WRITTEN_AFTER + BYTES].to_vec();
        Ok((facts.value("second/status", status.value())).bytes("second/kernel", after))
    }

    /// [`MemoryProbe::Holders`].
    fn holders(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "apr_words")?;
        let queues = [new_queue(&self.device)?, new_queue(&self.device)?];
        let out = self.shared_words(&[], 2 * WORDS)?;
        let own = || {
            let pages = own_pages()?;
            put(&pages, 0, &ramp(1, WORDS));
            self.no_copy(&pages)
        };
        let (kept, of_nothing) = own()?;
        // Each pool ends with the program's own hold, and with whatever the encoding left in it.
        let (uncommitted, of_uncommitted) = autoreleasepool(|_| {
            let (buffer, calls) = own()?;
            let command_buffer: CommandBuffer = command_buffer_of(&queues[0])?;
            one_dispatch(&command_buffer, &state, (&out, 0), (&buffer, 0), [1, 0])?;
            Ok((command_buffer, calls))
        })?;
        let (texture, of_texture) = autoreleasepool(|_| {
            let (buffer, calls) = own()?;
            let descriptor = described(MTLStorageMode::Shared, MTLTextureUsage::ShaderRead);
            let texture: Texture = buffer
                .newTextureWithDescriptor_offset_bytesPerRow(&descriptor, 0, 256)
                .ok_or_else(|| Failure::named("NewTextureOfBuffer", "returned nil"))?;
            Ok((texture, calls))
        })?;
        let events = [self.held_event()?, self.held_event()?];
        let (held, of_two) = autoreleasepool(|_| {
            let (buffer, calls) = own()?;
            let mut held: Vec<CommandBuffer> = Vec::new();
            for (at, queue) in queues.iter().enumerate() {
                let command_buffer: CommandBuffer = command_buffer_of(queue)?;
                command_buffer
                    .encodeWaitForEvent_value(ProtocolObject::from_ref(&*events[at].0), 1);
                copy_words(&command_buffer, (&buffer, 0), (&out, at * BYTES))?;
                held.push(command_buffer);
            }
            Ok((held, calls))
        })?;
        let done: Vec<_> = held.iter().map(|held| completion_channel(held)).collect();
        for held in &held {
            held.commit();
        }
        std::thread::sleep(SETTLING);
        let all = [
            (NOTHING, &of_nothing),
            (UNCOMMITTED, &of_uncommitted),
            (TWO_QUEUES, &of_two),
            (TEXTURE, &of_texture),
        ];
        let mut facts = Facts::new();
        for (name, calls) in all {
            facts = facts.truth(format!("{name}/called-while-held"), calls.came_already());
        }
        autoreleasepool(|_| drop((kept, uncommitted, texture)));
        let [first, second] = events;
        drop(first);
        facts = facts.value("queue/0/status", settled(&done[0], &held[0]).value());
        for (name, calls) in [all[0], all[1], all[3]] {
            facts = facts.truth(format!("{name}/called-once-let-go"), calls.came(BOUND));
        }
        facts = facts.truth(
            format!("{TWO_QUEUES}/called-after-the-first"),
            of_two.came(SETTLING),
        );
        drop(second);
        facts = facts
            .value("queue/1/status", settled(&done[1], &held[1]).value())
            .truth(
                format!("{TWO_QUEUES}/called-once-let-go"),
                of_two.came(BOUND),
            );
        std::thread::sleep(SETTLING);
        for (name, calls) in all {
            facts = facts.truth(format!("{name}/called-again"), calls.came_already());
        }
        Ok(facts.words("words", &words_of(&out, 2 * WORDS)))
    }

    /// [`MemoryProbe::AtEvents`].
    fn at_events(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let out = self.shared_words(&[], AT_EVENTS.len() * WORDS)?;
        let shared = self.shared_words(&[], 2 * WORDS)?;
        let options =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeWriteCombined;
        let combined: Buffer = self.probe_buffer(BYTES as u64, options)?;
        let pages = own_pages()?;
        let (no_copy, _calls) = self.no_copy(&pages)?;
        let (told, gate) = (self.held_event()?, self.held_event()?);
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let from = (&given, 0);
        one_dispatch(&command_buffer, &state, (&shared, 0), from, STEPS[0])?;
        let to = (&no_copy, WRITTEN_BY_KERNEL);
        one_dispatch(&command_buffer, &state, to, from, STEPS[1])?;
        command_buffer.encodeSignalEvent_value(ProtocolObject::from_ref(&*told.0), 1);
        command_buffer.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate.0), 1);
        let read = [(&shared, BYTES), (&no_copy, WRITTEN_AFTER), (&combined, 0)];
        for (at, from) in read.into_iter().enumerate() {
            one_dispatch(&command_buffer, &state, (&out, at * BYTES), from, [1, 0])?;
        }
        let done = completion_channel(&command_buffer);
        command_buffer.commit();
        let signalled = (told.0).waitUntilSignaledValue_timeoutMS(1, BOUND.as_millis() as u64);
        let kernel = pages.bytes()[WRITTEN_BY_KERNEL..WRITTEN_BY_KERNEL + BYTES].to_vec();
        let mut facts = Facts::new()
            .truth("signalled", signalled)
            .words("at-the-signal/shared", &words_of(&shared, WORDS))
            .bytes("at-the-signal/no-copy", kernel);
        let [of_shared, of_pages, of_combined] = AT_EVENTS.map(|(_, first)| ramp(first, WORDS));
        write_words(&shared, BYTES, &of_shared);
        put(&pages, WRITTEN_AFTER, &of_pages);
        write_words(&combined, 0, &of_combined);
        drop(gate);
        facts = facts.value("status", settled(&done, &command_buffer).value());
        let read = words_of(&out, AT_EVENTS.len() * WORDS);
        for ((name, _), words) in AT_EVENTS.iter().zip(read.chunks(WORDS)) {
            facts = facts.words(format!("behind-the-wait/{name}"), words);
        }
        Ok(facts)
    }

    /// [`MemoryProbe::InTurn`].
    fn no_copy_in_turn(&self, library: Handle) -> Answer<Facts> {
        let queues = [new_queue(&self.device)?, new_queue(&self.device)?];
        let state = self.state_named(library, "apr_words")?;
        let out = self.shared_words(&[], WORDS)?;
        let pages = own_pages()?;
        let (first, _calls) = self.no_copy(&pages)?;
        let (second, _calls_too) = self.no_copy(&pages)?;
        let buffers = [first, second];
        put(&pages, TURNS[0], &ramp(1, WORDS));
        let mut facts = Facts::new();
        for (at, k) in STEPS.into_iter().enumerate() {
            let command_buffer: CommandBuffer = command_buffer_of(&queues[at % 2])?;
            let buffer = &buffers[at % 2];
            let (to, from) = ((buffer, TURNS[at + 1]), (buffer, TURNS[at]));
            one_dispatch(&command_buffer, &state, to, from, k)?;
            let status = run(&command_buffer);
            let words = pages.bytes()[TURNS[at + 1]..TURNS[at + 1] + BYTES].to_vec();
            facts = facts
                .value(format!("turn/{at}/status"), status.value())
                .bytes(format!("turn/{at}/words"), words);
        }
        put(&pages, TURNS[3], &ramp(5_000, WORDS));
        let command_buffer: CommandBuffer = command_buffer_of(&queues[1])?;
        let from = (&buffers[1], TURNS[3]);
        one_dispatch(&command_buffer, &state, (&out, 0), from, [1, 0])?;
        Ok((facts.value("host/status", run(&command_buffer).value()))
            .words("host/words", &words_of(&out, WORDS)))
    }

    /// [`MemoryProbe::MappedAnew`].
    fn mapped_anew(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apr_words")?;
        let pages = own_pages()?;
        let mut facts = Facts::new();
        for round in 0..MAPPINGS {
            let out = self.shared_words(&[], 2 * WORDS)?;
            // The pages' last bytes stay the mapping's own pattern: nothing writes them.
            put(&pages, 0, &ramp(1_000 * (round as u32 + 1), WORDS));
            let (status, calls) = autoreleasepool(|_| {
                let (buffer, calls) = self.no_copy(&pages)?;
                let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
                one_dispatch(&command_buffer, &state, (&out, 0), (&buffer, 0), [1, 0])?;
                copy_words(&command_buffer, (&buffer, COPIED), (&out, BYTES))?;
                Ok((run(&command_buffer), calls))
            })?;
            let given_back = calls.came(BOUND);
            let words = words_of(&out, 2 * WORDS);
            facts = facts
                .value(format!("mapping/{round}/status"), status.value())
                .words(format!("mapping/{round}/written"), &words[..WORDS])
                .words(format!("mapping/{round}/as-mapped"), &words[WORDS..])
                .truth(format!("mapping/{round}/given-back"), given_back);
            if !given_back {
                // The buffer may still be over the pages, so they stay as they are.
                return Ok(facts);
            }
            // SAFETY: the one buffer over the pages is gone, as its deallocator said.
            if !unsafe { pages.mapped_anew(PATTERN ^ (round as u8 + 1)) } {
                return Err(Failure::named("MmapFailed", "at the same address"));
            }
        }
        Ok(facts)
    }

    /// [`MemoryProbe::ReplaceRegion`].
    fn replaced_ahead(&self, library: Handle) -> Answer<Facts> {
        let queues = [new_queue(&self.device)?, new_queue(&self.device)?];
        let state = self.state_named(library, "apr_texels")?;
        let texture = self.read_texture_of(MTLStorageMode::Shared)?;
        let mut facts = Facts::new();
        for (name, region, first) in [
            ("whole", square(0, SIDE), 0),
            ("part", square(PART_AT, PART_SIDE), 101),
        ] {
            let mut source = texels(first);
            replace(&texture, region, &source);
            source.fill(SPOILT);
            std::hint::black_box(&mut source);
            facts = facts.bytes(format!("{name}/get-bytes"), get(&texture));
            let out = self.shared_words(&[], 2 * WORDS)?;
            let mut made: Vec<CommandBuffer> = Vec::new();
            for (at, queue) in queues.iter().enumerate() {
                let command_buffer: CommandBuffer = command_buffer_of(queue)?;
                read_texels(&command_buffer, &state, &texture, &out, at * BYTES)?;
                made.push(command_buffer);
            }
            let done: Vec<_> = made.iter().map(|made| completion_channel(made)).collect();
            made.iter().for_each(|made| made.commit());
            for (at, (made, done)) in made.iter().zip(&done).enumerate() {
                let status = settled(done, made).value();
                facts = facts.value(format!("{name}/queue/{at}/status"), status);
            }
            let read = words_of(&out, 2 * WORDS);
            facts = facts
                .words(format!("{name}/queue/0/texels"), &read[..WORDS])
                .words(format!("{name}/queue/1/texels"), &read[WORDS..]);
        }
        Ok(facts)
    }

    /// [`MemoryProbe::WhileHeld`].
    fn while_held(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apr_texels")?;
        let read = self.read_texture_of(MTLStorageMode::Shared)?;
        let other = self.read_texture_of(MTLStorageMode::Shared)?;
        let out = self.shared_words(&[], WORDS)?;
        replace(&read, square(0, SIDE), &texels(0));
        let event = self.held_event()?;
        let held: CommandBuffer = command_buffer_of(&queue)?;
        held.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event.0), 1);
        read_texels(&held, &state, &read, &out, 0)?;
        let done = completion_channel(&held);
        held.commit();
        let of_read = get(&read);
        replace(&other, square(0, SIDE), &texels(50));
        let of_other = get(&other);
        let waited = status_word(held.status()) != COMPLETED;
        drop(event);
        let status = settled(&done, &held);
        Ok(Facts::new()
            .truth("the-command-buffer-still-waited", waited)
            .bytes("get-bytes/of-the-texture-it-reads", of_read)
            .bytes("get-bytes/of-the-one-replaced-meanwhile", of_other)
            .value("status", status.value())
            .words("texels", &words_of(&out, WORDS)))
    }

    /// [`MemoryProbe::TextureAtEvents`].
    fn texture_at_events(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apr_texels")?;
        let bytes: Buffer = self.shared_words(&[], OVER_ROW * SIDE as usize / 4)?;
        let write = |round: usize| {
            for (row, texels) in over_texels(round).chunks(ROW as usize).enumerate() {
                // The rounds' own rows hold what the command buffer filled them with.
                if round == 0 || !(1..=round).contains(&row) {
                    write_bytes(&bytes, row * OVER_ROW, texels);
                }
            }
        };
        write(0);
        let descriptor = described(MTLStorageMode::Shared, MTLTextureUsage::ShaderRead);
        let texture: Texture = bytes
            .newTextureWithDescriptor_offset_bytesPerRow(&descriptor, 0, OVER_ROW)
            .ok_or_else(|| Failure::named("NewTextureOfBuffer", "returned nil"))?;
        let out = self.shared_words(&[], (OVER_ROUNDS + 1) * WORDS)?;
        let event = || {
            (self.device.newSharedEvent())
                .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))
        };
        let (told, gate) = (event()?, event()?);
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        read_texels(&command_buffer, &state, &texture, &out, 0)?;
        for round in 1..=OVER_ROUNDS {
            let blit = blit_encoder(&command_buffer)?;
            let row = NSRange::new(round * OVER_ROW, ROW as usize);
            blit.fillBuffer_range_value(&bytes, row, FILL);
            blit.endEncoding();
            command_buffer.encodeSignalEvent_value(ProtocolObject::from_ref(&*told), round as u64);
            command_buffer.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), round as u64);
            read_texels(&command_buffer, &state, &texture, &out, round * BYTES)?;
        }
        let done = completion_channel(&command_buffer);
        command_buffer.commit();
        let mut facts = Facts::new();
        for round in 1..=OVER_ROUNDS {
            let signalled =
                told.waitUntilSignaledValue_timeoutMS(round as u64, BOUND.as_millis() as u64);
            let words = words_of(&bytes, OVER_ROW * (round + 1) / 4);
            let row = &words[OVER_ROW * round / 4..][..SIDE as usize];
            facts = facts
                .truth(format!("round/{round}/signalled"), signalled)
                .words(format!("round/{round}/filled"), row);
            write(round);
            gate.setSignaledValue(round as u64);
        }
        facts = facts.value("status", settled(&done, &command_buffer).value());
        let read = words_of(&out, (OVER_ROUNDS + 1) * WORDS);
        for (round, texels) in read.chunks(WORDS).enumerate() {
            facts = facts.words(format!("round/{round}/texels"), texels);
        }
        Ok(facts)
    }

    /// [`MemoryProbe::ManagedTexture`].
    fn managed_texture(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let state = self.state_named(library, "apr_texels")?;
        let texture = self.read_texture_of(MTLStorageMode::Managed)?;
        let given = self.shared_words(&[], WORDS)?;
        write_bytes(&given, 0, &texels(77));
        let read = |name: &str, facts: Facts| -> Answer<Facts> {
            let out = self.shared_words(&[], WORDS)?;
            let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
            read_texels(&command_buffer, &state, &texture, &out, 0)?;
            let status = run(&command_buffer);
            Ok((facts.value(format!("{name}/status"), status.value()))
                .words(format!("{name}/kernel"), &words_of(&out, WORDS)))
        };
        replace(&texture, square(0, SIDE), &texels(0));
        let facts = read("replaced", Facts::new())?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let blit = blit_encoder(&command_buffer)?;
        // SAFETY: the buffer holds the rows, and the region is the texture's lower half.
        unsafe {
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &given,
                0,
                ROW as usize,
                0,
                size([SIDE, LOWER.end - LOWER.start, 1]),
                &texture,
                0,
                0,
                MTLOrigin { x: 0, y: LOWER.start as usize, z: 0 },
            );
        }
        let resource: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*texture);
        blit.synchronizeResource(resource);
        blit.endEncoding();
        let status = run(&command_buffer);
        let facts = (facts.value("synchronized/status", status.value()))
            .bytes("synchronized/get-bytes", get(&texture));
        replace(&texture, square(PART_AT, PART_SIDE), &texels(200));
        let facts = facts.bytes("part-replaced/get-bytes", get(&texture));
        read("part-replaced", facts)
    }
}
