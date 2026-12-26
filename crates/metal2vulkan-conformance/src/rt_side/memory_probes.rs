//! The rt side of [`crate::case::Side::memory_probe`] ([`crate::memory_probes`]): the runtime's
//! imports of host memory, whose release is Metal's deallocator, and its textures' host calls.
//!
//! The program that uses metal2vulkan-runtime holds a no-copy buffer's block beside the buffer, so
//! its release of the buffer is the drop of both.

use super::api_probes::{compute, run, words_dispatch, words_of, write_bytes, write_words};
use super::events::{fill, of_rt, settled, status, Raise};
use super::RtSide;
use crate::api_probes::{chain_words, ramp, Facts, BOUND, SETTLING};
use crate::case::{Answer, Failure, Handle};
use crate::event_orders::{Status, COMPLETED, COMPLETION};
use crate::host_pages::HostPages;
use crate::memory_probes::{
    over_texels, read_grid, read_words, texels, written, Calls, MemoryProbe, AT_EVENTS, BYTES,
    COPIED, FILL, FILLED, GROUP, LOWER, MAPPINGS, NOTHING, OVER_ROUNDS, OVER_ROW, PAGES, PART_AT,
    PART_SIDE, PATTERN, READERS, READ_ACROSS, READ_DRAWN, READ_FIRST, READ_GRID, READ_LAST,
    READ_ROUNDS, ROW, SIDE, SPOILT, STEPS, TEXTURE, TURNS, TWO_QUEUES, UNCOMMITTED, WORDS,
    WRITTEN_AFTER, WRITTEN_BY_KERNEL,
};
use metal2vulkan_runtime as rt;
use std::sync::{mpsc, Arc};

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
fn described(storage: rt::StorageMode, usage: rt::TextureUsage) -> rt::TextureDescriptor {
    let mut descriptor = rt::TextureDescriptor::new(
        rt::TextureType::Type2D,
        rt::PixelFormat::RGBA8Unorm,
        SIDE,
        SIDE,
    );
    descriptor.usage = usage;
    descriptor.storage_mode = storage;
    descriptor
}

/// The region of a texture `extent` texels a side from `[at, at]`.
fn square(at: u32, extent: u32) -> rt::Region {
    rt::Region {
        origin: [at, at, 0],
        size: [extent, extent, 1],
    }
}

/// `replaceRegion:mipmapLevel:withBytes:bytesPerRow:` of `region` from `bytes`, rows [`ROW`] bytes
/// apart.
fn replace(texture: &rt::Texture, region: rt::Region, bytes: &[u8]) -> Answer<()> {
    (texture.replace_region(region, 0, 0, bytes.into(), ROW, 0)).map_err(of_rt)
}

/// `getBytes:bytesPerRow:fromRegion:mipmapLevel:` of the whole texture.
fn get(texture: &rt::Texture) -> Answer<Vec<u8>> {
    let mut bytes = vec![0; BYTES];
    (texture.get_bytes(&mut bytes, ROW, 0, square(0, SIDE), 0, 0)).map_err(of_rt)?;
    Ok(bytes)
}

/// One encoder of `command_buffer` in which `state`, `apr_texels`, writes `texture`'s texels to
/// `out` from byte `at`.
fn read_texels(
    command_buffer: &rt::CommandBuffer,
    state: &rt::ComputePipelineState,
    texture: &rt::Texture,
    out: &rt::Buffer,
    at: usize,
) -> Answer<()> {
    let mut encoder = compute(command_buffer, rt::DispatchType::Serial, state)?;
    encoder.set_texture(Some(texture), 0).map_err(of_rt)?;
    (encoder.set_buffer(Some(out), at as u64, 0)).map_err(of_rt)?;
    let side = [SIDE, SIDE, 1];
    encoder.dispatch_threads(side, side).map_err(of_rt)?;
    encoder.end_encoding();
    Ok(())
}

/// One encoder of `command_buffer` with one `apr_words` dispatch of 64 threads.
fn one_dispatch(
    command_buffer: &rt::CommandBuffer,
    state: &rt::ComputePipelineState,
    to: (&rt::Buffer, usize),
    from: (&rt::Buffer, usize),
    k: [u32; 2],
) -> Answer<()> {
    let mut encoder = compute(command_buffer, rt::DispatchType::Serial, state)?;
    words_dispatch(&mut encoder, to, from, k, WORDS)?;
    encoder.end_encoding();
    Ok(())
}

/// One blit encoder of `command_buffer` that copies 64 words.
fn copy_words(
    command_buffer: &rt::CommandBuffer,
    (from, from_at): (&rt::Buffer, usize),
    (to, to_at): (&rt::Buffer, usize),
) -> Answer<()> {
    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
    (blit.copy_from_buffer_to_buffer(from, from_at as u64, to, to_at as u64, BYTES as u64))
        .map_err(of_rt)?;
    blit.end_encoding();
    Ok(())
}

/// A no-copy buffer as the program that uses metal2vulkan-runtime holds it: the buffer and its
/// block.
struct NoCopy {
    buffer: rt::Buffer,
    _block: rt::Block,
}

impl RtSide<'_> {
    /// [`crate::case::Side::memory_probe`].
    pub(super) fn answer_memory(&mut self, probe: MemoryProbe, library: Handle) -> Answer<Facts> {
        match probe {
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
        }
    }

    /// A no-copy buffer over all of `pages`, and its release's calls. The release holds the pages,
    /// so they stay mapped while the runtime keeps the import, whatever the probe does.
    fn no_copy(&self, pages: &Arc<HostPages>) -> Answer<(NoCopy, Calls)> {
        let device = &self.on.device;
        let (sender, calls) = mpsc::channel();
        let own = Arc::clone(pages);
        let release: Box<dyn FnOnce() + Send> = Box::new(move || {
            drop(own);
            let _ = sender.send(());
        });
        let length = pages.length() as u64;
        // SAFETY: the pages are this side's own mapping, readable and writable, which the release
        // holds until it runs.
        let imported = unsafe { device.import_host_memory(pages.pointer(), length, Some(release)) };
        let (block, _) = imported.map_err(|error| self.on.failure(&error))?;
        let buffer = (device.new_buffer(block.id, 0, length, None)).map_err(of_rt)?;
        let made = NoCopy {
            buffer,
            _block: block,
        };
        Ok((made, Calls(calls)))
    }

    /// An 8x8 texture a kernel reads.
    fn read_texture_of(&self, storage: rt::StorageMode) -> Answer<rt::Texture> {
        let index = self.on.next_index(rt::IndexClass::Texture);
        let descriptor = described(storage, rt::TextureUsage::SHADER_READ);
        (self.on.device.new_texture(&descriptor, Some(index))).map_err(of_rt)
    }

    /// The pipeline of the rectangle and its colour.
    pub(super) fn rectangle(&self, library: Handle) -> Answer<rt::RenderPipelineState> {
        let on = self.on;
        let mut descriptor = rt::RenderPipelineDescriptor::new(self.kernel(library, "apr_rect")?);
        descriptor.fragment = Some(self.kernel(library, "apr_colour")?);
        descriptor.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(
            rt::PixelFormat::RGBA8Unorm,
        ));
        (on.device)
            .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))
    }

    /// [`MemoryProbe::GpuReads`].
    fn gpu_reads(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let words = self.state_named(library, "apr_words")?;
        let texels = self.state_named(library, "apr_texels")?;
        let drawing = self.rectangle(library)?;
        let usage = rt::TextureUsage::RENDER_TARGET | rt::TextureUsage::SHADER_READ;
        let index = self.on.next_index(rt::IndexClass::Texture);
        let target = described(rt::StorageMode::Private, usage);
        let target = (self.on.device.new_texture(&target, Some(index))).map_err(of_rt)?;
        let pages = own_pages()?;
        let write = |round: usize| {
            for (at, words) in read_words(round) {
                put(&pages, at, &words);
            }
            put(&pages, READ_DRAWN, &chain_words(round));
            put(&pages, READ_GRID, &read_grid(round));
        };
        write(0);
        let (made, _calls) = self.no_copy(&pages)?;
        let buffer = &made.buffer;
        let own = buffer.contents() == Some(pages.pointer());
        let mut facts = Facts::new()
            .truth("contents-are-the-pages", own)
            .count("length", buffer.length());
        for round in 0..READ_ROUNDS {
            let out = self.shared_words(&[], READERS.len() * WORDS)?;
            let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &words)?;
            let first = (buffer, READ_FIRST);
            words_dispatch(&mut encoder, (&out, 0), first, [1, 0], WORDS)?;
            let last = (buffer, READ_LAST);
            words_dispatch(&mut encoder, (&out, BYTES), last, [1, 0], WORDS)?;
            (encoder.set_buffer(Some(&out), 3 * BYTES as u64, 0)).map_err(of_rt)?;
            (encoder.set_buffer(Some(buffer), READ_FIRST as u64, 1)).map_err(of_rt)?;
            encoder
                .dispatch_threadgroups_with_indirect_buffer(buffer, READ_GRID as u64, [GROUP, 1, 1])
                .map_err(of_rt)?;
            encoder.end_encoding();
            copy_words(&command_buffer, (buffer, READ_ACROSS), (&out, 2 * BYTES))?;
            let mut pass = rt::RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(target.clone());
            pass.color_attachments[0].load_action = rt::LoadAction::Clear;
            pass.color_attachments[0].clear_color = rt::ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            };
            pass.color_attachments[0].store_action = rt::StoreAction::Store;
            let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
            encoder.set_render_pipeline_state(&drawing).map_err(of_rt)?;
            let drawn = READ_DRAWN as u64;
            (encoder.set_vertex_buffer(Some(buffer), drawn, 0)).map_err(of_rt)?;
            (encoder.set_fragment_buffer(Some(buffer), drawn + 16, 0)).map_err(of_rt)?;
            // The host writes what it reads behind it.
            self.pieces_wait(round > 0);
            self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
            (encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, 6, 1, 0)).map_err(of_rt)?;
            encoder.end_encoding();
            read_texels(&command_buffer, &texels, &target, &out, 4 * BYTES)?;
            if round > 0 {
                write(round);
            }
            self.pieces_go()?;
            facts = facts.value(
                format!("round/{round}/status"),
                run(&command_buffer)?.value(),
            );
            let read = words_of(&out, READERS.len() * WORDS)?;
            for (reader, words) in READERS.iter().zip(read.chunks(WORDS)) {
                facts = facts.words(format!("round/{round}/{reader}"), words);
            }
        }
        Ok(facts)
    }

    /// [`MemoryProbe::GpuWrites`].
    fn gpu_writes(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let pages = own_pages()?;
        let (made, _calls) = self.no_copy(&pages)?;
        let buffer = &made.buffer;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let to = (buffer, WRITTEN_BY_KERNEL);
        one_dispatch(&command_buffer, &state, to, (&given, 0), STEPS[0])?;
        let filled = FILLED.start as u64..FILLED.end as u64;
        fill(&command_buffer, buffer, filled, FILL)?;
        copy_words(&command_buffer, (&given, 0), (buffer, COPIED))?;
        let (sender, seen) = mpsc::channel();
        let own = Arc::clone(&pages);
        command_buffer
            .add_completed_handler(move |_: &rt::CommandBuffer| {
                let _ = sender.send(own.bytes().to_vec());
            })
            .map_err(of_rt)?;
        let mut facts = Facts::new().value("status", run(&command_buffer)?.value());
        let seen = seen.recv_timeout(BOUND).ok();
        facts = facts.truth("completed-handler/ran", seen.is_some());
        if let Some(seen) = seen {
            facts = written(facts, "in-the-completed-handler", &seen);
        }
        facts = written(facts, "after-completion", pages.bytes());
        put(&pages, WRITTEN_BY_KERNEL, &ramp(9_000, WORDS));
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let (to, from) = ((buffer, WRITTEN_AFTER), (buffer, WRITTEN_BY_KERNEL));
        one_dispatch(&command_buffer, &state, to, from, STEPS[1])?;
        let status = run(&command_buffer)?;
        let after = pages.bytes()[WRITTEN_AFTER..WRITTEN_AFTER + BYTES].to_vec();
        Ok((facts.value("second/status", status.value())).bytes("second/kernel", after))
    }

    /// [`MemoryProbe::Holders`].
    fn holders(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "apr_words")?;
        let queues = [self.own_queue()?, self.own_queue()?];
        let out = self.shared_words(&[], 2 * WORDS)?;
        let own = || {
            let pages = own_pages()?;
            put(&pages, 0, &ramp(1, WORDS));
            self.no_copy(&pages)
        };
        let (kept, of_nothing) = own()?;
        let (made, of_uncommitted) = own()?;
        let uncommitted = queues[0].command_buffer().map_err(of_rt)?;
        one_dispatch(&uncommitted, &state, (&out, 0), (&made.buffer, 0), [1, 0])?;
        drop(made);
        let (made, of_texture) = own()?;
        let index = self.on.next_index(rt::IndexClass::Texture);
        let descriptor = described(rt::StorageMode::Shared, rt::TextureUsage::SHADER_READ);
        let texture = (made.buffer.new_texture(&descriptor, Some(index), 0, 256)).map_err(of_rt)?;
        drop(made);
        let events = [
            self.on.device.new_shared_event().map_err(of_rt)?,
            self.on.device.new_shared_event().map_err(of_rt)?,
        ];
        let (made, of_two) = own()?;
        let mut held = Vec::new();
        for (at, queue) in queues.iter().enumerate() {
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            (command_buffer.encode_wait_for_event(events[at].as_event(), 1)).map_err(of_rt)?;
            copy_words(&command_buffer, (&made.buffer, 0), (&out, at * BYTES))?;
            held.push(command_buffer);
        }
        drop(made);
        let [first, second] = [Raise(&events[0]), Raise(&events[1])];
        for held in &held {
            held.commit().map_err(of_rt)?;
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
        drop((kept, uncommitted, texture));
        drop(first);
        facts = facts.value("queue/0/status", settled(&held[0], COMPLETION).value());
        for (name, calls) in [all[0], all[1], all[3]] {
            facts = facts.truth(format!("{name}/called-once-let-go"), calls.came(BOUND));
        }
        facts = facts.truth(
            format!("{TWO_QUEUES}/called-after-the-first"),
            of_two.came(SETTLING),
        );
        drop(second);
        facts = facts
            .value("queue/1/status", settled(&held[1], COMPLETION).value())
            .truth(
                format!("{TWO_QUEUES}/called-once-let-go"),
                of_two.came(BOUND),
            );
        std::thread::sleep(SETTLING);
        for (name, calls) in all {
            facts = facts.truth(format!("{name}/called-again"), calls.came_already());
        }
        Ok(facts.words("words", &words_of(&out, 2 * WORDS)?))
    }

    /// [`MemoryProbe::AtEvents`]. The runtime's Shared memory takes no CPU cache mode: a
    /// write-combined buffer is a Shared one.
    fn at_events(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let out = self.shared_words(&[], AT_EVENTS.len() * WORDS)?;
        let shared = self.shared_words(&[], 2 * WORDS)?;
        let combined = self.shared_words(&[], WORDS)?;
        let pages = own_pages()?;
        let (made, _calls) = self.no_copy(&pages)?;
        let no_copy = &made.buffer;
        let event = || self.on.device.new_shared_event().map_err(of_rt);
        let (told, gate) = (event()?, event()?);
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let from = (&given, 0);
        one_dispatch(&command_buffer, &state, (&shared, 0), from, STEPS[0])?;
        let to = (no_copy, WRITTEN_BY_KERNEL);
        one_dispatch(&command_buffer, &state, to, from, STEPS[1])?;
        (command_buffer.encode_signal_event(told.as_event(), 1)).map_err(of_rt)?;
        (command_buffer.encode_wait_for_event(gate.as_event(), 1)).map_err(of_rt)?;
        let read = [(&shared, BYTES), (no_copy, WRITTEN_AFTER), (&combined, 0)];
        for (at, from) in read.into_iter().enumerate() {
            one_dispatch(&command_buffer, &state, (&out, at * BYTES), from, [1, 0])?;
        }
        command_buffer.commit().map_err(of_rt)?;
        let raise = Raise(&gate);
        let signalled = told.wait_until_signaled_value(1, BOUND).map_err(of_rt)?;
        let kernel = pages.bytes()[WRITTEN_BY_KERNEL..WRITTEN_BY_KERNEL + BYTES].to_vec();
        let mut facts = Facts::new()
            .truth("signalled", signalled)
            .words("at-the-signal/shared", &words_of(&shared, WORDS)?)
            .bytes("at-the-signal/no-copy", kernel);
        let [of_shared, of_pages, of_combined] = AT_EVENTS.map(|(_, first)| ramp(first, WORDS));
        write_words(&shared, BYTES, &of_shared)?;
        put(&pages, WRITTEN_AFTER, &of_pages);
        write_words(&combined, 0, &of_combined)?;
        drop(raise);
        facts = facts.value("status", settled(&command_buffer, COMPLETION).value());
        let read = words_of(&out, AT_EVENTS.len() * WORDS)?;
        for ((name, _), words) in AT_EVENTS.iter().zip(read.chunks(WORDS)) {
            facts = facts.words(format!("behind-the-wait/{name}"), words);
        }
        Ok(facts)
    }

    /// [`MemoryProbe::InTurn`].
    fn no_copy_in_turn(&self, library: Handle) -> Answer<Facts> {
        let queues = [self.own_queue()?, self.own_queue()?];
        let state = self.state_named(library, "apr_words")?;
        let out = self.shared_words(&[], WORDS)?;
        let pages = own_pages()?;
        let (first, _calls) = self.no_copy(&pages)?;
        let (second, _calls_too) = self.no_copy(&pages)?;
        let buffers = [&first.buffer, &second.buffer];
        put(&pages, TURNS[0], &ramp(1, WORDS));
        let mut facts = Facts::new();
        for (at, k) in STEPS.into_iter().enumerate() {
            let command_buffer = queues[at % 2].command_buffer().map_err(of_rt)?;
            let buffer = buffers[at % 2];
            let (to, from) = ((buffer, TURNS[at + 1]), (buffer, TURNS[at]));
            one_dispatch(&command_buffer, &state, to, from, k)?;
            let status = run(&command_buffer)?;
            let words = pages.bytes()[TURNS[at + 1]..TURNS[at + 1] + BYTES].to_vec();
            facts = facts
                .value(format!("turn/{at}/status"), status.value())
                .bytes(format!("turn/{at}/words"), words);
        }
        put(&pages, TURNS[3], &ramp(5_000, WORDS));
        let command_buffer = queues[1].command_buffer().map_err(of_rt)?;
        let from = (buffers[1], TURNS[3]);
        one_dispatch(&command_buffer, &state, (&out, 0), from, [1, 0])?;
        Ok((facts.value("host/status", run(&command_buffer)?.value()))
            .words("host/words", &words_of(&out, WORDS)?))
    }

    /// [`MemoryProbe::MappedAnew`].
    fn mapped_anew(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_words")?;
        let pages = own_pages()?;
        let mut facts = Facts::new();
        for round in 0..MAPPINGS {
            let out = self.shared_words(&[], 2 * WORDS)?;
            // The pages' last bytes stay the mapping's own pattern: nothing writes them.
            put(&pages, 0, &ramp(1_000 * (round as u32 + 1), WORDS));
            let (made, calls) = self.no_copy(&pages)?;
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            let from = (&made.buffer, 0);
            one_dispatch(&command_buffer, &state, (&out, 0), from, [1, 0])?;
            copy_words(&command_buffer, (&made.buffer, COPIED), (&out, BYTES))?;
            let status = run(&command_buffer)?;
            drop((command_buffer, made));
            let given_back = calls.came(BOUND);
            let words = words_of(&out, 2 * WORDS)?;
            facts = facts
                .value(format!("mapping/{round}/status"), status.value())
                .words(format!("mapping/{round}/written"), &words[..WORDS])
                .words(format!("mapping/{round}/as-mapped"), &words[WORDS..])
                .truth(format!("mapping/{round}/given-back"), given_back);
            if !given_back {
                // The buffer may still be over the pages, so they stay as they are.
                return Ok(facts);
            }
            // SAFETY: the one import of the pages is freed, as its release said.
            if !unsafe { pages.mapped_anew(PATTERN ^ (round as u8 + 1)) } {
                return Err(Failure::named("MmapFailed", "at the same address"));
            }
        }
        Ok(facts)
    }

    /// [`MemoryProbe::ReplaceRegion`].
    fn replaced_ahead(&self, library: Handle) -> Answer<Facts> {
        let queues = [self.own_queue()?, self.own_queue()?];
        let state = self.state_named(library, "apr_texels")?;
        let texture = self.read_texture_of(rt::StorageMode::Shared)?;
        let mut facts = Facts::new();
        for (name, region, first) in [
            ("whole", square(0, SIDE), 0),
            ("part", square(PART_AT, PART_SIDE), 101),
        ] {
            let mut source = texels(first);
            replace(&texture, region, &source)?;
            source.fill(SPOILT);
            std::hint::black_box(&mut source);
            facts = facts.bytes(format!("{name}/get-bytes"), get(&texture)?);
            let out = self.shared_words(&[], 2 * WORDS)?;
            let mut made = Vec::new();
            for (at, queue) in queues.iter().enumerate() {
                let command_buffer = queue.command_buffer().map_err(of_rt)?;
                read_texels(&command_buffer, &state, &texture, &out, at * BYTES)?;
                made.push(command_buffer);
            }
            for made in &made {
                made.commit().map_err(of_rt)?;
            }
            for (at, made) in made.iter().enumerate() {
                let status = settled(made, COMPLETION).value();
                facts = facts.value(format!("{name}/queue/{at}/status"), status);
            }
            let read = words_of(&out, 2 * WORDS)?;
            facts = facts
                .words(format!("{name}/queue/0/texels"), &read[..WORDS])
                .words(format!("{name}/queue/1/texels"), &read[WORDS..]);
        }
        Ok(facts)
    }

    /// [`MemoryProbe::WhileHeld`].
    fn while_held(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_texels")?;
        let read = self.read_texture_of(rt::StorageMode::Shared)?;
        let other = self.read_texture_of(rt::StorageMode::Shared)?;
        let out = self.shared_words(&[], WORDS)?;
        replace(&read, square(0, SIDE), &texels(0))?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let held = queue.command_buffer().map_err(of_rt)?;
        (held.encode_wait_for_event(event.as_event(), 1)).map_err(of_rt)?;
        read_texels(&held, &state, &read, &out, 0)?;
        held.commit().map_err(of_rt)?;
        let raise = Raise(&event);
        // A call that waited for the command buffer would never return: after the bound the event
        // rises without it, and the answer says so.
        let (returned, returning) = mpsc::channel::<()>();
        let late = event.clone();
        let guard = std::thread::spawn(move || {
            if returning.recv_timeout(BOUND) == Err(mpsc::RecvTimeoutError::Timeout) {
                late.set_signaled_value(1);
            }
        });
        let of_read = get(&read)?;
        replace(&other, square(0, SIDE), &texels(50))?;
        let of_other = get(&other)?;
        let waited = status(&held) != Status::read(COMPLETED);
        drop(returned);
        let _ = guard.join();
        drop(raise);
        let status = settled(&held, COMPLETION);
        Ok(Facts::new()
            .truth("the-command-buffer-still-waited", waited)
            .bytes("get-bytes/of-the-texture-it-reads", of_read)
            .bytes("get-bytes/of-the-one-replaced-meanwhile", of_other)
            .value("status", status.value())
            .words("texels", &words_of(&out, WORDS)?))
    }

    /// [`MemoryProbe::TextureAtEvents`].
    fn texture_at_events(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_texels")?;
        let bytes = self.scratch(rt::MemoryClass::Shared, (OVER_ROW * SIDE as usize) as u64)?;
        let write = |round: usize| -> Answer<()> {
            for (row, texels) in over_texels(round).chunks(ROW as usize).enumerate() {
                // The rounds' own rows hold what the command buffer filled them with.
                if round == 0 || !(1..=round).contains(&row) {
                    write_bytes(&bytes, row * OVER_ROW, texels)?;
                }
            }
            Ok(())
        };
        write(0)?;
        let descriptor = described(rt::StorageMode::Shared, rt::TextureUsage::SHADER_READ);
        let index = self.on.next_index(rt::IndexClass::Texture);
        let texture = (bytes.new_texture(&descriptor, Some(index), 0, OVER_ROW as u64))
            .map_err(|error| Failure::of_rt(&error))?;
        let out = self.shared_words(&[], (OVER_ROUNDS + 1) * WORDS)?;
        let event = || self.on.device.new_shared_event().map_err(of_rt);
        let (told, gate) = (event()?, event()?);
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        read_texels(&command_buffer, &state, &texture, &out, 0)?;
        for round in 1..=OVER_ROUNDS {
            let row = (round * OVER_ROW) as u64;
            fill(&command_buffer, &bytes, row..row + ROW, FILL)?;
            (command_buffer.encode_signal_event(told.as_event(), round as u64)).map_err(of_rt)?;
            (command_buffer.encode_wait_for_event(gate.as_event(), round as u64)).map_err(of_rt)?;
            read_texels(&command_buffer, &state, &texture, &out, round * BYTES)?;
        }
        command_buffer.commit().map_err(of_rt)?;
        let host = || -> Answer<Facts> {
            let mut facts = Facts::new();
            for round in 1..=OVER_ROUNDS {
                let signalled =
                    (told.wait_until_signaled_value(round as u64, BOUND)).map_err(of_rt)?;
                let words = words_of(&bytes, OVER_ROW * (round + 1) / 4)?;
                let row = &words[OVER_ROW * round / 4..][..SIDE as usize];
                facts = facts
                    .truth(format!("round/{round}/signalled"), signalled)
                    .words(format!("round/{round}/filled"), row);
                write(round)?;
                gate.set_signaled_value(round as u64);
            }
            Ok(facts)
        };
        let facts = host();
        // The command buffer goes on wherever the host stopped.
        gate.set_signaled_value(OVER_ROUNDS as u64);
        let status = settled(&command_buffer, COMPLETION);
        let mut facts = facts?.value("status", status.value());
        let read = words_of(&out, (OVER_ROUNDS + 1) * WORDS)?;
        for (round, texels) in read.chunks(WORDS).enumerate() {
            facts = facts.words(format!("round/{round}/texels"), texels);
        }
        Ok(facts)
    }

    /// [`MemoryProbe::ManagedTexture`].
    fn managed_texture(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_texels")?;
        let texture = self.read_texture_of(rt::StorageMode::Managed)?;
        let given = self.shared_words(&[], WORDS)?;
        write_bytes(&given, 0, &texels(77))?;
        let read = |name: &str, facts: Facts| -> Answer<Facts> {
            let out = self.shared_words(&[], WORDS)?;
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            read_texels(&command_buffer, &state, &texture, &out, 0)?;
            let status = run(&command_buffer)?;
            Ok((facts.value(format!("{name}/status"), status.value()))
                .words(format!("{name}/kernel"), &words_of(&out, WORDS)?))
        };
        replace(&texture, square(0, SIDE), &texels(0))?;
        let facts = read("replaced", Facts::new())?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
        let layout = rt::BufferLayout {
            offset: 0,
            bytes_per_row: ROW,
            bytes_per_image: 0,
        };
        let place = rt::TexturePlace {
            slice: 0,
            level: 0,
            origin: [0, LOWER.start, 0],
        };
        let rows = [SIDE, LOWER.end - LOWER.start, 1];
        (blit.copy_from_buffer(&given, layout, rows, &texture, place)).map_err(of_rt)?;
        (blit.synchronize_resource(rt::Resource::Texture(&texture))).map_err(of_rt)?;
        blit.end_encoding();
        let status = run(&command_buffer)?;
        let facts = (facts.value("synchronized/status", status.value()))
            .bytes("synchronized/get-bytes", get(&texture)?);
        replace(&texture, square(PART_AT, PART_SIDE), &texels(200))?;
        let facts = facts.bytes("part-replaced/get-bytes", get(&texture)?);
        read("part-replaced", facts)
    }
}
