//! The rt side of [`crate::case::Side::resource_probe`] ([`crate::resource_probes`]), on the
//! runtime's heaps, addresses, resource IDs and compute encoders.
//!
//! The runtime takes no hazard-tracking mode: it orders every use of a resource it knows of, and
//! the fences and barriers a program states order the rest.

use super::api_probes::{compute, run, words_dispatch, words_of, write_bytes, write_words};
use super::events::{of_rt, settled, Raise};
use super::work::heap_of;
use super::RtSide;
use crate::api_probes::{ramp, Encoders, Facts, BOUND, SETTLING};
use crate::case::{Answer, Failure, Handle, Side};
use crate::event_orders::{Status, COMPLETION};
use crate::host_pages::HostPages;
use crate::resource_probes::{
    deallocated, held_bytes, link_bytes, ragged, written, InTurn, ResourceProbe, ADDED,
    BOUND_TEXEL, CONSTANTS, DEPTH, FILLED, HEAP_BYTES, HELD_BYTES, LAST_THREADS, LENGTHS, LINKS,
    MANAGED_ROUNDS, MANAGED_WORDS, OVERWRITERS, OVERWRITTEN, PAST_A_WIDTH, READ_TEXELS, ROUNDS,
    SECOND_RANGE, SHORT_DISPATCHES, SIDE, SLOT_FIRST, SLOT_NAMES, SLOT_WORDS, STEPS, TEXELS,
    UNBOUND_WORDS,
};
use crate::texture_query::Storage;
use metal2vulkan_runtime as rt;
use std::sync::{mpsc, Arc};

/// The whole of a probe's texture, as a grid and as a threadgroup.
const GRID: [u32; 3] = [SIDE, SIDE, 1];

/// A Private 8x8 texture of words a kernel reads and writes.
pub(super) fn word_texture() -> rt::TextureDescriptor {
    let mut descriptor = rt::TextureDescriptor::new(
        rt::TextureType::Type2D,
        rt::PixelFormat::R32Uint,
        SIDE,
        SIDE,
    );
    descriptor.usage = rt::TextureUsage::SHADER_READ | rt::TextureUsage::SHADER_WRITE;
    descriptor.storage_mode = rt::StorageMode::Private;
    descriptor
}

/// `words` as the bytes `setBytes:` copies.
fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The constant pair at slot 0, a thread a texel.
pub(super) fn over_the_texels(encoder: &mut rt::ComputeCommandEncoder, k: [u32; 2]) -> Answer<()> {
    encoder.set_bytes(&bytes_of(&k), 0).map_err(of_rt)?;
    encoder.dispatch_threads(GRID, GRID).map_err(of_rt)
}

/// The dispatch that reads `texture` into `out` from byte `at`, its pipeline set.
pub(super) fn bind_texels(
    encoder: &mut rt::ComputeCommandEncoder,
    texture: &rt::Texture,
    out: &rt::Buffer,
    at: usize,
) -> Answer<()> {
    encoder.set_texture(Some(texture), 0).map_err(of_rt)?;
    (encoder.set_buffer(Some(out), at as u64, 0)).map_err(of_rt)?;
    encoder.dispatch_threads(GRID, GRID).map_err(of_rt)
}

/// The three kernels a heap's resources are written and read with.
struct HeapKernels {
    fill: rt::ComputePipelineState,
    texels: rt::ComputePipelineState,
    words: rt::ComputePipelineState,
}

/// What a probe places in a heap, and the heap's block, which the program holds as long.
struct Placed {
    textures: [rt::Texture; 2],
    buffer: rt::Buffer,
    _heap: rt::Block,
}

impl HeapKernels {
    /// Write resource `at` (0 and 1 are the textures, 2 is the buffer) with `k`.
    fn write(
        &self,
        encoder: &mut rt::ComputeCommandEncoder,
        placed: &Placed,
        at: usize,
        k: [u32; 2],
        given: &rt::Buffer,
    ) -> Answer<()> {
        let Some(texture) = placed.textures.get(at) else {
            (encoder.set_compute_pipeline_state(&self.words)).map_err(of_rt)?;
            return words_dispatch(encoder, (&placed.buffer, 0), (given, 0), k, TEXELS);
        };
        (encoder.set_compute_pipeline_state(&self.fill)).map_err(of_rt)?;
        encoder.set_texture(Some(texture), 0).map_err(of_rt)?;
        over_the_texels(encoder, k)
    }

    /// Read resource `at` into `out` from byte `out_at`.
    fn read(
        &self,
        encoder: &mut rt::ComputeCommandEncoder,
        placed: &Placed,
        at: usize,
        (out, out_at): (&rt::Buffer, usize),
    ) -> Answer<()> {
        let Some(texture) = placed.textures.get(at) else {
            (encoder.set_compute_pipeline_state(&self.words)).map_err(of_rt)?;
            let from = (&placed.buffer, 0);
            return words_dispatch(encoder, (out, out_at), from, [1, 0], TEXELS);
        };
        (encoder.set_compute_pipeline_state(&self.texels)).map_err(of_rt)?;
        bind_texels(encoder, texture, out, out_at)
    }
}

impl RtSide<'_> {
    /// [`crate::case::Side::resource_probe`].
    pub(super) fn answer_resource_probe(
        &mut self,
        probe: ResourceProbe,
        library: Handle,
    ) -> Answer<Facts> {
        match probe {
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
        }
    }

    fn heap_kernels(&self, library: Handle) -> Answer<HeapKernels> {
        Ok(HeapKernels {
            fill: self.state_named(library, "arp_fill")?,
            texels: self.state_named(library, "arp_texels")?,
            words: self.state_named(library, "arp_words")?,
        })
    }

    /// The Private texture of words of the device's own memory.
    pub(super) fn own_word_texture(&self) -> Answer<rt::Texture> {
        let index = self.on.next_index(rt::IndexClass::Texture);
        (self.on.device.new_texture(&word_texture(), Some(index))).map_err(of_rt)
    }

    /// Two textures and a buffer of 64 words in a heap, `apart` or over the same bytes.
    fn placed(&self, apart: bool) -> Answer<Placed> {
        let device = &self.on.device;
        let descriptor = word_texture();
        let texture = (device.heap_texture_size_and_align(&descriptor)).map_err(of_rt)?;
        let length = 4 * TEXELS as u64;
        let buffer = device.heap_buffer_size_and_align(length, 0);
        let step = texture.size.next_multiple_of(texture.align);
        let at = match apart {
            true => [0, step, (2 * step).next_multiple_of(buffer.align)],
            false => [0; 3],
        };
        let end = (at[1] + texture.size).max(at[2] + buffer.size);
        let (block, range) = heap_of(self.on, end, Storage::Private)?;
        let made = |at: u64| {
            let index = self.on.next_index(rt::IndexClass::Texture);
            (device.new_heap_texture(&descriptor, Some(index), range, at)).map_err(of_rt)
        };
        Ok(Placed {
            textures: [made(at[0])?, made(at[1])?],
            buffer: (device.new_heap_buffer(range, at[2], length)).map_err(of_rt)?,
            _heap: block,
        })
    }

    /// [`ResourceProbe::HeapPlaces`].
    fn heap_places(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let kernels = self.heap_kernels(library)?;
        let placed = self.placed(true)?;
        let given = self.shared_words(&ramp(1, TEXELS), TEXELS)?;
        let out = self.shared_words(&[], 3 * TEXELS)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &kernels.fill)?;
        for at in 0..3 {
            kernels.write(&mut encoder, &placed, at, written(0, at), &given)?;
        }
        kernels.write(&mut encoder, &placed, 0, written(1, 0), &given)?;
        for at in 0..3 {
            kernels.read(&mut encoder, &placed, at, (&out, 4 * TEXELS * at))?;
        }
        encoder.end_encoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer)?.value())
            .words("words", &words_of(&out, 3 * TEXELS)?))
    }

    /// [`ResourceProbe::HeapAliases`].
    fn heap_aliases(&self, library: Handle, in_turn: InTurn) -> Answer<Facts> {
        let queues = [self.own_queue()?, self.own_queue()?];
        let kernels = self.heap_kernels(library)?;
        let placed = self.placed(false)?;
        let given = self.shared_words(&ramp(1, TEXELS), TEXELS)?;
        let steps = 3 * ROUNDS;
        let out = self.shared_words(&[], steps * TEXELS)?;
        let fence = self.on.device.new_fence();
        let event = self.on.device.new_event().map_err(of_rt)?;
        let by_event = in_turn == InTurn::TwoQueues;
        let mut made: Vec<rt::CommandBuffer> = Vec::new();
        for step in 0..steps {
            if step == 0 || in_turn != InTurn::OneQueue(Encoders::OfOne) {
                let queue = if by_event {
                    &queues[step % 2]
                } else {
                    &queues[0]
                };
                made.push(queue.command_buffer().map_err(of_rt)?);
            }
            let command_buffer = made.last().expect("one was made above");
            if by_event && step > 0 {
                (command_buffer.encode_wait_for_event(&event, step as u64)).map_err(of_rt)?;
            }
            let concurrent = rt::DispatchType::Concurrent;
            let mut encoder = compute(command_buffer, concurrent, &kernels.fill)?;
            if !by_event && step > 0 {
                encoder.wait_for_fence(&fence).map_err(of_rt)?;
            }
            let (round, at) = (step / 3, step % 3);
            kernels.write(&mut encoder, &placed, at, written(round, at), &given)?;
            encoder.memory_barrier();
            kernels.read(&mut encoder, &placed, at, (&out, 4 * TEXELS * step))?;
            if !by_event {
                encoder.update_fence(&fence).map_err(of_rt)?;
            }
            encoder.end_encoding();
            if by_event {
                (command_buffer.encode_signal_event(&event, step as u64 + 1)).map_err(of_rt)?;
            }
        }
        let (last, ahead) = made.split_last().expect("one was made above");
        for command_buffer in ahead {
            command_buffer.commit().map_err(of_rt)?;
        }
        Ok(Facts::new()
            .value("status", run(last)?.value())
            .words("words", &words_of(&out, steps * TEXELS)?))
    }

    /// Run a command buffer `encode` fills, held behind a shared event while `meanwhile` runs, and
    /// answer its status and what `meanwhile` answered.
    fn held_during<T>(
        &self,
        encode: impl FnOnce(&rt::CommandBuffer) -> Answer<()>,
        meanwhile: impl FnOnce() -> Answer<T>,
    ) -> Answer<(Status, T)> {
        let queue = self.own_queue()?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        (command_buffer.encode_wait_for_event(event.as_event(), 1)).map_err(of_rt)?;
        encode(&command_buffer)?;
        command_buffer.commit().map_err(of_rt)?;
        let raise = Raise(&event);
        let answer = meanwhile()?;
        drop(raise);
        Ok((settled(&command_buffer, COMPLETION), answer))
    }

    /// [`ResourceProbe::ReleasedInUse`].
    fn released_in_use(&self, library: Handle) -> Answer<Facts> {
        let out = self.shared_words(&[], 3 * TEXELS)?;
        let encode = |command_buffer: &rt::CommandBuffer| {
            let kernels = self.heap_kernels(library)?;
            let mut placed = self.placed(true)?;
            placed.textures[1] = self.own_word_texture()?;
            let given = self.shared_words(&ramp(1, TEXELS), TEXELS)?;
            let mut encoder = compute(command_buffer, rt::DispatchType::Serial, &kernels.fill)?;
            for at in 0..3 {
                kernels.write(&mut encoder, &placed, at, written(0, at), &given)?;
                kernels.read(&mut encoder, &placed, at, (&out, 4 * TEXELS * at))?;
            }
            encoder.end_encoding();
            Ok(())
        };
        let overwrite = || {
            for _ in 0..OVERWRITERS {
                self.shared_words(&[OVERWRITTEN; TEXELS], TEXELS)?;
            }
            Ok(())
        };
        let (status, ()) = self.held_during(encode, overwrite)?;
        Ok(Facts::new()
            .value("status", status.value())
            .words("words", &words_of(&out, 3 * TEXELS)?))
    }

    /// [`ResourceProbe::ArgumentBuffers`].
    fn argument_buffers(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let kernels = self.heap_kernels(library)?;
        let held = self.state_named(library, "arp_held")?;
        let hand_on = self.state_named(library, "arp_hand_on")?;
        let links = self.shared_words(&[], 4 * LINKS.len())?;
        write_bytes(&links, 0, &link_bytes(links.gpu_address()))?;
        let read = self.own_word_texture()?;
        let mut facts = Facts::new();
        for (way, added) in ADDED.into_iter().enumerate() {
            let to = self.own_word_texture()?;
            let out = self.shared_words(&[], TEXELS)?;
            let texels = self.shared_words(&[], TEXELS)?;
            let members = [
                out.gpu_address(),
                links.gpu_address(),
                read.gpu_resource_id().to_bits(),
                to.gpu_resource_id().to_bits(),
            ];
            let by_the_host = self.shared_words(&[], HELD_BYTES / 4)?;
            write_bytes(&by_the_host, 0, &held_bytes(members, added))?;
            let private = self.scratch(rt::MemoryClass::Private, HELD_BYTES as u64)?;
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            if way == 2 {
                let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                (blit.copy_from_buffer_to_buffer(&by_the_host, 0, &private, 0, HELD_BYTES as u64))
                    .map_err(of_rt)?;
                blit.end_encoding();
            }
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &kernels.fill)?;
            encoder.set_texture(Some(&read), 0).map_err(of_rt)?;
            over_the_texels(&mut encoder, READ_TEXELS)?;
            if way == 1 {
                (encoder.set_compute_pipeline_state(&hand_on)).map_err(of_rt)?;
                encoder.set_buffer(Some(&private), 0, 0).map_err(of_rt)?;
                (encoder.set_buffer(Some(&by_the_host), 0, 1)).map_err(of_rt)?;
                (encoder.dispatch_threads([1; 3], [1; 3])).map_err(of_rt)?;
            }
            encoder.set_compute_pipeline_state(&held).map_err(of_rt)?;
            let arguments = if way == 0 { &by_the_host } else { &private };
            encoder.set_buffer(Some(arguments), 0, 0).map_err(of_rt)?;
            // The runtime states no `MTLResourceUsageSample`: Metal's header calls it a read.
            for (resource, usage) in [
                (rt::Resource::Buffer(&out), rt::ResourceUsage::WRITE),
                (rt::Resource::Buffer(&links), rt::ResourceUsage::READ),
                (rt::Resource::Texture(&read), rt::ResourceUsage::READ),
                (rt::Resource::Texture(&to), rt::ResourceUsage::WRITE),
            ] {
                encoder.use_resource(resource, usage).map_err(of_rt)?;
            }
            encoder.dispatch_threads(GRID, GRID).map_err(of_rt)?;
            (encoder.set_compute_pipeline_state(&kernels.texels)).map_err(of_rt)?;
            bind_texels(&mut encoder, &to, &texels, 0)?;
            encoder.end_encoding();
            let name = FILLED[way];
            facts = facts
                .value(format!("{name}/status"), run(&command_buffer)?.value())
                .words(format!("{name}/words"), &words_of(&out, TEXELS)?)
                .words(format!("{name}/texels"), &words_of(&texels, TEXELS)?);
        }
        Ok(facts)
    }

    /// [`ResourceProbe::ConstantsSet`].
    fn constants_set(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let constants = self.state_named(library, "arp_constants")?;
        let words = self.state_named(library, "arp_words")?;
        let whole = self.shared_words(&[], CONSTANTS)?;
        let slots = self.shared_words(&[], SLOT_NAMES.len() * SLOT_WORDS)?;
        let short = self.shared_words(&[], SHORT_DISPATCHES)?;
        let given = self.shared_words(&ramp(1, 1), 1)?;
        let ranges = self.shared_words(&ramp(SLOT_FIRST[1], SLOT_WORDS), 2 * SLOT_WORDS)?;
        write_words(&ranges, SECOND_RANGE, &ramp(SLOT_FIRST[2], SLOT_WORDS))?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &constants)?;
        encoder.set_buffer(Some(&whole), 0, 0).map_err(of_rt)?;
        (encoder.set_bytes(&bytes_of(&ramp(1, CONSTANTS)), 1)).map_err(of_rt)?;
        let threads = [SLOT_WORDS as u32, 1, 1];
        (encoder.dispatch_threads([CONSTANTS as u32, 1, 1], threads)).map_err(of_rt)?;
        for (at, first) in SLOT_FIRST.into_iter().enumerate() {
            let to = 4 * (SLOT_WORDS * at) as u64;
            encoder.set_buffer(Some(&slots), to, 0).map_err(of_rt)?;
            match at {
                1 => encoder.set_buffer(Some(&ranges), 0, 1),
                2 => encoder.set_buffer_offset(SECOND_RANGE as u64, 1),
                _ => encoder.set_bytes(&bytes_of(&ramp(first, SLOT_WORDS)), 1),
            }
            .map_err(of_rt)?;
            encoder.dispatch_threads(threads, threads).map_err(of_rt)?;
        }
        encoder.set_compute_pipeline_state(&words).map_err(of_rt)?;
        for at in 0..SHORT_DISPATCHES {
            let k = [at as u32, 3];
            words_dispatch(&mut encoder, (&short, 4 * at), (&given, 0), k, 1)?;
        }
        encoder.end_encoding();
        let mut facts = Facts::new()
            .value("status", run(&command_buffer)?.value())
            .words("4-kib", &words_of(&whole, CONSTANTS)?);
        let slots = words_of(&slots, SLOT_NAMES.len() * SLOT_WORDS)?;
        for (name, words) in SLOT_NAMES.into_iter().zip(slots.chunks(SLOT_WORDS)) {
            facts = facts.words(name, words);
        }
        Ok(facts.words("256-dispatches", &words_of(&short, SHORT_DISPATCHES)?))
    }

    /// [`ResourceProbe::ThreadgroupLengths`].
    fn threadgroup_lengths(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "arp_passed")?;
        let out = self.shared_words(&[], LENGTHS.len() * TEXELS)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
        for (at, (threads, bytes)) in LENGTHS.into_iter().enumerate() {
            let to = 4 * (TEXELS * at) as u64;
            encoder.set_buffer(Some(&out), to, 0).map_err(of_rt)?;
            (encoder.set_bytes(&bytes_of(&[100 * at as u32]), 1)).map_err(of_rt)?;
            (encoder.set_threadgroup_memory_length(bytes, 0)).map_err(of_rt)?;
            (encoder.dispatch_threads([TEXELS as u32, 1, 1], [threads, 1, 1])).map_err(of_rt)?;
        }
        encoder.end_encoding();
        let mut facts = Facts::new().value("status", run(&command_buffer)?.value());
        let words = words_of(&out, LENGTHS.len() * TEXELS)?;
        for ((threads, bytes), words) in LENGTHS.into_iter().zip(words.chunks(TEXELS)) {
            facts = facts.words(format!("{threads}-threads-{bytes}-bytes"), words);
        }
        Ok(facts)
    }

    /// The one dispatch of `entry` with `out` at slot 0, and its status.
    fn one_dispatch(
        &self,
        state: &rt::ComputePipelineState,
        out: &rt::Buffer,
        dispatch: impl FnOnce(&mut rt::ComputeCommandEncoder) -> Result<(), rt::Error>,
    ) -> Answer<Status> {
        let queue = self.own_queue()?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, state)?;
        encoder.set_buffer(Some(out), 0, 0).map_err(of_rt)?;
        dispatch(&mut encoder).map_err(of_rt)?;
        encoder.end_encoding();
        run(&command_buffer)
    }

    /// [`ResourceProbe::RaggedGroups`].
    fn ragged_groups(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "arp_lanes")?;
        let width = state.thread_execution_width();
        let per_group = width + PAST_A_WIDTH;
        let threads = 2 * per_group + LAST_THREADS;
        let out = self.shared_words(&[], 4 * threads as usize)?;
        let status = self.one_dispatch(&state, &out, |encoder| {
            encoder.dispatch_threads([threads, 1, 1], [per_group, 1, 1])
        })?;
        let words = words_of(&out, 4 * threads as usize)?;
        Ok((Facts::new().value("status", status.value()))
            .with(ragged(width, per_group, &words).node("simd-groups")))
    }

    /// [`ResourceProbe::DeepThreadgroup`].
    fn deep_threadgroup(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "arp_depth")?;
        let words = 2 * DEPTH as usize;
        let out = self.shared_words(&[], words)?;
        let status = self.one_dispatch(&state, &out, |encoder| {
            encoder.dispatch_threadgroups([1; 3], [1, 1, DEPTH])
        })?;
        Ok(Facts::new()
            .value("status", status.value())
            .words("words", &words_of(&out, words)?))
    }

    /// [`ResourceProbe::TextureBarriers`]. The runtime's one memory barrier stands for the one of
    /// a scope and the one of named resources.
    fn texture_barriers(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let kernels = self.heap_kernels(library)?;
        let step = self.state_named(library, "arp_step")?;
        let texture = self.own_word_texture()?;
        let out = self.shared_words(&[], TEXELS)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Concurrent, &kernels.fill)?;
        encoder.set_texture(Some(&texture), 0).map_err(of_rt)?;
        for (at, k) in STEPS.into_iter().enumerate() {
            if at > 0 {
                encoder.set_compute_pipeline_state(&step).map_err(of_rt)?;
            }
            over_the_texels(&mut encoder, k)?;
            encoder.memory_barrier();
        }
        (encoder.set_compute_pipeline_state(&kernels.texels)).map_err(of_rt)?;
        bind_texels(&mut encoder, &texture, &out, 0)?;
        encoder.end_encoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer)?.value())
            .words("texels", &words_of(&out, TEXELS)?))
    }

    /// [`ResourceProbe::UnboundTextures`].
    fn unbound_textures(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "arp_unbound")?;
        let mut descriptor =
            rt::TextureDescriptor::new(rt::TextureType::Type2D, rt::PixelFormat::RGBA8Unorm, 1, 1);
        descriptor.usage = rt::TextureUsage::SHADER_READ;
        descriptor.storage_mode = rt::StorageMode::Shared;
        let index = self.on.next_index(rt::IndexClass::Texture);
        let bound = (self.on.device.new_texture(&descriptor, Some(index))).map_err(of_rt)?;
        let texel = rt::Region {
            origin: [0; 3],
            size: [1; 3],
        };
        (bound.replace_region(texel, 0, 0, BOUND_TEXEL[..].into(), 4, 0)).map_err(of_rt)?;
        let out = self.shared_words(&[OVERWRITTEN; UNBOUND_WORDS.len()], UNBOUND_WORDS.len())?;
        let status = self.one_dispatch(&state, &out, |encoder| {
            encoder.set_texture(Some(&bound), 0)?;
            encoder.set_texture(Some(&bound), 1)?;
            encoder.set_texture(None, 1)?;
            encoder.dispatch_threads([1; 3], [1; 3])
        })?;
        let mut facts = Facts::new().value("status", status.value());
        for (name, word) in (UNBOUND_WORDS.into_iter()).zip(words_of(&out, UNBOUND_WORDS.len())?) {
            facts = facts.count(name, word.into());
        }
        Ok(facts)
    }

    /// [`ResourceProbe::Deallocator`]: the runtime's import of the pages, whose release is the
    /// consumer's call of Metal's deallocator, with the pointer and the length it keeps.
    fn deallocator(&self, library: Handle) -> Answer<Facts> {
        let length = 32 << 10;
        let pages = HostPages::of(length, 0).map(Arc::new);
        let pages = pages.ok_or_else(|| Failure::named("MmapFailed", format!("{length} bytes")))?;
        let state = self.state_named(library, "arp_words")?;
        let given = self.shared_words(&ramp(1, TEXELS), TEXELS)?;
        let (sender, called) = mpsc::channel::<()>();
        let device = &self.on.device;
        let own = Arc::clone(&pages);
        let encode = |command_buffer: &rt::CommandBuffer| {
            let start = own.pointer();
            let release: Box<dyn FnOnce() + Send> = Box::new(move || {
                let _ = sender.send(());
                drop(own);
            });
            // SAFETY: the pages are this side's own mapping, which the release holds too.
            let imported =
                unsafe { device.import_host_memory(start, length as u64, Some(release)) };
            let (block, _) = imported.map_err(|error| self.on.failure(&error))?;
            let buffer = (device.new_buffer(block.id, 0, length as u64, None)).map_err(of_rt)?;
            let mut encoder = compute(command_buffer, rt::DispatchType::Serial, &state)?;
            words_dispatch(&mut encoder, (&buffer, 0), (&given, 0), STEPS[1], TEXELS)?;
            encoder.end_encoding();
            Ok(())
        };
        let meanwhile = || Ok(called.recv_timeout(SETTLING).is_ok());
        let (status, while_held) = self.held_during(encode, meanwhile)?;
        let after = called.recv_timeout(BOUND).is_ok();
        let again = called.recv_timeout(SETTLING).is_ok();
        let calls = u64::from(while_held) + u64::from(after) + u64::from(again);
        let bytes = pages.bytes()[..4 * TEXELS].to_vec();
        Ok((Facts::new().value("status", status.value()))
            .with(deallocated(while_held, calls, after).node("deallocator"))
            .bytes("words", bytes))
    }

    /// [`ResourceProbe::ManagedInTurn`].
    fn managed_in_turn(&mut self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "arp_words")?;
        let managed = self.managed_buffer(4 * MANAGED_WORDS)?;
        let managed = self.held(managed)?;
        let mut facts = Facts::new();
        for (round, k) in MANAGED_ROUNDS.into_iter().enumerate() {
            let count = if round == 0 {
                MANAGED_WORDS
            } else {
                MANAGED_WORDS / 2
            };
            write_words(managed, 0, &ramp(1000 * round as u32, count))?;
            (managed.did_modify_range(0, 4 * count as u64)).map_err(of_rt)?;
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
            words_dispatch(&mut encoder, (managed, 0), (managed, 0), k, MANAGED_WORDS)?;
            encoder.end_encoding();
            let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
            (blit.synchronize_resource(rt::Resource::Buffer(managed))).map_err(of_rt)?;
            blit.end_encoding();
            facts = facts
                .value(format!("{round}/status"), run(&command_buffer)?.value())
                .words(format!("{round}/words"), &words_of(managed, MANAGED_WORDS)?);
        }
        Ok(facts)
    }

    /// [`ResourceProbe::Nils`]: what Metal answers nil for is a typed refusal here.
    fn nils(&self) -> Answer<Facts> {
        let device = &self.on.device;
        let made = |length: u64| {
            (device.take_block(rt::MemoryClass::Shared, length))
                .and_then(|block| device.new_buffer(block.id, 0, length, None))
                .is_ok()
        };
        let (_block, heap) = heap_of(self.on, HEAP_BYTES, Storage::Private)?;
        let place = |length: u64, at: u64| device.new_heap_buffer(heap, at, length).is_ok();
        let descriptor = word_texture();
        let align = (device.heap_texture_size_and_align(&descriptor)).map_err(of_rt)?;
        let index = self.on.next_index(rt::IndexClass::Texture);
        let past = HEAP_BYTES.next_multiple_of(align.align);
        let texture = device.new_heap_texture(&descriptor, Some(index), heap, past);
        Ok(Facts::new()
            .truth("no-bytes/made", made(0))
            .truth("past-the-longest/made", made(rt::MAX_BUFFER_LENGTH + 4096))
            .truth("heap/last-bytes/made", place(4096, HEAP_BYTES - 4096))
            .truth("heap/over-its-end/made", place(8192, HEAP_BYTES - 4096))
            .truth("heap/past-its-end/made", place(4096, HEAP_BYTES))
            .truth("heap/texture-past-its-end/made", texture.is_ok()))
    }
}
