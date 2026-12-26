//! The rt side of [`crate::case::Side::program_probe`] ([`crate::program_probes`]).

use super::api_probes::{compute, run, words_dispatch, words_of, write_bytes};
use super::events::{of_rt, settled};
use super::resource_probes::{bind_texels, over_the_texels, word_texture};
use super::work::heap_of;
use super::RtSide;
use crate::api_probes::{ramp, Facts};
use crate::case::{Answer, Handle};
use crate::event_orders::{Status, COMPLETION};
use crate::program_probes::{
    reached_bytes, ProgramProbe, BLOCKED, COLUMNS, EACH, EXTENT, LEVELS, RANGES, READ_TEXELS,
    SAMPLED_TEXELS, SIGNALLED, SOURCE, WORDS,
};
use crate::texture_query::Storage;
use metal2vulkan_runtime as rt;
use std::sync::mpsc;

/// One encoder that works on [`WORDS`] words of `buffer` in place.
fn in_place(
    command_buffer: &rt::CommandBuffer,
    state: &rt::ComputePipelineState,
    buffer: &rt::Buffer,
    k: [u32; 2],
) -> Answer<()> {
    let mut encoder = compute(command_buffer, rt::DispatchType::Serial, state)?;
    words_dispatch(&mut encoder, (buffer, 0), (buffer, 0), k, WORDS)?;
    encoder.end_encoding();
    Ok(())
}

impl RtSide<'_> {
    /// [`crate::case::Side::program_probe`].
    pub(super) fn answer_program_probe(
        &mut self,
        probe: ProgramProbe,
        library: Handle,
    ) -> Answer<Facts> {
        match probe {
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
        }
    }

    /// [`ProgramProbe::EnqueuedInTurn`].
    fn enqueued_in_turn(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apg_words")?;
        let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
        // A thread takes its turn from the one before it, twice: once to enqueue, in the threads'
        // order, and once to commit, in the reverse of it.
        let mut turns = Vec::new();
        let (enqueued, seen) = mpsc::channel::<Option<rt::CommandBuffer>>();
        let last = std::thread::scope(|scope| {
            for k in EACH {
                let (go, turn) = mpsc::channel::<()>();
                let enqueued = enqueued.clone();
                let (queue, state, words) = (&queue, &state, &words);
                scope.spawn(move || {
                    if turn.recv().is_err() {
                        return;
                    }
                    let made = queue.command_buffer().ok();
                    let made = made.filter(|command_buffer| command_buffer.enqueue().is_ok());
                    let _ = enqueued.send(made.clone());
                    if turn.recv().is_err() {
                        return;
                    }
                    if let Some(command_buffer) = made {
                        let _ = in_place(&command_buffer, state, words, k);
                        let _ = command_buffer.commit();
                    }
                    let _ = enqueued.send(None);
                });
                turns.push(go);
            }
            let mut last = None;
            for turn in &turns {
                let _ = turn.send(());
                last = seen.recv().ok().flatten();
            }
            for turn in turns.iter().rev() {
                let _ = turn.send(());
                let _ = seen.recv();
            }
            last
        });
        let status = last.map_or(Status::NeverSettled, |last| settled(&last, COMPLETION));
        Ok(Facts::new()
            .value("status", status.value())
            .words("words", &words_of(&words, WORDS)?))
    }

    /// [`ProgramProbe::BehindADropped`].
    fn behind_a_dropped(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apg_words")?;
        let dropped = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let behind = self.shared_words(&ramp(2, WORDS), WORDS)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        in_place(&command_buffer, &state, &dropped, EACH[0])?;
        command_buffer.enqueue().map_err(of_rt)?;
        drop(command_buffer);
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        in_place(&command_buffer, &state, &behind, EACH[1])?;
        command_buffer.commit().map_err(of_rt)?;
        Ok(Facts::new()
            .value("status", settled(&command_buffer, BLOCKED).value())
            .words("dropped", &words_of(&dropped, WORDS)?)
            .words("behind", &words_of(&behind, WORDS)?))
    }

    /// [`ProgramProbe::AwaitedBySeveral`].
    fn awaited_by_several(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "apg_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let source = self.scratch(rt::MemoryClass::Private, 4 * WORDS as u64)?;
        let out = self.shared_words(&[], EACH.len() * WORDS)?;
        let event = self.on.device.new_event().map_err(of_rt)?;
        let mut waiting = Vec::new();
        for (at, k) in EACH.into_iter().enumerate() {
            let command_buffer = self.own_queue()?.command_buffer().map_err(of_rt)?;
            (command_buffer.encode_wait_for_event(&event, SIGNALLED)).map_err(of_rt)?;
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
            words_dispatch(&mut encoder, (&out, 4 * WORDS * at), (&source, 0), k, WORDS)?;
            encoder.end_encoding();
            command_buffer.commit().map_err(of_rt)?;
            waiting.push(command_buffer);
        }
        let command_buffer = self.own_queue()?.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
        words_dispatch(&mut encoder, (&source, 0), (&given, 0), SOURCE, WORDS)?;
        encoder.end_encoding();
        (command_buffer.encode_signal_event(&event, SIGNALLED)).map_err(of_rt)?;
        let mut facts = Facts::new().value("signalling/status", run(&command_buffer)?.value());
        for (at, command_buffer) in waiting.iter().enumerate() {
            let status = settled(command_buffer, COMPLETION);
            facts = facts.value(format!("waiting/{at}/status"), status.value());
        }
        Ok(facts.words("words", &words_of(&out, EACH.len() * WORDS)?))
    }

    /// [`ProgramProbe::HeapThroughArguments`].
    fn heap_through_arguments(&self, library: Handle) -> Answer<Facts> {
        let device = &self.on.device;
        let queue = self.own_queue()?;
        let fill = self.state_named(library, "apg_fill")?;
        let words = self.state_named(library, "apg_words")?;
        let reached = self.state_named(library, "apg_reached")?;
        let descriptor = word_texture();
        let texture = (device.heap_texture_size_and_align(&descriptor)).map_err(of_rt)?;
        let bytes = 4 * WORDS as u64;
        let buffer = device.heap_buffer_size_and_align(bytes, 0);
        let at = texture.size.next_multiple_of(buffer.align);
        let (heap, range) = heap_of(self.on, at + buffer.size, Storage::Private)?;
        let index = self.on.next_index(rt::IndexClass::Texture);
        let texel = (device.new_heap_texture(&descriptor, Some(index), range, 0)).map_err(of_rt)?;
        let from = (device.new_heap_buffer(range, at, bytes)).map_err(of_rt)?;
        let sampled = self.own_word_texture()?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let into = self.shared_words(&[], WORDS)?;
        let arguments = reached_bytes([
            from.gpu_address(),
            into.gpu_address(),
            texel.gpu_resource_id().to_bits(),
            sampled.gpu_resource_id().to_bits(),
        ]);
        let held = self.shared_words(&[], arguments.len() / 4)?;
        write_bytes(&held, 0, &arguments)?;
        let fence = device.new_fence();
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &fill)?;
        for (texture, k) in [(&texel, READ_TEXELS), (&sampled, SAMPLED_TEXELS)] {
            encoder.set_texture(Some(texture), 0).map_err(of_rt)?;
            over_the_texels(&mut encoder, k)?;
        }
        encoder.set_compute_pipeline_state(&words).map_err(of_rt)?;
        words_dispatch(&mut encoder, (&from, 0), (&given, 0), EACH[0], WORDS)?;
        encoder.update_fence(&fence).map_err(of_rt)?;
        encoder.end_encoding();
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &reached)?;
        encoder.wait_for_fence(&fence).map_err(of_rt)?;
        encoder.use_heap(heap.id).map_err(of_rt)?;
        // The runtime states no `MTLResourceUsageSample`: Metal's header calls it a read.
        for (resource, usage) in [
            (rt::Resource::Texture(&sampled), rt::ResourceUsage::READ),
            (rt::Resource::Buffer(&into), rt::ResourceUsage::WRITE),
        ] {
            encoder.use_resource(resource, usage).map_err(of_rt)?;
        }
        encoder.set_buffer(Some(&held), 0, 0).map_err(of_rt)?;
        (encoder.dispatch_threads([8, 8, 1], [8, 8, 1])).map_err(of_rt)?;
        encoder.end_encoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer)?.value())
            .words("words", &words_of(&into, WORDS)?))
    }

    /// [`ProgramProbe::OverOneRange`].
    fn over_one_range(&self, library: Handle) -> Answer<Facts> {
        let device = &self.on.device;
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apg_words")?;
        let bytes = 4 * WORDS as u64;
        let needs = device.heap_buffer_size_and_align(bytes, 0);
        let (_heap, range) = heap_of(self.on, needs.size, Storage::Private)?;
        let placed = || device.new_heap_buffer(range, 0, bytes).map_err(of_rt);
        let (first, second) = (placed()?, placed()?);
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let out = self.shared_words(&[], WORDS)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
        for ((to, from), k) in [
            (&first, &given),
            (&second, &first),
            (&first, &second),
            (&out, &second),
        ]
        .into_iter()
        .zip(EACH)
        {
            words_dispatch(&mut encoder, (to, 0), (from, 0), k, WORDS)?;
            encoder.memory_barrier();
        }
        encoder.end_encoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer)?.value())
            .words("words", &words_of(&out, WORDS)?))
    }

    /// The pipeline of the columns with `fragment`, for indirect command buffers too.
    fn column_pipeline(&self, library: Handle, fragment: &str) -> Answer<rt::RenderPipelineState> {
        let on = self.on;
        let mut descriptor = rt::RenderPipelineDescriptor::new(self.kernel(library, "apg_column")?);
        descriptor.fragment = Some(self.kernel(library, fragment)?);
        descriptor.support_indirect_command_buffers = true;
        descriptor.color_attachments[0] =
            Some(rt::ColorAttachmentDescriptor::new(rt::PixelFormat::R32Uint));
        (on.device)
            .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))
    }

    /// [`ProgramProbe::RangeOfADraw`].
    fn range_of_a_draw(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let drawn = self.column_pipeline(library, "apg_drawn")?;
        let ranged = self.column_pipeline(library, "apg_ranged")?;
        let texels = self.state_named(library, "apg_texels")?;
        let mut descriptor = rt::IndirectCommandBufferDescriptor::new();
        descriptor.command_types = rt::IndirectCommandType::DRAW;
        descriptor.inherit_pipeline_state = true;
        descriptor.inherit_buffers = true;
        let commands = (self.on.device)
            .new_indirect_command_buffer(&descriptor, COLUMNS)
            .map_err(of_rt)?;
        for column in 0..COLUMNS {
            (commands.indirect_render_command(column).map_err(of_rt)?)
                .draw_primitives(rt::PrimitiveType::TriangleStrip, 0, 4, 1, column)
                .map_err(of_rt)?;
        }
        let mut descriptor = word_texture();
        descriptor.usage = rt::TextureUsage::RENDER_TARGET | rt::TextureUsage::SHADER_READ;
        let index = self.on.next_index(rt::IndexClass::Texture);
        let target = (self.on.device.new_texture(&descriptor, Some(index))).map_err(of_rt)?;
        let mut facts = Facts::new();
        for (frame, wanted) in RANGES.into_iter().enumerate() {
            let range = self.shared_words(&[], 2)?;
            let out = self.shared_words(&[], WORDS)?;
            let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
            for pass_at in 0..2 {
                let mut pass = rt::RenderPassDescriptor::default();
                let attachment = &mut pass.color_attachments[0];
                attachment.texture = Some(target.clone());
                attachment.load_action = rt::LoadAction::Clear;
                attachment.clear_color = rt::ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 0.0,
                };
                attachment.store_action = rt::StoreAction::Store;
                let encoder = command_buffer.render_command_encoder(&pass);
                let mut encoder = encoder.map_err(of_rt)?;
                if pass_at == 0 {
                    encoder.set_render_pipeline_state(&ranged).map_err(of_rt)?;
                    (encoder.set_fragment_buffer(Some(&range), 0, 0)).map_err(of_rt)?;
                    let wanted: Vec<u8> = wanted.iter().flat_map(|w| w.to_le_bytes()).collect();
                    encoder.set_fragment_bytes(&wanted, 1).map_err(of_rt)?;
                    let strip = rt::PrimitiveType::TriangleStrip;
                    self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
                    (encoder.draw_primitives(strip, 0, 4, COLUMNS, 0)).map_err(of_rt)?;
                } else {
                    encoder.set_render_pipeline_state(&drawn).map_err(of_rt)?;
                    self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
                    (encoder.execute_commands_in_buffer_with_range(&commands, &range, 0))
                        .map_err(of_rt)?;
                }
                encoder.end_encoding();
            }
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &texels)?;
            bind_texels(&mut encoder, &target, &out, 0)?;
            encoder.end_encoding();
            let status = run(&command_buffer)?;
            facts = facts
                .value(format!("frame/{frame}/status"), status.value())
                .words(format!("frame/{frame}/range"), &words_of(&range, 2)?)
                .words(format!("frame/{frame}/texels"), &words_of(&out, WORDS)?);
        }
        Ok(facts)
    }

    /// [`ProgramProbe::LaneBarriers`].
    fn lane_barriers(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apg_neighbours")?;
        let texture = self.own_word_texture()?;
        let words = self.shared_words(&[], WORDS)?;
        let out = self.shared_words(&[], WORDS)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
        encoder.set_buffer(Some(&out), 0, 0).map_err(of_rt)?;
        encoder.set_buffer(Some(&words), 0, 1).map_err(of_rt)?;
        encoder.set_texture(Some(&texture), 0).map_err(of_rt)?;
        encoder
            .set_threadgroup_memory_length(4 * WORDS as u32, 0)
            .map_err(of_rt)?;
        (encoder.dispatch_threads([8, 8, 1], [8, 8, 1])).map_err(of_rt)?;
        encoder.end_encoding();
        Ok(Facts::new()
            .value("status", run(&command_buffer)?.value())
            .words("right", &words_of(&out, WORDS)?))
    }

    /// [`ProgramProbe::CountedThroughArguments`].
    fn counted_through_arguments(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let fill = self.state_named(library, "apg_fill")?;
        let counted = self.state_named(library, "apg_counted")?;
        let texels = self.state_named(library, "apg_texels")?;
        let made = |descriptor: &rt::TextureDescriptor| {
            let index = self.on.next_index(rt::IndexClass::Texture);
            (self.on.device.new_texture(descriptor, Some(index))).map_err(of_rt)
        };
        let mut descriptor = word_texture();
        descriptor.usage = rt::TextureUsage::SHADER_READ
            | rt::TextureUsage::SHADER_WRITE
            | rt::TextureUsage::SHADER_ATOMIC;
        let counts = made(&descriptor)?;
        let mut descriptor = rt::TextureDescriptor::new(
            rt::TextureType::Type2D,
            rt::PixelFormat::R32Uint,
            EXTENT[0],
            EXTENT[1],
        );
        descriptor.mipmap_level_count = LEVELS;
        descriptor.storage_mode = rt::StorageMode::Private;
        let levels = made(&descriptor)?;
        let ids = [counts.gpu_resource_id(), levels.gpu_resource_id()];
        let held = self.shared_words(&[], 4)?;
        write_bytes(
            &held,
            0,
            ids.map(|id| id.to_bits().to_le_bytes()).as_flattened(),
        )?;
        let out = self.shared_words(&[], 2 * WORDS)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &fill)?;
        encoder.set_texture(Some(&counts), 0).map_err(of_rt)?;
        over_the_texels(&mut encoder, [0, 1])?;
        (encoder.set_compute_pipeline_state(&counted)).map_err(of_rt)?;
        let both = rt::ResourceUsage::READ | rt::ResourceUsage::WRITE;
        for (texture, usage) in [(&counts, both), (&levels, rt::ResourceUsage::READ)] {
            (encoder.use_resource(rt::Resource::Texture(texture), usage)).map_err(of_rt)?;
        }
        encoder.set_buffer(Some(&held), 0, 0).map_err(of_rt)?;
        (encoder.set_buffer(Some(&out), 4 * WORDS as u64, 1)).map_err(of_rt)?;
        (encoder.dispatch_threads([8, 8, 1], [8, 8, 1])).map_err(of_rt)?;
        (encoder.set_compute_pipeline_state(&texels)).map_err(of_rt)?;
        bind_texels(&mut encoder, &counts, &out, 0)?;
        encoder.end_encoding();
        let status = run(&command_buffer)?;
        let read = words_of(&out, 2 * WORDS)?;
        Ok(Facts::new()
            .value("status", status.value())
            .words("texels", &read[..WORDS])
            .words("levels", &read[WORDS..]))
    }
}
