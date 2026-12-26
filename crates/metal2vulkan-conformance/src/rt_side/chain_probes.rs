//! The rt side of [`crate::case::Side::chain_probe`] ([`crate::chain_probes`]), on the runtime's
//! encoders, queues, events and pipelines.
//!
//! The runtime has no parallel render encoder: its consumer joins the children itself, so this side
//! does what the consumer does (`Joined`): one render encoder draws what the children hold, in
//! the order they were made, each from the encoder's default state.

use super::api_probes::{compute, run, words_dispatch, words_of};
use super::events::{of_rt, settled};
use super::{heap_is_the_consumers, RtSide};
use crate::api_probes::{ramp, Facts, BOUND};
use crate::case::{Answer, Handle};
use crate::chain_probes::{
    constant, drawn, drawn_words, handed_on, ChainProbe, Child, AROUND, CHILDREN, ENDED, ORDERS,
    OVER_THEM, PLACED, PLACED_BYTES, QUEUES, REGIONS, SET_BY_THE_HANDLER, SIDE, STORED, THREADS,
    TURNS, WAITED, WORDS,
};
use crate::event_orders::{Status, COMPLETION};
use crate::function_facts::{constant_values, ConstantAt, ConstantValue};
use metal2vulkan::metal::{BlendFactor, DataType};
use metal2vulkan_runtime as rt;
use std::sync::mpsc;

/// The rectangle and the colour of `params`, drawn with `state`.
fn rectangle(
    encoder: &mut rt::RenderCommandEncoder,
    state: &rt::RenderPipelineState,
    params: &rt::Buffer,
) -> Answer<()> {
    encoder.set_render_pipeline_state(state).map_err(of_rt)?;
    (encoder.set_vertex_buffer(Some(params), 0, 0)).map_err(of_rt)?;
    (encoder.set_fragment_buffer(Some(params), 16, 0)).map_err(of_rt)?;
    (encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, 6, 1, 0)).map_err(of_rt)
}

/// The viewport and the scissor rectangle of the target's left half, or the whole of it, an
/// encoder's default.
fn view(encoder: &mut rt::RenderCommandEncoder, left_half: bool) -> Answer<()> {
    let width = SIDE / if left_half { 2 } else { 1 };
    (encoder.set_viewport(rt::Viewport {
        origin_x: 0.0,
        origin_y: 0.0,
        width: width.into(),
        height: SIDE.into(),
        znear: 0.0,
        zfar: 1.0,
    }))
    .map_err(of_rt)?;
    encoder.set_scissor_rect(rt::ScissorRect {
        x: 0,
        y: 0,
        width: width.into(),
        height: SIDE.into(),
    });
    Ok(())
}

/// One child of a parallel render encoder as the runtime's consumer draws it: into the one encoder,
/// from the state an encoder starts with.
fn joined(
    encoder: &mut rt::RenderCommandEncoder,
    child: Child,
    state: &rt::RenderPipelineState,
    params: Option<&rt::Buffer>,
) -> Answer<()> {
    encoder.set_cull_mode(rt::CullMode::None);
    view(encoder, child.left_half)?;
    if let Some(params) = params {
        rectangle(encoder, state, params)?;
    }
    match child.culls {
        0 => {}
        1 => encoder.set_cull_mode(rt::CullMode::Front),
        _ => encoder.set_cull_mode(rt::CullMode::Back),
    }
    Ok(())
}

/// One encoder that works on [`WORDS`] words, from `from` to `to`.
fn encode_words(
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

/// A pass over `target`, cleared to nothing or loaded, whose store action is `store`.
fn pass_over(
    target: &rt::Texture,
    load: rt::LoadAction,
    store: rt::StoreAction,
) -> rt::RenderPassDescriptor {
    let mut pass = rt::RenderPassDescriptor::default();
    let colour = &mut pass.color_attachments[0];
    colour.texture = Some(target.clone());
    colour.load_action = load;
    colour.clear_color = rt::ClearColor {
        red: 0.0,
        green: 0.0,
        blue: 0.0,
        alpha: 0.0,
    };
    colour.store_action = store;
    pass
}

impl RtSide<'_> {
    /// [`crate::case::Side::chain_probe`].
    pub(super) fn answer_chain_probe(
        &mut self,
        probe: ChainProbe,
        library: Handle,
    ) -> Answer<Facts> {
        match probe {
            ChainProbe::ParallelChildren => self.parallel_children(library),
            ChainProbe::ParallelStores => self.parallel_stores(library),
            ChainProbe::ThreeQueues => self.three_queues(library),
            ChainProbe::SignalledTwice => self.signalled_twice(library),
            ChainProbe::ErrorBetween => self.error_between(library),
            ChainProbe::MadeAliasable => self.made_aliasable(library),
            ChainProbe::MadeOnThreads => self.made_on_threads(library),
        }
    }

    /// The pipeline of a rectangle and a colour that adds the source to the target taken by one
    /// minus the source's alpha, beside a depth where `depth` says so.
    fn adding_pipeline(&self, library: Handle, depth: bool) -> Answer<rt::RenderPipelineState> {
        let on = self.on;
        let mut descriptor = rt::RenderPipelineDescriptor::new(self.kernel(library, "apr_rect")?);
        descriptor.fragment = Some(self.kernel(library, "apr_colour")?);
        if depth {
            descriptor.depth_format = Some(rt::PixelFormat::Depth32Float);
        }
        let mut colour = rt::ColorAttachmentDescriptor::new(rt::PixelFormat::RGBA8Unorm);
        colour.blending_enabled = true;
        colour.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
        colour.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
        descriptor.color_attachments[0] = Some(colour);
        (on.device)
            .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))
    }

    /// A target of the probes' side.
    fn chain_target(
        &self,
        format: rt::PixelFormat,
        storage: rt::StorageMode,
    ) -> Answer<rt::Texture> {
        let mut target = rt::TextureDescriptor::new(rt::TextureType::Type2D, format, SIDE, SIDE);
        target.usage = match storage {
            rt::StorageMode::Memoryless => rt::TextureUsage::RENDER_TARGET,
            _ => rt::TextureUsage::RENDER_TARGET | rt::TextureUsage::SHADER_READ,
        };
        target.storage_mode = storage;
        let index = self.on.next_index(rt::IndexClass::Texture);
        (self.on.device.new_texture(&target, Some(index))).map_err(of_rt)
    }

    /// The texels of `target` as words, by a kernel behind what `command_buffer` holds, and the
    /// status it ended with.
    fn chain_texels(
        &self,
        library: Handle,
        command_buffer: &rt::CommandBuffer,
        target: &rt::Texture,
    ) -> Answer<(Status, Vec<u32>)> {
        let texels = self.state_named(library, "apr_texels")?;
        let out = self.shared_words(&[], WORDS)?;
        let mut encoder = compute(command_buffer, rt::DispatchType::Serial, &texels)?;
        encoder.set_texture(Some(target), 0).map_err(of_rt)?;
        encoder.set_buffer(Some(&out), 0, 0).map_err(of_rt)?;
        let grid = [SIDE, SIDE, 1];
        encoder.dispatch_threads(grid, grid).map_err(of_rt)?;
        encoder.end_encoding();
        Ok((run(command_buffer)?, words_of(&out, WORDS)?))
    }

    /// [`ChainProbe::ParallelChildren`]: what a consumer that joins the children hands the runtime
    /// is one encoder's work, whichever order they were encoded in.
    fn parallel_children(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.adding_pipeline(library, false)?;
        let mut facts = Facts::new();
        for order in ORDERS {
            let target =
                self.chain_target(rt::PixelFormat::RGBA8Unorm, rt::StorageMode::Private)?;
            let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
            let pass = pass_over(&target, rt::LoadAction::Clear, rt::StoreAction::Store);
            let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
            for child in CHILDREN {
                let params = match child.draws {
                    Some(drawn) => Some(self.shared_words(&drawn_words(drawn), 8)?),
                    None => None,
                };
                self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
                joined(&mut encoder, child, &state, params.as_ref())?;
            }
            encoder.end_encoding();
            let (status, texels) = self.chain_texels(library, &command_buffer, &target)?;
            facts = drawn(facts, order, &status, &texels);
        }
        Ok(facts)
    }

    /// [`ChainProbe::ParallelStores`].
    fn parallel_stores(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.adding_pipeline(library, true)?;
        let depths = |compare: rt::CompareFunction, writes: bool| {
            let mut descriptor = rt::DepthStencilDescriptor::default();
            descriptor.depth_compare_function = compare;
            descriptor.depth_write_enabled = writes;
            self.on.device.new_depth_stencil_state(&descriptor)
        };
        let writes = depths(rt::CompareFunction::Always, true);
        let equal = depths(rt::CompareFunction::Equal, false);
        let private = rt::StorageMode::Private;
        let target = self.chain_target(rt::PixelFormat::RGBA8Unorm, private)?;
        let depth = self.chain_target(rt::PixelFormat::Depth32Float, private)?;
        let mut first = queue.command_buffer().map_err(of_rt)?;
        let mut pass = pass_over(&target, rt::LoadAction::Clear, rt::StoreAction::Unknown);
        pass.depth_attachment.texture = Some(depth.clone());
        pass.depth_attachment.load_action = rt::LoadAction::Clear;
        pass.depth_attachment.clear_depth = 1.0;
        pass.depth_attachment.store_action = rt::StoreAction::Unknown;
        let mut encoder = first.render_command_encoder(&pass).map_err(of_rt)?;
        for drawn in STORED {
            let params = self.shared_words(&drawn_words(drawn), 8)?;
            (encoder.set_depth_stencil_state(Some(&writes))).map_err(of_rt)?;
            self.ahead_of_a_draw(&queue, &mut first, &mut encoder)?;
            rectangle(&mut encoder, &state, &params)?;
        }
        (encoder.set_color_store_action(rt::StoreAction::Store, 0)).map_err(of_rt)?;
        (encoder.set_depth_store_action(rt::StoreAction::Store)).map_err(of_rt)?;
        encoder.end_encoding();
        let children = run(&first)?;
        let mut second = queue.command_buffer().map_err(of_rt)?;
        let mut pass = pass_over(&target, rt::LoadAction::Load, rt::StoreAction::Store);
        pass.depth_attachment.texture = Some(depth.clone());
        pass.depth_attachment.load_action = rt::LoadAction::Load;
        pass.depth_attachment.store_action = rt::StoreAction::DontCare;
        let mut encoder = second.render_command_encoder(&pass).map_err(of_rt)?;
        (encoder.set_depth_stencil_state(Some(&equal))).map_err(of_rt)?;
        encoder.set_scissor_rect(rt::ScissorRect {
            x: 0,
            y: 0,
            width: u64::from(SIDE / 2),
            height: u64::from(SIDE / 2),
        });
        let params = self.shared_words(&drawn_words(OVER_THEM), 8)?;
        self.ahead_of_a_draw(&queue, &mut second, &mut encoder)?;
        rectangle(&mut encoder, &state, &params)?;
        encoder.end_encoding();
        let (status, texels) = self.chain_texels(library, &second, &target)?;
        let facts = Facts::new().value("children/status", children.value());
        Ok(drawn(facts, "loaded", &status, &texels))
    }

    /// [`ChainProbe::ThreeQueues`].
    fn three_queues(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "apr_words")?;
        let plain = self.on.device.new_event().map_err(of_rt)?;
        let shared = self.on.device.new_shared_event().map_err(of_rt)?;
        let mut facts = Facts::new();
        for (name, event) in [("event", &plain), ("shared-event", shared.as_event())] {
            let words = self.shared_words(&ramp(1, WORDS), WORDS)?;
            let mut made = Vec::new();
            for queue in 0..QUEUES {
                let of = self.own_queue()?;
                for turn in 0..TURNS {
                    let command_buffer = of.command_buffer().map_err(of_rt)?;
                    let place = (QUEUES * turn + queue) as u64;
                    if place > 0 {
                        (command_buffer.encode_wait_for_event(event, place)).map_err(of_rt)?;
                    }
                    let whole = (&words, 0);
                    encode_words(
                        &command_buffer,
                        &state,
                        whole,
                        whole,
                        handed_on(turn, queue),
                    )?;
                    (command_buffer.encode_signal_event(event, place + 1)).map_err(of_rt)?;
                    made.push((queue, command_buffer));
                }
            }
            for queue in (0..QUEUES).rev() {
                for (_, command_buffer) in made.iter().filter(|(of, _)| *of == queue) {
                    command_buffer.commit().map_err(of_rt)?;
                }
            }
            for (at, (_, command_buffer)) in made.iter().enumerate() {
                let status = settled(command_buffer, COMPLETION);
                facts = facts.value(format!("{name}/{at}/status"), status.value());
            }
            facts = facts.words(format!("{name}/words"), &words_of(&words, WORDS)?);
        }
        Ok(facts)
    }

    /// [`ChainProbe::SignalledTwice`].
    fn signalled_twice(&self, library: Handle) -> Answer<Facts> {
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let words = self.shared_words(&[], REGIONS.len() * WORDS)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let region = |at: usize| (&words, 4 * WORDS * at);
        let mut waiting = Vec::new();
        for (at, (value, from)) in WAITED.into_iter().enumerate() {
            let command_buffer = self.own_queue()?.command_buffer().map_err(of_rt)?;
            (command_buffer.encode_wait_for_event(event.as_event(), value)).map_err(of_rt)?;
            let k = REGIONS[2 + at];
            encode_words(&command_buffer, &state, region(2 + at), region(from), k)?;
            command_buffer.commit().map_err(of_rt)?;
            waiting.push(command_buffer);
        }
        let signals = self.own_queue()?.command_buffer().map_err(of_rt)?;
        for (at, &k) in REGIONS[..2].iter().enumerate() {
            encode_words(&signals, &state, region(at), (&given, 0), k)?;
            (signals.encode_signal_event(event.as_event(), at as u64 + 1)).map_err(of_rt)?;
        }
        let raised = event.clone();
        (signals.add_completed_handler(move |_| raised.set_signaled_value(SET_BY_THE_HANDLER)))
            .map_err(of_rt)?;
        let status = run(&signals)?;
        let mut facts = Facts::new().value("signals/status", status.value());
        for (at, command_buffer) in waiting.iter().enumerate() {
            let status = settled(command_buffer, COMPLETION);
            facts = facts.value(format!("waits/{at}/status"), status.value());
        }
        // Nothing stays held where the handler was not called.
        event.set_signaled_value(SET_BY_THE_HANDLER);
        Ok(facts.words("words", &words_of(&words, REGIONS.len() * WORDS)?))
    }

    /// [`ChainProbe::ErrorBetween`].
    fn error_between(&self, library: Handle) -> Answer<Facts> {
        let (queue, other) = (self.own_queue()?, self.own_queue()?);
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let words = self.shared_words(&[], AROUND.len() * WORDS)?;
        let rgba8 = rt::PixelFormat::RGBA8Unorm;
        let memoryless = self.chain_target(rgba8, rt::StorageMode::Memoryless)?;
        let kept = self.chain_target(rgba8, rt::StorageMode::Private)?;
        let region = |at: usize| (&words, 4 * WORDS * at);
        let (sender, called) = mpsc::channel::<u64>();
        let mut facts = Facts::new();
        for at in 0..ENDED {
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            match at {
                1 => {
                    encode_words(&command_buffer, &state, region(3), (&given, 0), AROUND[3])?;
                    let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                    let place = rt::TexturePlace::default();
                    (blit.copy_from_texture(&memoryless, place, [SIDE, SIDE, 1], &kept, place))
                        .map_err(of_rt)?;
                    blit.end_encoding();
                }
                at => {
                    let k = AROUND[at / 2];
                    encode_words(&command_buffer, &state, region(at / 2), (&given, 0), k)?;
                }
            }
            let sender = sender.clone();
            (command_buffer.add_completed_handler(move |_| {
                let _ = sender.send(at as u64);
            }))
            .map_err(of_rt)?;
            command_buffer.commit().map_err(of_rt)?;
            if at == 1 {
                let beside = other.command_buffer().map_err(of_rt)?;
                encode_words(&beside, &state, region(2), (&given, 0), AROUND[2])?;
                beside.commit().map_err(of_rt)?;
                let status = settled(&beside, COMPLETION).value();
                facts = facts.value("other-queue/status", status);
            }
            facts = facts
                .value(
                    format!("{at}/status"),
                    settled(&command_buffer, COMPLETION).value(),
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
        Ok(facts.words("words", &words_of(&words, AROUND.len() * WORDS)?))
    }

    /// [`ChainProbe::MadeAliasable`]: the runtime's consumer keeps the heap and says what room it
    /// has, so what this side answers of the heap is the consumer's; the two buffers are over one
    /// range, as the consumer places the second once the first is aliasable.
    fn made_aliasable(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let device = &self.on.device;
        let needs = device.heap_buffer_size_and_align(PLACED_BYTES, 0);
        let storage = crate::work::Storage::Private;
        let (_block, range) = super::work::heap_of(self.on, needs.size, storage)?;
        let make = || (device.new_heap_buffer(range, 0, PLACED_BYTES)).map_err(of_rt);
        let consumers = || heap_is_the_consumers().recorded();
        let mut facts = Facts::new()
            .value("second-beside-the-first/made", consumers())
            .value("first/aliasable-as-made", consumers());
        let used = |facts: Facts, buffer: &rt::Buffer, name: &str, k: [u32; 2]| -> Answer<Facts> {
            let out = self.shared_words(&[], WORDS)?;
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            encode_words(&command_buffer, &state, (buffer, 0), (&given, 0), k)?;
            let status = run(&command_buffer)?;
            let copies = queue.command_buffer().map_err(of_rt)?;
            encode_words(&copies, &state, (&out, 0), (buffer, 0), [1, 0])?;
            Ok(facts
                .value(format!("{name}/written/status"), status.value())
                .value(format!("{name}/read/status"), run(&copies)?.value())
                .words(format!("{name}/words"), &words_of(&out, WORDS)?))
        };
        let first = make()?;
        facts = used(facts, &first, "first", PLACED[0])?;
        facts = facts.value("first/aliasable-once-made-so", consumers());
        let second = make();
        facts = facts.truth("second-in-its-place/made", second.is_ok());
        used(facts, &second?, "second", PLACED[1])
    }

    /// [`ChainProbe::MadeOnThreads`].
    fn made_on_threads(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let library = self.held_library(library)?;
        let on = self.on;
        let mut given = Vec::new();
        for thread in 0..THREADS {
            let out = self.shared_words(&[], WORDS)?;
            given.push((self.shared_words(&ramp(thread as u32, WORDS), WORDS)?, out));
        }
        let made = std::thread::scope(|scope| {
            let threads: Vec<_> = (given.iter().enumerate())
                .map(|(thread, (given, out))| {
                    let (queue, library, device) = (&queue, &library, &on.device);
                    scope.spawn(move || {
                        let added = [ConstantValue {
                            at: ConstantAt::Index(0),
                            data_type: DataType::UInt,
                            bytes: constant(thread).to_le_bytes().to_vec(),
                        }];
                        let function = library.function("apr_constant").ok()?;
                        let mut function = rt::FunctionDescriptor::new(function);
                        function.constants = constant_values(&added);
                        function.specialized = true;
                        let descriptor =
                            rt::ComputePipelineDescriptor::new(rt::StageSource::Function(function));
                        let state = device
                            .new_compute_pipeline_state(&descriptor, |_| Ok(Vec::new()))
                            .ok()?;
                        let command_buffer = queue.command_buffer().ok()?;
                        let serial = rt::DispatchType::Serial;
                        let mut encoder = compute(&command_buffer, serial, &state).ok()?;
                        encoder.set_buffer(Some(out), 0, 0).ok()?;
                        encoder.set_buffer(Some(given), 0, 1).ok()?;
                        (encoder.dispatch_threads([WORDS as u32, 1, 1], [8, 1, 1])).ok()?;
                        encoder.end_encoding();
                        run(&command_buffer).ok()
                    })
                })
                .collect();
            (threads.into_iter())
                .map(|thread| thread.join().ok().flatten())
                .collect::<Vec<_>>()
        });
        let mut facts = Facts::new();
        for (thread, (status, (_, out))) in made.into_iter().zip(&given).enumerate() {
            facts = facts.truth(format!("{thread}/made"), status.is_some());
            if let Some(status) = status {
                facts = facts
                    .value(format!("{thread}/status"), status.value())
                    .words(format!("{thread}/words"), &words_of(out, WORDS)?);
            }
        }
        Ok(facts)
    }
}
