//! The rt side of [`crate::case::Side::api_probe`] ([`crate::api_probes`]), on the runtime's
//! queues, encoders, events and pipelines and the translator's reflections.
//!
//! The runtime takes no stages for a fence or a barrier, no hazard-tracking mode and no compute
//! pass or queue descriptor: it is told the one number or the one kind each states, so what a
//! descriptor holds as Metal makes it is stated here, as the runtime's consumer states it.

use super::events::{of_rt, read, settled};
use super::reflection::all;
use super::{host_address, RtSide, QUEUE_COMMAND_BUFFERS};
use crate::api_probes::{
    chain_words, listened, ramp, ApiProbe, Encoders, Facts, ADDED, ASKED_OF_THE_GPU, ASKED_REACHED,
    ASKED_TOGETHER, BOUND, CHANGED, DRAWING, FRAMES, GPU_SIGNALS, HELD_AT, HOST_SETS, KERNEL,
    MANAGED_BYTES, NESTED, NESTED_BUFFER, NEVER_REACHED, QUEUE_MAX, RELEASES, SAMPLE_COUNTS,
    SETTLING, SIDE, STEPS, TEXEL_WORDS, WORDS,
};
use crate::case::{Answer, Failure, Handle, Side};
use crate::event_orders::{Status, COMPLETION};
use crate::function_facts::{constant_values, ConstantAt, ConstantValue};
use crate::transcript::Value;
use ash::vk;
use metal2vulkan::metal::DataType;
use metal2vulkan::reflection::StructType;
use metal2vulkan::Budget;
use metal2vulkan_runtime as rt;
use std::sync::mpsc;

/// One `apr_words` dispatch over `threads` threads: `to[i] = from[i] * k[0] + k[1]`.
pub(super) fn words_dispatch(
    encoder: &mut rt::ComputeCommandEncoder,
    (to, to_at): (&rt::Buffer, usize),
    (from, from_at): (&rt::Buffer, usize),
    k: [u32; 2],
    threads: usize,
) -> Answer<()> {
    let k: Vec<u8> = k.iter().flat_map(|word| word.to_le_bytes()).collect();
    (encoder.set_buffer(Some(to), to_at as u64, 0)).map_err(of_rt)?;
    (encoder.set_buffer(Some(from), from_at as u64, 1)).map_err(of_rt)?;
    encoder.set_bytes(&k, 2).map_err(of_rt)?;
    (encoder.dispatch_threads([threads as u32, 1, 1], [threads.min(8) as u32, 1, 1])).map_err(of_rt)
}

/// A compute encoder on `command_buffer` with `state` set.
pub(super) fn compute(
    command_buffer: &rt::CommandBuffer,
    dispatch_type: rt::DispatchType,
    state: &rt::ComputePipelineState,
) -> Answer<rt::ComputeCommandEncoder> {
    let mut encoder = (command_buffer.compute_command_encoder(dispatch_type)).map_err(of_rt)?;
    encoder.set_compute_pipeline_state(state).map_err(of_rt)?;
    Ok(encoder)
}

/// The bytes of a Shared buffer as words.
pub(super) fn words_of(buffer: &rt::Buffer, words: usize) -> Answer<Vec<u32>> {
    let bytes = read(buffer, 4 * words as u64)?;
    Ok((bytes.as_chunks::<4>().0.iter())
        .map(|word| u32::from_le_bytes(*word))
        .collect())
}

/// Write `words` into a buffer the host reaches and no command uses, from `at` bytes.
pub(super) fn write_words(buffer: &rt::Buffer, at: usize, words: &[u32]) -> Answer<()> {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    write_bytes(buffer, at, &bytes)
}

/// The same, as bytes.
pub(super) fn write_bytes(buffer: &rt::Buffer, at: usize, bytes: &[u8]) -> Answer<()> {
    let to = host_address(buffer)?;
    // SAFETY: the probe made the buffer to hold these bytes from `at`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            to.as_ptr().cast::<u8>().add(at),
            bytes.len(),
        );
    }
    Ok(())
}

/// Commit `command_buffer` and answer the status it ends with.
pub(super) fn run(command_buffer: &rt::CommandBuffer) -> Answer<Status> {
    command_buffer.commit().map_err(of_rt)?;
    Ok(settled(command_buffer, COMPLETION))
}

impl RtSide<'_> {
    /// [`crate::case::Side::api_probe`].
    pub(super) fn answer_probe(&mut self, probe: ApiProbe, library: Handle) -> Answer<Facts> {
        match probe {
            ApiProbe::Fences(encoders) => self.encoder_chain(library, encoders, true),
            ApiProbe::StageBarriers(encoders) => self.encoder_chain(library, encoders, false),
            ApiProbe::ComputePasses => self.compute_passes(library),
            ApiProbe::QueueForms => self.queue_forms(library),
            ApiProbe::Listeners => self.listeners(),
            ApiProbe::Arguments => self.arguments(library),
            ApiProbe::LibraryReflection => self.library_reflection(library),
            ApiProbe::ExecutionWidth => self.execution_width(library),
            ApiProbe::DeviceQueries => self.queries(),
            ApiProbe::DeviceAndTypes => self.device_and_types(library),
            ApiProbe::FunctionHandlers => self.function_handlers(library),
            ApiProbe::HandlerCommits => self.handler_commits(library),
            ApiProbe::ModifiedRanges => self.modified_ranges(library),
            ApiProbe::HandlerReleases => self.handler_releases(library),
        }
    }

    /// The compute pipeline of a stage.
    pub(super) fn state_of(&self, stage: rt::StageSource) -> Answer<rt::ComputePipelineState> {
        let on = self.on;
        (on.device)
            .new_compute_pipeline_state(&rt::ComputePipelineDescriptor::new(stage), |samplers| {
                Ok(on.sampler_ids(samplers))
            })
            .map_err(|error| on.failure(&error))
    }

    /// The compute pipeline of the library's `entry`.
    pub(super) fn state_named(
        &self,
        library: Handle,
        entry: &str,
    ) -> Answer<rt::ComputePipelineState> {
        self.state_of(self.kernel(library, entry)?)
    }

    /// A Shared buffer of `count` words, `words` at its start.
    pub(super) fn shared_words(&self, words: &[u32], count: usize) -> Answer<rt::Buffer> {
        let buffer = self.scratch(rt::MemoryClass::Shared, 4 * count as u64)?;
        write_words(&buffer, 0, words)?;
        Ok(buffer)
    }

    /// The chain of [`ApiProbe::Fences`] and [`ApiProbe::StageBarriers`].
    fn encoder_chain(&self, library: Handle, encoders: Encoders, by_fence: bool) -> Answer<Facts> {
        let on = self.on;
        let queue = self.own_queue()?;
        let words = self.state_named(library, "apr_words")?;
        let texels = self.state_named(library, "apr_texels")?;
        let mut descriptor = rt::RenderPipelineDescriptor::new(self.kernel(library, "apr_rect")?);
        descriptor.fragment = Some(self.kernel(library, "apr_colour")?);
        descriptor.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(
            rt::PixelFormat::RGBA8Unorm,
        ));
        let drawing = (on.device)
            .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        let params = self.scratch(rt::MemoryClass::Private, 32)?;
        let texel_words = self.scratch(rt::MemoryClass::Private, 4 * TEXEL_WORDS as u64)?;
        let mut target = rt::TextureDescriptor::new(
            rt::TextureType::Type2D,
            rt::PixelFormat::RGBA8Unorm,
            SIDE,
            SIDE,
        );
        target.usage = rt::TextureUsage::RENDER_TARGET | rt::TextureUsage::SHADER_READ;
        target.storage_mode = rt::StorageMode::Private;
        let index = on.next_index(rt::IndexClass::Texture);
        let target = (on.device.new_texture(&target, Some(index))).map_err(of_rt)?;
        let fences = [(); 3].map(|()| on.device.new_fence());
        let mut facts = Facts::new();
        for frame in 0..FRAMES {
            let given = self.shared_words(&chain_words(frame), 8)?;
            let out = self.shared_words(&[], TEXEL_WORDS)?;
            let mut made = vec![queue.command_buffer().map_err(of_rt)?];
            for at in 0..4 {
                if at > 0 && encoders == Encoders::OfTheirOwn {
                    made.push(queue.command_buffer().map_err(of_rt)?);
                }
                // A pass is cut only where nothing before it waits for its commit.
                let alone = made.len() == 1;
                let command_buffer = made.last_mut().expect("one was made above");
                let after = (at > 0 && by_fence).then(|| &fences[at - 1]);
                match at {
                    0 | 2 => {
                        let state = if at == 0 { &words } else { &texels };
                        let mut encoder = compute(command_buffer, rt::DispatchType::Serial, state)?;
                        match after {
                            Some(fence) => encoder.wait_for_fence(fence).map_err(of_rt)?,
                            None if at > 0 => encoder.barrier_after_queue_stages(),
                            None => {}
                        }
                        if at == 0 {
                            words_dispatch(&mut encoder, (&params, 0), (&given, 0), [1, 0], 8)?;
                        } else {
                            encoder.set_texture(Some(&target), 0).map_err(of_rt)?;
                            (encoder.set_buffer(Some(&texel_words), 0, 0)).map_err(of_rt)?;
                            let side = [SIDE, SIDE, 1];
                            encoder.dispatch_threads(side, side).map_err(of_rt)?;
                        }
                        if by_fence {
                            encoder.update_fence(&fences[at]).map_err(of_rt)?;
                        }
                        encoder.end_encoding();
                    }
                    1 => {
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
                        let mut encoder =
                            (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
                        match after {
                            Some(fence) => encoder.wait_for_fence(fence).map_err(of_rt)?,
                            None => encoder.barrier_after_queue_stages(),
                        }
                        encoder.set_render_pipeline_state(&drawing).map_err(of_rt)?;
                        (encoder.set_vertex_buffer(Some(&params), 0, 0)).map_err(of_rt)?;
                        (encoder.set_fragment_buffer(Some(&params), 16, 0)).map_err(of_rt)?;
                        if alone {
                            self.ahead_of_a_draw(&queue, command_buffer, &mut encoder)?;
                        }
                        (encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, 6, 1, 0))
                            .map_err(of_rt)?;
                        if by_fence {
                            encoder.update_fence(&fences[at]).map_err(of_rt)?;
                        }
                        encoder.end_encoding();
                    }
                    _ => {
                        let mut encoder = command_buffer.blit_command_encoder().map_err(of_rt)?;
                        match after {
                            Some(fence) => encoder.wait_for_fence(fence).map_err(of_rt)?,
                            None => encoder.barrier_after_queue_stages(),
                        }
                        let bytes = 4 * TEXEL_WORDS as u64;
                        (encoder.copy_from_buffer_to_buffer(&texel_words, 0, &out, 0, bytes))
                            .map_err(of_rt)?;
                        encoder.end_encoding();
                    }
                }
            }
            let (last, ahead) = made.split_last().expect("one was made above");
            for command_buffer in ahead {
                command_buffer.commit().map_err(of_rt)?;
            }
            facts = facts
                .value(format!("frame/{frame}/status"), run(last)?.value())
                .words(
                    format!("frame/{frame}/texels"),
                    &words_of(&out, TEXEL_WORDS)?,
                );
        }
        Ok(facts)
    }

    /// [`ApiProbe::ComputePasses`].
    fn compute_passes(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let mut facts = Facts::new();
        for (name, dispatch_type) in [
            ("as-made", rt::DispatchType::Serial),
            ("serial", rt::DispatchType::Serial),
            ("concurrent", rt::DispatchType::Concurrent),
        ] {
            let between = [
                self.scratch(rt::MemoryClass::Private, 4 * WORDS as u64)?,
                self.scratch(rt::MemoryClass::Private, 4 * WORDS as u64)?,
            ];
            let out = self.shared_words(&[], WORDS)?;
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            let mut encoder = compute(&command_buffer, dispatch_type, &state)?;
            let along = [&given, &between[0], &between[1], &out];
            for (at, k) in STEPS.into_iter().enumerate() {
                if at > 0 && dispatch_type == rt::DispatchType::Concurrent {
                    encoder.memory_barrier();
                }
                words_dispatch(&mut encoder, (along[at + 1], 0), (along[at], 0), k, WORDS)?;
            }
            encoder.end_encoding();
            facts = facts
                .value(
                    format!("{name}/dispatch-type"),
                    Value::unit_variant(format!("{dispatch_type:?}")),
                )
                .value(format!("{name}/status"), run(&command_buffer)?.value())
                .words(format!("{name}/words"), &words_of(&out, WORDS)?);
        }
        Ok(facts)
    }

    /// [`ApiProbe::QueueForms`].
    fn queue_forms(&mut self, library: Handle) -> Answer<Facts> {
        let slots = self.slots(Some(QUEUE_MAX), QUEUE_MAX + 2)?;
        let queue = (self.on.device.new_command_queue(QUEUE_MAX)).map_err(of_rt)?;
        let state = self.state_named(library, "apr_words")?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let out = self.shared_words(&[], WORDS)?;
        let half = WORDS / 2;
        let dropped = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&dropped, rt::DispatchType::Serial, &state)?;
        words_dispatch(&mut encoder, (&out, 0), (&given, 0), [1, 0], half)?;
        encoder.end_encoding();
        drop(dropped);
        let unretained = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&unretained, rt::DispatchType::Serial, &state)?;
        let second = 4 * half;
        words_dispatch(&mut encoder, (&out, second), (&given, second), [2, 1], half)?;
        encoder.end_encoding();
        let status = run(&unretained)?;
        Ok(Facts::new()
            .count("max-as-made", u64::from(QUEUE_COMMAND_BUFFERS))
            .count("max-as-set", u64::from(QUEUE_MAX))
            .with(slots.node("made-for-two"))
            .value("unretained/status", status.value())
            .words("words", &words_of(&out, WORDS)?))
    }

    /// [`ApiProbe::Listeners`].
    fn listeners(&self) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        event.set_signaled_value(HELD_AT);
        let (sender, handed) = mpsc::channel::<(usize, u64)>();
        let mut listening = 0;
        let mut listen = |asked: u64| {
            let (at, sender) = (listening, sender.clone());
            listening += 1;
            (event.notify_listener(asked, move |value| {
                let _ = sender.send((at, value));
            }))
            .map_err(of_rt)
        };
        listen(ASKED_REACHED)?;
        let reached = handed.recv_timeout(BOUND).ok();
        listen(ASKED_OF_THE_GPU)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        (command_buffer.encode_signal_event(event.as_event(), GPU_SIGNALS)).map_err(of_rt)?;
        let status = run(&command_buffer)?;
        let of_the_gpu = handed.recv_timeout(BOUND).ok();
        for asked in ASKED_TOGETHER {
            listen(asked)?;
        }
        listen(NEVER_REACHED)?;
        event.set_signaled_value(HOST_SETS);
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
            event.signaled_value(),
        ))
    }

    /// [`ApiProbe::Arguments`]: the runtime's consumer answers `MTLArgument`s from the bindings.
    fn arguments(&self, library: Handle) -> Answer<Facts> {
        let kernel = self.kernel_bindings(library, KERNEL)?;
        let [vertex, fragment] = DRAWING;
        let mut descriptor = rt::RenderPipelineDescriptor::new(self.kernel(library, vertex)?);
        descriptor.fragment = Some(self.kernel(library, fragment)?);
        descriptor.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(
            rt::PixelFormat::RGBA8Unorm,
        ));
        let held = (descriptor.reflection(&Budget::standard()))
            .map_err(|error| self.on.translation_failure(&error))?;
        Ok(Facts::new()
            .bindings("kernel", &kernel)
            .bindings("vertex", &all(held.vertex_bindings()))
            .bindings("fragment", &all(held.fragment_bindings()))
            .bindings("tile", &all(held.tile_bindings())))
    }

    /// [`ApiProbe::LibraryReflection`].
    fn library_reflection(&self, library: Handle) -> Answer<Facts> {
        let library = self.held_library(library)?;
        let [vertex, fragment] = DRAWING;
        let mut facts = Facts::new();
        for (name, entry) in [
            ("kernel", KERNEL),
            ("vertex", vertex),
            ("fragment", fragment),
        ] {
            let reflection = (library.function(entry))
                .and_then(|function| function.reflection(&Budget::standard()))
                .map_err(|error| self.on.translation_failure(&error))?
                .ok_or_else(|| Failure::named("NoReflection", entry))?;
            facts = facts.bindings(name, &all(reflection.bindings()));
        }
        Ok(facts.truth("of-a-name-it-lacks", library.function("apr_absent").is_ok()))
    }

    /// [`ApiProbe::ExecutionWidth`].
    fn execution_width(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_width")?;
        let width = state.thread_execution_width();
        let words = 8 * width as usize;
        let out = self.shared_words(&[], words)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
        encoder.set_buffer(Some(&out), 0, 0).map_err(of_rt)?;
        let threads = [2 * width, 1, 1];
        encoder.dispatch_threads(threads, threads).map_err(of_rt)?;
        encoder.end_encoding();
        let status = run(&command_buffer)?;
        Ok(Facts::new()
            .value("status", status.value())
            .width(width, &words_of(&out, words)?))
    }

    /// [`ApiProbe::DeviceQueries`].
    fn queries(&self) -> Answer<Facts> {
        let device = &self.on.device;
        let mut facts = Facts::new();
        for count in SAMPLE_COUNTS {
            facts = facts.truth(
                format!("sample-count/{count}"),
                device.supports_texture_sample_count(count),
            );
        }
        for (name, format) in [
            ("r8unorm", rt::PixelFormat::R8Unorm),
            ("rgba8unorm", rt::PixelFormat::RGBA8Unorm),
            ("r32uint", rt::PixelFormat::R32Uint),
            ("rgba32float", rt::PixelFormat::RGBA32Float),
        ] {
            let alignment = (device.minimum_texture_buffer_alignment(format)).map_err(of_rt)?;
            facts = facts.truth(
                format!("texture-buffer-alignment/{name}/is-a-power-of-two-up-to-256"),
                alignment.is_power_of_two() && alignment <= 256,
            );
        }
        let threadgroup = device.max_threadgroup_memory_length();
        Ok(facts
            .truth(
                "threadgroup-memory/is-a-multiple-of-16",
                threadgroup.is_multiple_of(16),
            )
            .truth(
                "threadgroup-memory/is-16-kib-or-more",
                threadgroup >= 16 << 10,
            )
            .truth("function-pointers", device.supports_function_pointers())
            .truth(
                "function-pointers-from-render",
                device.supports_function_pointers_from_render(),
            ))
    }

    /// [`ApiProbe::DeviceAndTypes`]: the devices listed are the ones an instance enumerates, and
    /// one of them is the case's where its `deviceUUID` is. The translator's type objects have no
    /// type above them, so what each says it is is the data type of the member that holds it.
    fn device_and_types(&self, library: Handle) -> Answer<Facts> {
        let device = &self.on.device;
        let uuid = |instance: &ash::Instance, physical: vk::PhysicalDevice| {
            let mut ids = vk::PhysicalDeviceVulkan11Properties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
            // SAFETY: the physical device is of `instance`, which is live for the call.
            unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
            ids.device_uuid
        };
        let raw = device.raw();
        let own = uuid(raw.instance, raw.physical_device);
        let instance = rt::Instance::new(&[]).map_err(of_rt)?;
        let listed = (instance.physical_devices().map_err(of_rt)?.iter())
            .filter(|listed| uuid(instance.raw().1, listed.raw()) == own)
            .count();
        let facts = Facts::new()
            .truth(
                "device/programmable-sample-positions",
                device.programmable_sample_positions_supported(),
            )
            .truth("device/unified-memory", device.has_unified_memory())
            .truth(
                "device/float32-filtering",
                (device.translator().metal_properties()).supports_32bit_float_filtering,
            )
            .count("device/times-listed", listed as u64);
        let kernel = self.kernel(library, NESTED)?;
        let reflection = (rt::ComputePipelineDescriptor::new(kernel))
            .reflection(&Budget::standard())
            .map_err(|error| self.on.translation_failure(&error))?;
        let held = (reflection.bindings().iter())
            .find(|binding| binding.name() == NESTED_BUFFER)
            .and_then(|binding| binding.buffer())
            .ok_or_else(|| Failure::named("NoBinding", NESTED_BUFFER))?;
        let whole = (held.buffer_struct_type())
            .ok_or_else(|| Failure::named("NoStructType", NESTED_BUFFER))?;
        Ok(members(facts, "types", held.buffer_data_type(), &whole))
    }

    /// [`ApiProbe::FunctionHandlers`]: the runtime's functions are made in the call, and its
    /// consumer hands them to the handler, so both creations are one here.
    fn function_handlers(&self, library: Handle) -> Answer<Facts> {
        let library = self.held_library(library)?;
        let added = [ConstantValue {
            at: ConstantAt::Index(0),
            data_type: DataType::UInt,
            bytes: ADDED.to_le_bytes().to_vec(),
        }];
        let queue = self.own_queue()?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let mut facts = Facts::new();
        for name in ["by-name", "by-descriptor"] {
            let function = (library.function("apr_constant"))
                .map_err(|error| self.on.translation_failure(&error))?;
            let named = function.info().name.to_owned();
            let mut function = rt::FunctionDescriptor::new(function);
            function.constants = constant_values(&added);
            function.specialized = true;
            let state = self.state_of(rt::StageSource::Function(function))?;
            let out = self.shared_words(&[], WORDS)?;
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
            encoder.set_buffer(Some(&out), 0, 0).map_err(of_rt)?;
            encoder.set_buffer(Some(&given), 0, 1).map_err(of_rt)?;
            (encoder.dispatch_threads([WORDS as u32, 1, 1], [8, 1, 1])).map_err(of_rt)?;
            encoder.end_encoding();
            facts = facts
                .truth(format!("{name}/handed"), true)
                .truth(format!("{name}/error"), false)
                .value(format!("{name}/name"), Value::unit_variant(named))
                .value(format!("{name}/status"), run(&command_buffer)?.value())
                .words(format!("{name}/words"), &words_of(&out, WORDS)?);
        }
        let absent = library.function("apr_absent");
        Ok(facts
            .truth("absent/handed", absent.is_ok())
            .truth("absent/error", absent.is_err()))
    }

    /// [`ApiProbe::HandlerCommits`].
    fn handler_commits(&self, library: Handle) -> Answer<Facts> {
        let (queue, other) = (self.own_queue()?, self.own_queue()?);
        let state = self.state_named(library, "apr_words")?;
        let third_of = 4 * WORDS;
        let words = self.shared_words(&ramp(1, WORDS), 4 * WORDS)?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let waiting = other.command_buffer().map_err(of_rt)?;
        (waiting.encode_wait_for_event(event.as_event(), 1)).map_err(of_rt)?;
        let mut encoder = compute(&waiting, rt::DispatchType::Serial, &state)?;
        words_dispatch(
            &mut encoder,
            (&words, 3 * third_of),
            (&words, 2 * third_of),
            STEPS[2],
            WORDS,
        )?;
        encoder.end_encoding();
        waiting.commit().map_err(of_rt)?;
        // Raised wherever the probe returns from here, so no refusal leaves it held.
        let raise = super::events::Raise(&event);
        let first = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&first, rt::DispatchType::Serial, &state)?;
        words_dispatch(
            &mut encoder,
            (&words, third_of),
            (&words, 0),
            STEPS[0],
            WORDS,
        )?;
        encoder.end_encoding();
        let (sender, second_made) = mpsc::channel();
        let (own_words, own_event) = (words.clone(), event.clone());
        (first.add_completed_handler(move |_: &rt::CommandBuffer| {
            let made = (queue.command_buffer().map_err(of_rt)).and_then(|second| {
                let mut encoder = compute(&second, rt::DispatchType::Serial, &state)?;
                words_dispatch(
                    &mut encoder,
                    (&own_words, 2 * third_of),
                    (&own_words, third_of),
                    STEPS[1],
                    WORDS,
                )?;
                encoder.end_encoding();
                (second.add_completed_handler(move |_: &rt::CommandBuffer| {
                    own_event.set_signaled_value(1);
                }))
                .map_err(of_rt)?;
                second.commit().map_err(of_rt)
            });
            let _ = sender.send(made.is_ok());
        }))
        .map_err(of_rt)?;
        let first = run(&first)?;
        let second = second_made.recv_timeout(BOUND).unwrap_or(false);
        let last = settled(&waiting, COMPLETION);
        drop(raise);
        Ok(Facts::new()
            .value("first/status", first.value())
            .truth("second/committed-in-the-handler", second)
            .value("waiting/status", last.value())
            .words("words", &words_of(&words, 4 * WORDS)?))
    }

    /// [`ApiProbe::HandlerReleases`].
    fn handler_releases(&self, library: Handle) -> Answer<Facts> {
        let other = self.own_queue()?;
        let event = self.on.device.new_shared_event().map_err(of_rt)?;
        let kept = self.state_named(library, "apr_words")?;
        let mut facts = Facts::new();
        for (at, value) in (1u64..).step_by(2).take(RELEASES).enumerate() {
            let round = self.handler_release(library, &other, &kept, &event, value);
            // A command buffer a refusal left held is released before the probe returns.
            event.set_signaled_value(value + 1);
            facts = facts.with(round?.node(at.to_string()));
        }
        Ok(facts)
    }

    /// One queue and one state of [`RtSide::handler_releases`], the event at `value` once they are
    /// gone.
    fn handler_release(
        &self,
        library: Handle,
        other: &rt::CommandQueue,
        kept: &rt::ComputePipelineState,
        event: &rt::SharedEvent,
        value: u64,
    ) -> Answer<Facts> {
        let half = 4 * WORDS;
        let words = self.shared_words(&ramp(value as u32, WORDS), 3 * WORDS)?;
        let waiting = other.command_buffer().map_err(of_rt)?;
        (waiting.encode_wait_for_event(event.as_event(), value)).map_err(of_rt)?;
        let mut encoder = compute(&waiting, rt::DispatchType::Serial, kept)?;
        words_dispatch(
            &mut encoder,
            (&words, 2 * half),
            (&words, half),
            STEPS[1],
            WORDS,
        )?;
        encoder.end_encoding();
        (waiting.encode_signal_event(event.as_event(), value + 1)).map_err(of_rt)?;
        waiting.commit().map_err(of_rt)?;
        let (sender, heard) = mpsc::channel();
        (event.notify_listener(value + 1, move |value| {
            let _ = sender.send(value);
        }))
        .map_err(of_rt)?;

        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_words")?;
        let first = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&first, rt::DispatchType::Serial, &state)?;
        words_dispatch(&mut encoder, (&words, half), (&words, 0), STEPS[0], WORDS)?;
        encoder.end_encoding();
        let own_event = event.clone();
        (first.add_completed_handler(move |_: &rt::CommandBuffer| {
            drop((queue, state));
            own_event.set_signaled_value(value);
        }))
        .map_err(of_rt)?;
        let ended = run(&first)?;
        drop(first);
        let told = heard.recv_timeout(BOUND).unwrap_or(0);
        Ok(Facts::new()
            .value("status", ended.value())
            .value("waiting", settled(&waiting, COMPLETION).value())
            .count("heard", told)
            .words("words", &words_of(&words, 3 * WORDS)?))
    }

    /// [`ApiProbe::ModifiedRanges`].
    fn modified_ranges(&mut self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let state = self.state_named(library, "apr_words")?;
        let managed = self.managed_buffer(MANAGED_BYTES as usize)?;
        let managed = self.held(managed)?;
        let out = self.shared_words(&[], 3 * WORDS)?;
        let mut facts = Facts::new();
        for (at, (bytes, first)) in [(0..MANAGED_BYTES, 1), (CHANGED, 1000)]
            .into_iter()
            .enumerate()
        {
            let length = bytes.end - bytes.start;
            write_words(
                managed,
                bytes.start as usize,
                &ramp(first, length as usize / 4),
            )?;
            (managed.did_modify_range(bytes.start, length)).map_err(of_rt)?;
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
            words_dispatch(
                &mut encoder,
                (&out, at * 4 * WORDS),
                (managed, 0),
                [1, 0],
                WORDS,
            )?;
            encoder.end_encoding();
            if at == 1 {
                let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
                let to = 8 * WORDS as u64;
                (blit.copy_from_buffer_to_buffer(managed, 0, &out, to, MANAGED_BYTES))
                    .map_err(of_rt)?;
                blit.end_encoding();
            }
            facts = facts.value(format!("status/{at}"), run(&command_buffer)?.value());
        }
        Ok(facts.words("words", &words_of(&out, 3 * WORDS)?))
    }
}

/// What the struct `of` is, `held`, and what each of its members' type objects is under it, as the
/// Metal side walks them.
fn members(facts: Facts, name: &str, held: DataType, of: &StructType<'_>) -> Facts {
    let kind = |facts: Facts, name: &str, held: DataType| facts.count(name, held.as_raw().into());
    let mut facts = kind(facts, name, held);
    for member in of.members() {
        let name = format!("{name}/{}", member.name());
        if let Some(of) = member.struct_type() {
            facts = members(facts, &name, member.data_type(), &of);
        }
        if let Some(of) = member.array_type() {
            facts = kind(facts, &name, member.data_type());
            if let Some(element) = of.element_struct_type() {
                let name = format!("{name}/element");
                facts = members(facts, &name, of.element_type(), &element);
            }
        }
        if member.pointer_type().is_some() || member.texture_reference_type().is_some() {
            facts = kind(facts, &name, member.data_type());
        }
    }
    facts
}
