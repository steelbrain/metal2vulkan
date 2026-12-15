//! Textures of `Memoryless` storage, which are made as Private ones are.
//!
//! - Under a device cfg, on every device of the cfg's kind, as `MTLResource.h` says of memoryless
//!   storage ("Blit operations are disallowed") and plain Metal fails the command buffer
//!   (`MTLCommandBufferErrorInvalidResource`, probes `memoryless_uses.m` and `memoryless_more.m`):
//!   a blit that reads or writes a memoryless texture, a copy out of it or into it, between it and
//!   a texture or a buffer, with an option or without, of no texel too, and mipmaps of two levels,
//!   each in a command buffer of its own, answers `Ok` and records nothing, a fill after it in the
//!   command buffer runs, and the command buffer ends in `CommandBufferStatus::Error` with
//!   `CommandBufferError::InvalidResource`; mipmaps of one level record nothing and fail nothing,
//!   as plain Metal's call fails nothing, in the queue's next command buffer, which completes.
//!   Every view of one is `Refusal::MemorylessView`, as plain Metal answers nil (probe
//!   `memoryless_uses.m`), of its own format, another, a swizzle or a range past its levels, while
//!   a Private texture of the same descriptor makes its view.
//! - Under a device cfg, on every device of the cfg's kind, as plain Metal fails a command buffer
//!   whose draw or dispatch reads a memoryless texture through a texture slot its function uses,
//!   or that uses one as a resource, with `InvalidResource` (probe `memoryless_bind.m`), each in a
//!   command buffer of its own: the harness's `sample_down` sampling one at its slot 0, a compute
//!   encoder's `use_resource` of one, `first_texel_fragment` reading one at its fragment slot 0,
//!   and a render encoder's `use_resource` of one each answer `Ok`, record nothing (the kernel's
//!   destination keeps its bytes, the pass's clear stands), and end the command buffer in
//!   `InvalidResource`; with the memoryless texture at a slot the function does not use (the
//!   kernel's slot 2, the fragment slot 1), the work runs with its texels and its command buffer
//!   completes. A pass whose 4-sample colour attachment resolves into a memoryless texture ends
//!   its command buffer in `InvalidResource` too, as plain Metal's (the header of probe
//!   `memoryless_late_store_action.m`), and one that resolves into a Private texture completes.
//!   `llvm-as` assembles the fixtures; without it the test skips visibly.
//! - Under a device cfg, on every device of the cfg's kind, as `MTLHeap.h` lets a heap of either
//!   mode make a texture of memoryless storage: placed in a Private heap and in a Shared one, at
//!   0, at the heap's end and past it, it is an image of its own, in no heap's memory and in the
//!   heap's use, as plain Metal makes one at any offset of a placement heap, past its end too, and
//!   takes none of the heap (probe `memoryless_load_heap.m`); a Private texture placed past the
//!   heap's end is still `Refusal::HeapTexturePlace`.
//! - Under a device cfg, on every device of the cfg's kind: a memoryless texture's image takes
//!   the bytes a Private one's does, at the lifted walk's shapes (2D, one sample, `RenderTarget`;
//!   `RG16Float`, `Depth32Float_Stencil8`, `RGBA16Float` and `BGRA8Unorm`; 1920 x 1080 and 3840 x
//!   2160), each device's printed as a `memoryless bytes:` line.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::tests::command::on_device::{
        each_device, each_device_in_both_time_forms, finished, HOST_MARGIN,
    };
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, state, target as color_target, Buffers,
    };
    use crate::tests::labels::Label;
    use crate::tests::no_constexpr_samplers;
    use crate::tests::slot_usage::on_device::{kernel, texels, texture, FILL, TEXEL};
    use crate::texture::TextureObject;
    use crate::{
        host_time, BlitCommandEncoder, BlitOption, BufferLayout, CommandBuffer, CommandBufferError,
        CommandBufferStatus, DispatchType, Error, HeapRange, IndexClass, MemoryClass, PixelFormat,
        PrimitiveType, Refusal, Resource, ResourceUsage, SamplerDescriptor, StorageMode,
        TextureDescriptor, TexturePlace, TextureSwizzle, TextureSwizzleChannels, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::fixtures_dir;
    use std::sync::{Arc, Mutex};

    const SIDE: u32 = 16;

    /// A 2D `RGBA8Unorm` render target of `SIDE` x `SIDE` texels, `levels` levels and
    /// `storage_mode`.
    fn target(storage_mode: StorageMode, levels: u32) -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = storage_mode;
        d.mipmap_level_count = levels;
        d
    }

    /// Commits `command_buffer` and waits for its end, which is `InvalidResource` where `fails`
    /// and else a completion with no error.
    fn ended(name: &str, what: &str, command_buffer: &CommandBuffer, fails: bool) {
        command_buffer.commit().expect("a commit");
        finished(name, command_buffer);
        let (status, error) = match fails {
            true => (
                CommandBufferStatus::Error,
                Some(CommandBufferError::InvalidResource),
            ),
            false => (CommandBufferStatus::Completed, None),
        };
        assert_eq!(
            (command_buffer.status(), command_buffer.error()),
            (status, error),
            "{name}: {what}: the command buffer's end"
        );
    }

    #[test]
    fn every_device_fails_a_memoryless_texture_s_blits_refuses_its_views_and_runs_the_rest() {
        each_device(Label::MemorylessRefusals, |name, _, device| {
            let make = |d: &TextureDescriptor| {
                (device.new_texture_for_views(d))
                    .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"))
            };
            let memoryless = make(&target(StorageMode::Memoryless, 1));
            let chain = make(&target(StorageMode::Memoryless, 2));
            let private = make(&target(StorageMode::Private, 1));
            let len = (SIDE * SIDE * 4) as usize;
            let mut buffers = Buffers::new(&device);
            let bytes = buffers.of(&device, &vec![0u8; len]);
            let filled = buffers.of(&device, &vec![0u8; len]);
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(SIDE) * 4,
                bytes_per_image: 0,
            };
            let (whole, at) = ([SIDE, SIDE, 1], TexturePlace::default());
            let none = BlitOption::None;
            type Blit<'a> = &'a dyn Fn(&mut BlitCommandEncoder) -> Result<(), Error>;
            let blits: [(&str, Blit, bool); 8] = [
                (
                    "out of it",
                    &|blit| blit.copy_from_texture(&memoryless, at, whole, &private, at),
                    true,
                ),
                (
                    "into it",
                    &|blit| blit.copy_from_texture(&private, at, whole, &memoryless, at),
                    true,
                ),
                (
                    "no texel",
                    &|blit| blit.copy_from_texture(&memoryless, at, [0, 0, 1], &private, at),
                    true,
                ),
                (
                    "from a buffer",
                    &|blit| blit.copy_from_buffer(&bytes, layout, whole, &memoryless, at),
                    true,
                ),
                (
                    "from a buffer with an option",
                    &|blit| {
                        blit.copy_from_buffer_with_options(
                            &bytes,
                            layout,
                            whole,
                            &memoryless,
                            at,
                            none,
                        )
                    },
                    true,
                ),
                (
                    "into a buffer",
                    &|blit| {
                        blit.copy_from_texture_to_buffer(&memoryless, at, whole, &bytes, layout)
                    },
                    true,
                ),
                (
                    "mipmaps of two levels",
                    &|blit| blit.generate_mipmaps(&chain),
                    true,
                ),
                // One level has none to make, and plain Metal's call fails nothing: the queue's
                // next command buffer after the failed ones completes.
                (
                    "mipmaps of one level",
                    &|blit| blit.generate_mipmaps(&memoryless),
                    false,
                ),
            ];
            let queue = device.new_command_queue(4).expect("a queue");
            for (i, (what, call, fails)) in blits.into_iter().enumerate() {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = (command_buffer.blit_command_encoder())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                call(&mut blit).unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                // The rest of the command buffer runs.
                let value = 0x10 + i as u8;
                (blit.fill_buffer(&filled, 0..len as u64, value))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the fill: {error}"));
                blit.end_encoding();
                ended(name, what, &command_buffer, fails);
                let contents = filled.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds `len` bytes, which the finished fill wrote and whose
                // writes reach the host.
                let read = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) };
                assert!(
                    read.iter().all(|&byte| byte == value),
                    "{name}: {what}: the fill after it"
                );
            }

            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let swizzle = TextureSwizzleChannels {
                red: TextureSwizzle::Blue,
                green: TextureSwizzle::Green,
                blue: TextureSwizzle::Red,
                alpha: TextureSwizzle::Alpha,
            };
            let (format, plane) = (PixelFormat::RGBA8Unorm, TextureType::Type2D);
            let views = [
                (
                    "its own format",
                    memoryless.new_texture_view(format, plane, 0..1, 0..1, Some(1)),
                ),
                (
                    "its sRGB sibling",
                    memoryless.new_texture_view(
                        PixelFormat::RGBA8UnormSRGB,
                        plane,
                        0..1,
                        0..1,
                        Some(1),
                    ),
                ),
                (
                    "a swizzle",
                    memoryless.new_texture_view_with_swizzle(
                        format,
                        plane,
                        0..1,
                        0..1,
                        swizzle,
                        Some(1),
                    ),
                ),
                (
                    "a range past its levels",
                    memoryless.new_texture_view(format, plane, 0..2, 0..1, Some(1)),
                ),
            ];
            for (what, view) in views {
                let view = view.map(drop);
                assert!(
                    matches!(view, Err(Error::Refused(Refusal::MemorylessView))),
                    "{name}: a view of {what}: {view:?}"
                );
            }
            let made = private.new_texture_view(format, plane, 0..1, 0..1, Some(1));
            made.unwrap_or_else(|error| panic!("{name}: the Private texture's view: {error}"));
        });
    }

    /// A command buffer a memoryless texture's blit fails (`InvalidResource`) whose fill after it
    /// ran on the GPU, both its timestamps written, adds its run to the GPU run histogram
    /// (`Metrics::gpu_run`), which counts each command buffer with GPU times: one count, and its
    /// `gpu_end_time` less its `gpu_start_time` to `Metrics::gpu_run_nanos`; as does the same
    /// command buffer without the failing blit, which completes.
    #[test]
    fn every_device_counts_the_gpu_run_of_a_command_buffer_a_memoryless_texture_failed() {
        each_device(Label::MemorylessGpuRun, |name, _, device| {
            let make = |d: &TextureDescriptor| {
                (device.new_texture_for_views(d))
                    .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"))
            };
            let memoryless = make(&target(StorageMode::Memoryless, 1));
            let private = make(&target(StorageMode::Private, 1));
            let len = (SIDE * SIDE * 4) as usize;
            let mut buffers = Buffers::new(&device);
            let filled = buffers.of(&device, &vec![0u8; len]);
            let (whole, at) = ([SIDE, SIDE, 1], TexturePlace::default());
            let queue = device.new_command_queue(4).expect("a queue");
            let runs = || {
                let metrics = device.counters().metrics();
                (metrics.gpu_run.iter().sum::<u64>(), metrics.gpu_run_nanos)
            };
            for (what, fails, value) in [("failed", true, 0x21_u8), ("completed", false, 0x22)] {
                let (before, before_nanos) = runs();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = (command_buffer.blit_command_encoder())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                if fails {
                    (blit.copy_from_texture(&memoryless, at, whole, &private, at))
                        .unwrap_or_else(|error| panic!("{name}: the blit: {error}"));
                }
                (blit.fill_buffer(&filled, 0..len as u64, value))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the fill: {error}"));
                blit.end_encoding();
                ended(name, what, &command_buffer, fails);
                let contents = filled.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds `len` bytes, which the finished fill wrote and whose
                // writes reach the host.
                let read = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) };
                assert!(
                    read.iter().all(|&byte| byte == value),
                    "{name}: {what}: the fill ran"
                );
                let (after, after_nanos) = runs();
                let (added, nanos) = (after - before, after_nanos - before_nanos);
                let span = command_buffer.gpu_end_time() - command_buffer.gpu_start_time();
                println!(
                    "{name}: the {what} command buffer added {added} GPU runs of {nanos} ns, its \
                     GPU times {span} ns apart"
                );
                assert_eq!(
                    (added, nanos),
                    (1, span),
                    "{name}: {what}: the GPU run added"
                );
            }
        });
    }

    /// A command buffer a memoryless texture's blit fails (`InvalidResource`) whose fill after it
    /// ran on the GPU, both its timestamps written and read at its completion, reports the GPU
    /// times of that run, as Metal reports a command buffer that ended with an error after the GPU
    /// ran it: positive, no earlier than `host_time` read [`HOST_MARGIN`] before its commit, no
    /// later than the host time its completed handler reads, which follows the completion the
    /// runtime saw, and apart by its two timestamps' own span; as the same command buffer without
    /// the failing blit reports, which completes. In both of the device's forms of GPU times.
    #[test]
    fn every_device_gives_a_command_buffer_a_memoryless_texture_failed_the_gpu_times_of_its_run() {
        each_device_in_both_time_forms(Label::MemorylessErrorTimes, |name, _, device| {
            let make = |d: &TextureDescriptor| {
                (device.new_texture_for_views(d))
                    .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"))
            };
            let memoryless = make(&target(StorageMode::Memoryless, 1));
            let private = make(&target(StorageMode::Private, 1));
            let len = (SIDE * SIDE * 4) as usize;
            let mut buffers = Buffers::new(&device);
            let filled = buffers.of(&device, &vec![0u8; len]);
            let (whole, at) = ([SIDE, SIDE, 1], TexturePlace::default());
            let queue = device.new_command_queue(4).expect("a queue");
            let core = device.core();
            for (what, fails, value) in [("failed", true, 0x31_u8), ("completed", false, 0x32)] {
                lock(&core.stamped).clear();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = (command_buffer.blit_command_encoder())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                if fails {
                    (blit.copy_from_texture(&memoryless, at, whole, &private, at))
                        .unwrap_or_else(|error| panic!("{name}: the blit: {error}"));
                }
                (blit.fill_buffer(&filled, 0..len as u64, value))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the fill: {error}"));
                blit.end_encoding();
                let handled: Arc<Mutex<Option<u64>>> = Arc::default();
                let handler = Arc::clone(&handled);
                command_buffer
                    .add_completed_handler(move |_| *lock(&handler) = Some(host_time()))
                    .expect("a completed handler");
                let before = host_time();
                std::thread::sleep(HOST_MARGIN);
                ended(name, what, &command_buffer, fails);
                let handled = lock(&handled).expect("its completed handler ran");
                let stamped = lock(&core.stamped).clone();
                let pairs: Vec<_> = stamped.iter().filter(|pair| !pair.own).collect();
                let [pair] = pairs.as_slice() else {
                    panic!("{name}: {what}: its one pair of timestamps read: {stamped:?}");
                };
                let (start, end) = (
                    command_buffer.gpu_start_time(),
                    command_buffer.gpu_end_time(),
                );
                println!(
                    "{name}: the {what} command buffer's GPU times: {start} {end}, committed at \
                     {before}, its handler at {handled}"
                );
                assert!(
                    0 < before && before <= start && start <= end && end <= handled,
                    "{name}: {what}: GPU times {start} {end}, committed at {before}, its handler \
                     at {handled}"
                );
                let span = core.ticks.span(pair.start, pair.end);
                assert_eq!(
                    end - start,
                    span,
                    "{name}: {what}: its timestamps' own span"
                );
            }
        });
    }

    /// A command buffer whose one command is a memoryless texture's blit, which fails it
    /// (`InvalidResource`) and records nothing, has nothing for the GPU: it takes no submission
    /// and has no timestamp read. It reports the GPU times of a command buffer that does no work,
    /// as Metal reports positive, ordered GPU times for every command buffer measured to end with
    /// an error (`MTLCommandBuffer.h`: `GPUStartTime` "Returns zero if it has not started"): its
    /// start and end one time, positive, no earlier than the GPU end of its queue's command buffer
    /// before it and no earlier than its own kernel end. In both of the device's forms of GPU
    /// times.
    #[test]
    fn every_device_times_a_command_buffer_failed_with_nothing_for_the_gpu_as_an_empty_one() {
        each_device_in_both_time_forms(Label::MemorylessEmptyErrorTimes, |name, _, device| {
            let make = |d: &TextureDescriptor| {
                (device.new_texture_for_views(d))
                    .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"))
            };
            let memoryless = make(&target(StorageMode::Memoryless, 1));
            let private = make(&target(StorageMode::Private, 1));
            let len = (SIDE * SIDE * 4) as usize;
            let mut buffers = Buffers::new(&device);
            let filled = buffers.of(&device, &vec![0u8; len]);
            let (whole, at) = ([SIDE, SIDE, 1], TexturePlace::default());
            let queue = device.new_command_queue(4).expect("a queue");
            let core = device.core();
            // The queue's command buffer before it runs a fill, so it has a GPU end to follow.
            let first = queue.command_buffer().expect("a command buffer");
            let mut blit =
                (first.blit_command_encoder()).unwrap_or_else(|error| panic!("{name}: {error}"));
            (blit.fill_buffer(&filled, 0..len as u64, 0x41))
                .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            blit.end_encoding();
            ended(name, "the one before it", &first, false);
            lock(&core.stamped).clear();
            let before = device.counters().metrics().submissions;
            let failed = queue.command_buffer().expect("a command buffer");
            let mut blit =
                (failed.blit_command_encoder()).unwrap_or_else(|error| panic!("{name}: {error}"));
            (blit.copy_from_texture(&memoryless, at, whole, &private, at))
                .unwrap_or_else(|error| panic!("{name}: the blit: {error}"));
            blit.end_encoding();
            ended(name, "the failed one", &failed, true);
            let submissions = device.counters().metrics().submissions - before;
            assert_eq!(submissions, 0, "{name}: it took no submission");
            let stamped = lock(&core.stamped).clone();
            assert!(
                stamped.iter().all(|pair| pair.own),
                "{name}: it had no timestamp read: {stamped:?}"
            );
            let (start, end) = (failed.gpu_start_time(), failed.gpu_end_time());
            let (previous, kernel_end) = (first.gpu_end_time(), failed.kernel_end_time());
            println!(
                "{name}: the failed command buffer's GPU times: {start} {end}, the one before it \
                 ended at {previous}, its kernel end {kernel_end}"
            );
            assert_eq!(start, end, "{name}: one time");
            assert!(
                0 < start && previous <= start && kernel_end <= start,
                "{name}: GPU time {start}, the one before it ended at {previous}, its kernel end \
                 {kernel_end}"
            );
        });
    }

    #[test]
    fn every_device_fails_a_command_buffer_whose_draw_dispatch_or_use_reaches_a_memoryless_texture()
    {
        let Some(workloads) = library(&fixtures_dir().join("harness/workloads.ll")) else {
            return;
        };
        let Some(examples) = examples() else {
            return;
        };
        let sample_down = kernel(&workloads, "sample_down");
        let first_texel = descriptor(&examples, "first_texel_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::MemorylessUses, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let sampler = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: the sampler: {error}"));
            let sampling = (device.new_compute_pipeline_state(&sample_down, no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: sample_down: {error}"));
            let drawing = state(name, &device, &first_texel);
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Memoryless;
            let memoryless = (device.new_texture(&d, Some(1)))
                .unwrap_or_else(|error| panic!("{name}: the memoryless texture: {error}"));
            let (shader_read, shader_write) =
                (TextureUsage::SHADER_READ, TextureUsage::SHADER_WRITE);
            let source = texture(&device, 4, shader_read, Some(2), TEXEL);
            let bind = |what: &str, result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {what}: {error}"))
            };
            let queue = device.new_command_queue(1).expect("a queue");

            // A dispatch of `sample_down` from slot 0 into slot 1, the memoryless texture at
            // `at`, else the source at slot 0, or the encoder's use of it.
            let dispatches = [
                ("a dispatch that samples it", Some(0), true),
                (
                    "a dispatch whose kernel does not use its slot",
                    Some(2),
                    false,
                ),
                ("a compute encoder's use of it", None, true),
            ];
            for (i, (what, at, fails)) in dispatches.into_iter().enumerate() {
                let destination = texture(
                    &device,
                    2,
                    shader_read | shader_write,
                    Some(3 + i as u32),
                    [FILL; 4],
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                bind(what, encoder.set_compute_pipeline_state(&sampling));
                bind(what, encoder.set_sampler_state(Some(&sampler), 0));
                bind(what, encoder.set_texture(Some(&source), 0));
                bind(what, encoder.set_texture(Some(&destination), 1));
                match at {
                    Some(slot) => bind(what, encoder.set_texture(Some(&memoryless), slot)),
                    None => bind(
                        what,
                        encoder.use_resource(Resource::Texture(&memoryless), ResourceUsage::READ),
                    ),
                }
                bind(what, encoder.dispatch_threads([2, 2, 1], [2, 2, 1]));
                encoder.end_encoding();
                ended(name, what, &command_buffer, fails);
                // A failed command buffer's dispatch that samples the texture records nothing.
                let texel = match at {
                    Some(0) => [FILL; 4],
                    _ => TEXEL,
                };
                let wanted: Vec<u8> = (0..4).flat_map(|_| texel).collect();
                assert_eq!(
                    texels(&destination, 2),
                    wanted,
                    "{name}: {what}: the destination"
                );
            }

            // A draw of `first_texel_fragment`, which reads fragment slot 0, the memoryless
            // texture at `at`, else the source at slot 0, or the encoder's use of it.
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let draws = [
                ("a draw that reads it", Some(0), true),
                (
                    "a draw whose fragment function does not use its slot",
                    Some(1),
                    false,
                ),
                ("a render encoder's use of it", None, true),
            ];
            for (what, at, fails) in draws {
                let color = color_target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                bind(what, encoder.set_vertex_buffer(Some(&positions), 0, 0));
                bind(what, encoder.set_vertex_buffer(Some(&colors), 0, 1));
                bind(what, encoder.set_fragment_texture(Some(&source), 0));
                bind(what, encoder.set_render_pipeline_state(&drawing));
                match at {
                    Some(slot) => bind(what, encoder.set_fragment_texture(Some(&memoryless), slot)),
                    None => bind(
                        what,
                        encoder.use_resource(Resource::Texture(&memoryless), ResourceUsage::READ),
                    ),
                }
                bind(
                    what,
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                );
                encoder.end_encoding();
                ended(name, what, &command_buffer, fails);
                // A failed command buffer's draw that reads the texture records nothing: the
                // pass's clear stands.
                let texel = match at {
                    Some(0) => [0, 0, 0, 255],
                    _ => TEXEL,
                };
                let seen = read(&color, 4);
                assert!(
                    seen.chunks(4).all(|pixel| pixel == texel),
                    "{name}: {what}: every pixel {texel:?}, read {:?}",
                    &seen[..4]
                );
            }

            // A pass whose 4-sample colour attachment resolves into a texture of `storage_mode`.
            let mut samples = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::RGBA8Unorm,
                4,
                4,
            );
            samples.sample_count = 4;
            samples.usage = TextureUsage::RENDER_TARGET;
            samples.storage_mode = StorageMode::Private;
            let samples = (device.new_texture_for_views(&samples))
                .unwrap_or_else(|error| panic!("{name}: the 4-sample target: {error}"));
            for (what, storage_mode, fails) in [
                (
                    "a pass that resolves into it",
                    StorageMode::Memoryless,
                    true,
                ),
                (
                    "a pass that resolves into a Private texture",
                    StorageMode::Private,
                    false,
                ),
            ] {
                let mut d =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = storage_mode;
                let resolved = (device.new_texture_for_views(&d))
                    .unwrap_or_else(|error| panic!("{name}: {what}: the resolve texture: {error}"));
                let mut descriptor = crate::RenderPassDescriptor::default();
                let c = &mut descriptor.color_attachments[0];
                c.texture = Some(samples.clone());
                c.load_action = crate::LoadAction::Clear;
                c.store_action = crate::StoreAction::MultisampleResolve;
                c.resolve_texture = Some(resolved);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encoder = (command_buffer.render_command_encoder(&descriptor))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                encoder.end_encoding();
                ended(name, what, &command_buffer, fails);
            }
            println!(
                "{name}: a dispatch and a draw that read a memoryless texture, each encoder's use \
                 of one, and a pass that resolves into one fail their command buffers with \
                 InvalidResource, the dispatch and the draw recording nothing; at a slot their \
                 functions do not use, the work runs, and a resolve into a Private texture \
                 completes"
            );
        });
    }

    #[test]
    fn every_device_makes_a_memoryless_texture_in_a_heap_an_image_of_its_own() {
        each_device(Label::MemorylessHeap, |name, _, device| {
            let mut d = target(StorageMode::Memoryless, 1);
            (d.width, d.height) = (64, 64);
            for class in [MemoryClass::Private, MemoryClass::Shared] {
                let block = (device.take_block(class, class.block_len()))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let heap = HeapRange {
                    block: block.id,
                    offset: 0,
                    len: 4 << 20,
                };
                for offset in [0, heap.len, 2 * heap.len + 1] {
                    let texture = (device.new_heap_texture_for_views(&d, heap, offset))
                        .unwrap_or_else(|error| panic!("{name}: {class:?} at {offset}: {error}"));
                    let object = TextureObject::object(&texture);
                    assert!(
                        object.placement().is_none() && object.heap_block() == Some(block.id),
                        "{name}: {class:?} at {offset}: an image of its own, in the heap's use"
                    );
                }
                if class == MemoryClass::Private {
                    let twin = target(StorageMode::Private, 1);
                    let past = device.new_heap_texture_for_views(&twin, heap, heap.len);
                    let past = past.map(drop);
                    assert!(
                        matches!(past, Err(Error::Refused(Refusal::HeapTexturePlace { .. }))),
                        "{name}: a Private texture placed past the heap's end: {past:?}"
                    );
                }
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    #[test]
    fn every_device_holds_a_memoryless_texture_in_a_private_texture_s_bytes() {
        let formats = [
            PixelFormat::RG16Float,
            PixelFormat::Depth32FloatStencil8,
            PixelFormat::RGBA16Float,
            PixelFormat::BGRA8Unorm,
        ];
        each_device(Label::MemorylessBytes, |name, _, device| {
            for pixel_format in formats {
                for (width, height) in [(1920, 1080), (3840, 2160)] {
                    let shaped = |storage_mode| {
                        let mut d = TextureDescriptor::new(
                            TextureType::Type2D,
                            pixel_format,
                            width,
                            height,
                        );
                        d.usage = TextureUsage::RENDER_TARGET;
                        d.storage_mode = storage_mode;
                        d
                    };
                    let shape = format!("{pixel_format:?} {width} x {height}");
                    let [memoryless, private] = [StorageMode::Memoryless, StorageMode::Private]
                        .map(|mode| {
                            (device.image_bytes(&shaped(mode)))
                                .unwrap_or_else(|error| panic!("{name}: {shape}: {error}"))
                        });
                    assert_eq!(
                        memoryless, private,
                        "{name}: {shape}: a Private one's bytes"
                    );
                    let texture = (device.new_texture_for_views(&shaped(StorageMode::Memoryless)))
                        .unwrap_or_else(|error| panic!("{name}: {shape}: {error}"));
                    let (bytes, dedicated) = memoryless;
                    println!(
                        "memoryless bytes: {name}: {shape}: {bytes} bytes ({:.2} MiB){}",
                        bytes as f64 / f64::from(1 << 20),
                        match dedicated {
                            true => ", an allocation of its own",
                            false => "",
                        }
                    );
                    drop(texture);
                }
            }
        });
    }
}
