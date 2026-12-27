//! The instructions a draw retires in the runtime a program links: this program holds the library
//! as it is built without its tests, through its public API alone. The library's own test program
//! counts another draw: there each asks what the tests put in place and notes what they read back,
//! some 350 instructions of a stream-shaped encoder's 8,660, and the compiler inlines by what that
//! program holds, so a bar there moved with the tests.
//!
//! The measures are an optimised build's, where the kernel offers the counter (Linux), as every
//! instruction budget's (`src/tests/budget.rs`, docs/VALIDATION.md, "The instruction budgets").
#![cfg(any(m2v_gpu, m2v_cpu_icd))]

mod on_device {
    use ash::vk;
    use metal2vulkan_devtools::instructions::{InstructionCounter, NOT_MEASURED};
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};
    use metal2vulkan_runtime::*;

    /// The render target's side, in pixels.
    const SIDE: u32 = 8;

    /// The work's shape, chosen as the middle of the recorded streams: 3 render encoders a command
    /// buffer and 1 draw an encoder, each encoder setting before its draw the render pipeline
    /// state, the scissor rectangle, the viewport, two vertex buffers, a fragment buffer, a
    /// fragment texture and a fragment sampler state.
    const HELD_ENCODERS: u32 = 3;
    const HELD_DRAWS: u32 = 1;

    /// The most user-space instructions a draw of [`HELD_ENCODERS`] encoders of [`HELD_DRAWS`]
    /// draws may retire on the encoding thread, each encoder's open, setters and end included, on
    /// a device opened without the validation layer, in an optimised build, every encoder setting
    /// the same values: lavapipe's 7,668 in the lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits,
    /// on an AMD Zen 4), plus 50. A change that adds more to a draw goes over it: a commit that
    /// means to add more, or that takes some away, sets the bar anew. No card measured it: an RTX
    /// 5080 Laptop GPU, an RTX 3090, an RTX 2080, an Iris Xe, a Radeon 780M, an RX 7900 XTX and an
    /// RX 550 have no count of it, so it holds where the device's type is a CPU's (lavapipe's)
    /// alone.
    const HELD_STATE_INSTRUCTIONS: u64 = 7_718;

    /// The same, the encoders setting cull `Back` and `None` in turn: lavapipe's 7,691 in the
    /// lavapipe image, plus 50, measured on no card.
    const HELD_STATE_ALTERNATING_INSTRUCTIONS: u64 = 7_741;

    /// The calling thread's instruction counter, in an optimised build whose kernel offers it;
    /// else `None`, after the line saying device `name`'s count was not measured.
    fn counter(name: &str) -> Option<InstructionCounter> {
        if cfg!(debug_assertions) {
            println!("{NOT_MEASURED} {name}: unoptimised build");
            return None;
        }
        (InstructionCounter::new())
            .map_err(|error| println!("{NOT_MEASURED} {name}: {error}"))
            .ok()
    }

    /// Runs `body` with each device of the cfg's kind, its name, and whether its type is a CPU's;
    /// one that lists a validation tool is refused, as its instructions would be counted.
    fn each_device(mut body: impl FnMut(&str, bool, Device)) {
        let instance = Instance::new(&[]).expect("an instance");
        let (_, raw) = instance.raw();
        let mut any = false;
        for physical in instance.physical_devices().expect("the devices") {
            // SAFETY: the physical device is one of the instance's.
            let properties = unsafe { raw.get_physical_device_properties(physical.raw()) };
            let cpu = properties.device_type == vk::PhysicalDeviceType::CPU;
            if cpu != cfg!(m2v_cpu_icd) {
                continue;
            }
            any = true;
            let name = properties.device_name_as_c_str().expect("a device's name");
            let name = name.to_string_lossy();
            // The count starts at 0, through the entry point itself: the Windows Intel driver
            // (Vulkan 1.3.215) answers success to a query of the count alone and writes none.
            let tools_of = raw.fp_v1_3().get_physical_device_tool_properties;
            let mut count = 0;
            // SAFETY: as above; the runtime's instance is of Vulkan 1.3 or later; a count query.
            unsafe { tools_of(physical.raw(), &mut count, std::ptr::null_mut()) }
                .result()
                .unwrap_or_else(|error| panic!("{name}: the tool count: {error}"));
            let mut tools = vec![vk::PhysicalDeviceToolProperties::default(); count as usize];
            // SAFETY: as above; `tools` holds `count` entries.
            unsafe { tools_of(physical.raw(), &mut count, tools.as_mut_ptr()) }
                .result()
                .unwrap_or_else(|error| panic!("{name}: the tools: {error}"));
            tools.truncate(count as usize);
            assert!(
                (tools.iter()).all(|t| !t.purposes.contains(vk::ToolPurposeFlags::VALIDATION)),
                "{name} lists a validation tool active: the count is the runtime's and the \
                 driver's, without the layer"
            );
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            body(&name, cpu, device);
        }
        assert!(any, "no device of this cfg's kind");
    }

    /// Commits `command_buffer` and waits for its end, with no error.
    fn ran(name: &str, command_buffer: &CommandBuffer) {
        command_buffer.commit().expect("a commit");
        command_buffer.wait_until_completed().expect("its end");
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// `len` zeroed bytes of `block` at `at`.
    fn buffer(device: &Device, block: &Block, at: u64, len: u64) -> Buffer {
        let buffer = (device.new_buffer(block.id, at, len, Some(0))).expect("a buffer");
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the range is the buffer's, which is alive, and no GPU work uses it yet.
        unsafe { std::ptr::write_bytes(contents.as_ptr(), 0, len as usize) };
        buffer
    }

    /// The user-space instructions a draw retires on the encoding thread in work shaped as the
    /// middle of the recorded streams ([`HELD_ENCODERS`]): 32 command buffers of 3 render encoders
    /// of 1 draw, each encoder opened on the same `Load` and `Store` target, then setting the
    /// render pipeline state, the viewport and scissor rectangle over the target, two vertex
    /// buffers, a fragment buffer, a fragment texture and a fragment sampler state, drawing, and
    /// ending; counted from the first encoder's open to the last's end, per draw. Measured twice:
    /// every encoder setting the same values, at most [`HELD_STATE_INSTRUCTIONS`], and the encoders
    /// setting cull `Back` and `None` in turn, at most [`HELD_STATE_ALTERNATING_INSTRUCTIONS`], so
    /// a change that spares only the encoders of equal state shows its share in the first alone. As
    /// many command buffers of each shape are recorded and run first, so the counted ones find
    /// their facts made and their command buffers' pools grown. The bars are lavapipe's and hold
    /// where the device's type is a CPU's; on a GPU, where none was measured, the test prints its
    /// counts and holds none. The fixture's fragment function reads none of the three fragment
    /// slots bound.
    #[test]
    fn every_device_draws_stream_shaped_encoders_within_the_instruction_budget() {
        const COMMAND_BUFFERS: u32 = 32;
        const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
        let air = llvm_assemble(&fixtures_dir().join("examples/runtime_examples.ll"));
        let library = Library::from_air(&air).expect("the fixture's library");
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("colored_vertex"));
        d.fragment = Some(function("colored_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
        each_device(|name, held, device| {
            let Some(mut counter) = counter(name) else {
                return;
            };
            let state = (device.new_render_pipeline_state(&d, |_| Ok(Vec::new())))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, 65536)).expect("a block");
            let [positions, colors, uniforms] =
                [(0, 72), (256, 144), (512, 16)].map(|(at, len)| buffer(&device, &block, at, len));
            for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
                (device.grant_indices(class, first, 1))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            let mut t = TextureDescriptor::new(TextureType::Type2D, FORMAT, 4, 4);
            t.usage = TextureUsage::SHADER_READ;
            let texture = (device.new_texture(&t, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let sampler = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut t = TextureDescriptor::new(TextureType::Type2D, FORMAT, SIDE, SIDE);
            t.usage = TextureUsage::RENDER_TARGET;
            t.storage_mode = StorageMode::Private;
            let color = (device.new_texture_for_views(&t))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut pass = RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(color);
            pass.color_attachments[0].load_action = LoadAction::Load;
            let viewport = Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(SIDE),
                height: f64::from(SIDE),
                znear: 0.0,
                zfar: 1.0,
            };
            let scissor = ScissorRect {
                x: 0,
                y: 0,
                width: u64::from(SIDE),
                height: u64::from(SIDE),
            };
            let queue = (device.new_command_queue(COMMAND_BUFFERS + 1)).expect("a queue");
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let record = |command_buffer: &CommandBuffer, alternating: bool| {
                for k in 0..HELD_ENCODERS {
                    let mut encoder = (command_buffer.render_command_encoder(&pass))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    draw(encoder.set_render_pipeline_state(&state));
                    draw(encoder.set_viewport(viewport));
                    encoder.set_scissor_rect(scissor);
                    if alternating {
                        let cull = [CullMode::Back, CullMode::None][(k % 2) as usize];
                        encoder.set_cull_mode(cull);
                    }
                    draw(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                    draw(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                    draw(encoder.set_fragment_buffer(Some(&uniforms), 0, 0));
                    draw(encoder.set_fragment_texture(Some(&texture), 0));
                    draw(encoder.set_fragment_sampler_state(Some(&sampler), 0));
                    for _ in 0..HELD_DRAWS {
                        draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    }
                    encoder.end_encoding();
                }
            };
            let made = || -> Vec<CommandBuffer> {
                (0..COMMAND_BUFFERS)
                    .map(|_| queue.command_buffer().expect("a command buffer"))
                    .collect()
            };
            let [same, alternating] = [false, true].map(|alternating| {
                let warm = made();
                for command_buffer in &warm {
                    record(command_buffer, alternating);
                }
                for command_buffer in &warm {
                    ran(name, command_buffer);
                }
                // The counted set takes what the warm one gave back, so both measures find the
                // same pools.
                drop(warm);
                let command_buffers = made();
                let ((), counted) = (counter.measure(|| {
                    for command_buffer in &command_buffers {
                        record(command_buffer, alternating);
                    }
                }))
                .expect("a count");
                for command_buffer in &command_buffers {
                    ran(name, command_buffer);
                }
                counted / u64::from(COMMAND_BUFFERS * HELD_ENCODERS * HELD_DRAWS)
            });
            println!(
                "{name}: user-space instructions a draw of stream-shaped encoders: {same} with \
                 every encoder's state the same (the bar {HELD_STATE_INSTRUCTIONS}), {alternating} \
                 with cull alternating (the bar {HELD_STATE_ALTERNATING_INSTRUCTIONS}){}",
                if held { "" } else { "; no bar on this device" }
            );
            let test = std::thread::current().name().map(str::to_owned);
            println!(
                "INSTRUCTIONS-MEASURED {} {name}: optimised build",
                test.expect("a test's thread has its name")
            );
            assert!(
                !held || same <= HELD_STATE_INSTRUCTIONS,
                "{name}: a draw {same} instructions, over {HELD_STATE_INSTRUCTIONS}"
            );
            assert!(
                !held || alternating <= HELD_STATE_ALTERNATING_INSTRUCTIONS,
                "{name}: a draw with cull alternating {alternating} instructions, over \
                 {HELD_STATE_ALTERNATING_INSTRUCTIONS}"
            );
        });
    }
}
