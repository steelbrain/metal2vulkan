//! A mesh render pipeline state (`Device::new_mesh_render_pipeline_state`), under a device cfg on
//! every device of the cfg's kind. Where device creation enabled the mesh set
//! (`VK_EXT_mesh_shader` with `taskShader`, `meshShader` and `multiDrawIndirect`), each state is
//! made and its one `VkPipeline` with it
//! (`finish_pipeline`), it answers Metal's thread maxima capped by its stage's device limits,
//! Metal's widths and mesh-grid maximum, and a draw of primitives with it is
//! `Refusal::MeshDraw`. Elsewhere each state is refused, naming `MeshShading`.
//!
//! `engine/mesh_pipeline_limits` gives the states of the conformance suite's `mesh-limits` cases,
//! rasterization disabled; `engine/mesh_draws` a rasterizing one into two `RGBA32Uint` colours,
//! with and without its object function.
//!
//! A mesh draw (`draw_mesh_threadgroups`, `draw_mesh_threads`, `draw_mesh_threadgroups_indirect`)
//! of `mesh_draws`' states draws the pixels each mesh threadgroup's builtins name, with the words
//! the fixture's comments state: the grid and its threadgroups without an object function, through
//! the launcher, a draw of threads rounding the mesh grid down, an indirect draw's grid read on the
//! GPU and drawing nothing past Metal's limits; under the object function, each object
//! threadgroup's mesh grid, a draw of threads running its last object threadgroup with the threads
//! left, and an object grid past the device's task limits drawn in pieces. A grid with an empty
//! axis draws nothing; a threadgroup of no threads or past Metal's maximum, and a mesh draw of a
//! vertex function's state, are refused. So is a mesh function that writes
//! `[[render_target_array_index]]`, in a pass of more layers than the device's
//! `maxMeshOutputLayers`.
//!
//! A mesh function whose outputs fill the device's output memory (`mesh_memory/mesh_memory`) draws
//! what it writes, its small outputs in locations they share.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, library, pass, read, readable, stage, state, target,
        texels_of, Buffers, SIDE,
    };
    use crate::tests::layouts::{global_barriers, Recording};
    use crate::tests::skips::skipped;
    use crate::{
        ClearColor, ColorAttachmentDescriptor, CompareFunction, DepthStencilDescriptor, Device,
        DrawKind, Error, Gap, IndexClass, Limit, LoadAction, MemoryClass, MeshPipelineDescriptor,
        PixelFormat, PrimitiveType, Refusal, RenderCommandEncoder, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, StorageMode, StoreAction, Texture,
        TextureDescriptor, TextureType, TextureUsage, Viewport, VisibilityResultMode,
    };
    use metal2vulkan::error::Feature;
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir};

    /// Metal's `maxTotalThreadgroupsPerMeshGrid` where the descriptor states 0.
    const METAL_GRID: u32 = 1 << 20;

    /// The state of `d` on `device`, its `VkPipeline` made; None where the device has no mesh set
    /// (`listed` false) and the translator refuses it naming `MeshShading`.
    fn made(
        name: &str,
        device: &Device,
        d: &MeshPipelineDescriptor,
        listed: bool,
    ) -> Option<RenderPipelineState> {
        let state =
            match device.new_mesh_render_pipeline_state(d, crate::tests::no_constexpr_samplers) {
                Ok(state) => state,
                Err(Error::Translation {
                    error: metal2vulkan::error::Error::Unsupported(u),
                    ..
                }) if !listed => {
                    assert_eq!(u.feature, Feature::MeshShading, "{name}: {u:?}");
                    return None;
                }
                Err(error) => panic!("{name}: {error}"),
            };
        assert!(listed, "{name}: a mesh state made without the mesh set");
        // Its draws take no content of their own, so its own maps an extended-range texture's
        // codes.
        assert!(state.extended(), "{name}: a mesh state without the map");
        (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: finished: {error}"));
        Some(state)
    }

    /// Each state of `mesh_pipeline_limits` answers Metal's maxima, each thread maximum the least
    /// of Metal's rule (the descriptor's, else 1024) and its stage's device limits, its widths 32
    /// where it has the stage, and the descriptor's mesh-grid maximum, else Metal's 1,048,576; a
    /// state without an object function answers 0 for its object stage. A draw of primitives with
    /// one is refused.
    #[test]
    fn a_mesh_state_answers_metal_s_maxima_within_the_device_s() {
        let limits = library(&engine_dir().join("mesh_pipeline_limits.ll"));
        let object = Some("mesh_pipeline_limits_object");
        let (mesh, alone) = (
            "mesh_pipeline_limits_mesh",
            "mesh_pipeline_limits_mesh_alone",
        );
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let held = device.core().translator.profile().limits().mesh;
            let task = (held.max_task_work_group_invocations).min(held.max_task_work_group_size[0]);
            let most = (held.max_mesh_work_group_invocations).min(held.max_mesh_work_group_size[0]);
            // The device's limits, the known gaps' per-card table.
            println!(
                "mesh_state: {name}: task invocations {} width {} grid {:?} total {}; mesh \
                 invocations {} width {}",
                held.max_task_work_group_invocations,
                held.max_task_work_group_size[0],
                held.max_task_work_group_count,
                held.max_task_work_group_total_count,
                held.max_mesh_work_group_invocations,
                held.max_mesh_work_group_size[0],
            );
            // The object and mesh functions, the descriptor's object, mesh and grid maxima (0 for
            // none), and the answers: the object and mesh thread maxima, the object width and the
            // grid maximum.
            let rows = [
                (
                    object,
                    mesh,
                    [0, 0, 0],
                    [task.min(1024), most.min(1024), 32, METAL_GRID],
                ),
                (object, mesh, [64, 32, 8], [64, 32, 32, 8]),
                (None, alone, [0, 0, 0], [0, most.min(1024), 0, METAL_GRID]),
                (None, alone, [0, 0, 8], [0, most.min(1024), 0, 8]),
            ];
            let mut drawn = None;
            for (object, mesh, [max_object, max_mesh, grid], want) in rows {
                let mut d = MeshPipelineDescriptor::new(stage(&limits, mesh));
                d.object = object.map(|o| stage(&limits, o));
                d.rasterization_enabled = false;
                d.max_total_threads_per_object_threadgroup = (max_object > 0).then_some(max_object);
                d.max_total_threads_per_mesh_threadgroup = (max_mesh > 0).then_some(max_mesh);
                d.max_total_threadgroups_per_mesh_grid = (grid > 0).then_some(grid);
                let case = format!("{name}: {object:?} {mesh} {max_object} {max_mesh} {grid}");
                let Some(state) = made(&case, &device, &d, listed) else {
                    continue;
                };
                let answers = [
                    state.max_total_threads_per_object_threadgroup(),
                    state.max_total_threads_per_mesh_threadgroup(),
                    state.object_thread_execution_width(),
                    state.max_total_threadgroups_per_mesh_grid(),
                ];
                assert_eq!(answers, want, "{case}");
                assert_eq!(state.mesh_thread_execution_width(), 32, "{case}");
                assert_eq!(state.required_threads_per_object_threadgroup(), [0; 3]);
                assert_eq!(state.required_threads_per_mesh_threadgroup(), [0; 3]);
                drawn = Some(state);
            }
            let Some(state) = drawn else {
                skipped(name, "no mesh set");
                return;
            };
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_render_pipeline_state(&state))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let drawn = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
            assert!(
                matches!(drawn, Err(Error::Refused(Refusal::MeshDraw))),
                "{name}: a draw of primitives with a mesh state: {drawn:?}"
            );
            encoder.end_encoding();
        });
    }

    /// `mesh_draws`' rasterizing state into two `RGBA32Uint` colours, with and without its object
    /// function, is made with its `VkPipeline` wherever the device has the mesh set: its fragment
    /// function reads the mesh function's per-primitive outputs.
    #[test]
    fn a_rasterizing_mesh_state_makes_its_pipeline() {
        let draws = library(&engine_dir().join("mesh_draws.ll"));
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            for (object, mesh) in [
                (None, "mesh_draws_grid"),
                (Some("mesh_draws_object"), "mesh_draws_mesh"),
            ] {
                let mut d = MeshPipelineDescriptor::new(stage(&draws, mesh));
                d.object = object.map(|o| stage(&draws, o));
                d.fragment = Some(stage(&draws, "mesh_draws_fragment"));
                for color in d.color_attachments.iter_mut().take(2) {
                    *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
                }
                let case = format!("{name}: {object:?} {mesh}");
                if made(&case, &device, &d, listed).is_none() {
                    println!("mesh_state_drawn: {case}: no mesh set; the state is refused");
                }
            }
        });
    }

    /// A draw of `mesh_draws`' states, its words in the fixture's packing: `p` packs two axes as
    /// `x | y << 16`, `t` a threadgroup's size 10 bits an axis.
    fn p(x: u32, y: u32) -> u32 {
        x | y << 16
    }

    fn t([x, y, z]: [u32; 3]) -> u32 {
        x | y << 10 | z << 20
    }

    /// One mesh draw of `mesh_draws`: the draw, and each pixel's two words where it draws.
    type Drawn = (Draw, Vec<([u32; 2], [[u32; 4]; 2])>);

    /// A mesh draw's call: its grid as group counts or threads, and its object and mesh sizes.
    #[derive(Clone, Copy, Debug)]
    enum Draw {
        Groups([u32; 3], [u32; 3], [u32; 3]),
        Threads([u32; 3], [u32; 3], [u32; 3]),
        /// These counts at this offset of a zeroed 64-byte Shared buffer.
        Indirect([u32; 3], u64, [u32; 3], [u32; 3]),
    }

    /// The pixels of a state without an object function: mesh threadgroup `(x, y)` of a grid of
    /// `groups` at size `l` draws pixel `(x, y)` with its position, the grid, the threads per grid,
    /// its size and its first thread's position.
    fn alone(groups: [u32; 3], l: [u32; 3]) -> Vec<([u32; 2], [[u32; 4]; 2])> {
        let mut out = Vec::new();
        for y in 0..groups[1] {
            for x in 0..groups[0] {
                let a = [x, y, groups[0], groups[1]];
                let b = [
                    groups[0] * l[0],
                    groups[1] * l[1],
                    t(l),
                    p(x * l[0], y * l[1]),
                ];
                out.push(([x, y], [a, b]));
            }
        }
        out
    }

    /// The pixels of a state with the object function, `ctl` its buffer's `(x, y)`: object
    /// threadgroup `g` of `groups` (one row), of `threads` threads per grid at size `lo`, launches
    /// `ctl.x + g` by `ctl.y` mesh threadgroups at size `lm`, each drawing pixel
    /// `(x, 2g + y)` with the object's words and its own.
    fn under(
        groups: u32,
        (threads, lo): (u32, u32),
        lm: [u32; 3],
        ctl: [u32; 2],
    ) -> Vec<([u32; 2], [[u32; 4]; 2])> {
        let mut out = Vec::new();
        for g in 0..groups {
            let ran = lo.min(threads - g * lo);
            let a = [p(g, 0), p(groups, 1), t([ran, 1, 1]), p(threads, 1)];
            let grid = [ctl[0] + g, ctl[1]];
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    out.push(([x, 2 * g + y], [a, [x, y, p(grid[0], grid[1]), t(lm)]]));
                }
            }
        }
        out
    }

    /// The first mesh draw of each `VkCommandBuffer` has one global barrier before it there: Mesa's
    /// RADV runs its task stage, here the runtime's launcher, on an engine that waits for earlier
    /// work at a barrier of the draw's own command buffer alone (`crate::unordered`). A later mesh
    /// draw has none of its own, nor one behind a copy, whose last barrier is such a one; a draw
    /// before it in its pass costs the rendering's end; and draws without a mesh function record
    /// none.
    #[test]
    fn the_first_mesh_draw_of_a_command_buffer_has_a_barrier_there() {
        let lines = library(&engine_dir().join("mesh_lines.ll"));
        let depths = library(&engine_dir().join("attached_depth_reads.ll"));
        let color = ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint);
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let mut d = MeshPipelineDescriptor::new(stage(&lines, "mesh_lines_mesh"));
            d.fragment = Some(stage(&lines, "mesh_lines_fragment"));
            d.color_attachments[0] = Some(color);
            let Some(mesh_state) = made(name, &device, &d, listed) else {
                skipped(name, "no mesh set");
                return;
            };
            let mut d = MeshPipelineDescriptor::new(stage(&lines, "mesh_lines_mesh"));
            d.fragment = Some(stage(&depths, "adr_depth"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
            d.depth_format = Some(PixelFormat::Depth32Float);
            let depth_state = made(name, &device, &d, listed).expect("a mesh state");
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let depth = readable(&device, PixelFormat::Depth32Float, 1, 4096);
            let mut d = RenderPipelineDescriptor::new(stage(&lines, "mesh_lines_vertex"));
            d.fragment = Some(stage(&lines, "mesh_lines_fragment"));
            d.color_attachments[0] = Some(color);
            let vertex_state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let ends = floats(&[-0.5, 0.0, 0.5, 0.0].repeat(4));
            let ends = buffers.of(&device, &ends);
            let grid = buffers.of(&device, &[1u32; 4].map(u32::to_le_bytes).concat());
            let queue = device.new_command_queue(4).expect("a queue");
            let event = device.new_event().expect("an event");
            let block = (device.take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let filled = (device.new_buffer(block.id, 0, 256, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // Each step: `v` a draw of the vertex function, `m` a mesh draw, `i` an indirect one,
            // `f` a fill ahead of the pass, `/` the next pass, `|` a signal, behind which the next
            // pass opens a `VkCommandBuffer`. `d` is a mesh draw whose fragment function reads the
            // depth the pass's load clears, for which the rendering begins and ends ahead of it; that
            // depth is new and the clear to 1, in a rendering of its own on a device with the
            // feedback loop, with a barrier after it (`crate::pass::Pass::clears_apart`).
            // Each row's global barriers and the renderings it ended early.
            let apart = u64::from(device.core().capabilities.feedback_loop);
            for (steps, globals, interrupts) in [
                ("v/v", 0, 0),
                ("m", 1, 0),
                ("i", 1, 0),
                ("mm/m/v", 1, 0),
                ("vm", 1, 1),
                ("v/m", 1, 0),
                ("fm", 1, 0),
                ("m|m", 3, 0),
                ("d", 1 + apart, 2),
            ] {
                let usage = TextureUsage::RENDER_TARGET;
                let color = target(&device, PixelFormat::RGBA32Uint, usage);
                let float = target(&device, PixelFormat::RGBA32Float, usage);
                let early = device.counters().metrics().rendering_interrupts;
                let before = global_barriers(handle);
                let cb = queue.command_buffer().expect("a command buffer");
                for part in steps.split_inclusive(['/', '|']) {
                    if part.starts_with('f') {
                        let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                        ok(blit.fill_buffer(&filled, 0..256, 0x5a));
                        blit.end_encoding();
                    }
                    let mut into = pass(&color, None);
                    if part.starts_with('d') {
                        into = pass(&float, None);
                        into.depth_attachment.texture = Some(depth.clone());
                        into.depth_attachment.load_action = LoadAction::Clear;
                    }
                    let mut encoder = (cb.render_command_encoder(&into))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    for step in part.chars() {
                        match step {
                            'v' => {
                                ok(encoder.set_render_pipeline_state(&vertex_state));
                                ok(encoder.set_vertex_buffer(Some(&ends), 0, 0));
                                ok(encoder.draw_primitives(PrimitiveType::Line, 0, 8, 1, 0));
                            }
                            'm' | 'i' | 'd' => {
                                let state = match step {
                                    'd' => &depth_state,
                                    _ => &mesh_state,
                                };
                                ok(encoder.set_render_pipeline_state(state));
                                if step == 'd' {
                                    ok(encoder.set_fragment_texture(Some(&depth), 0));
                                }
                                ok(encoder.set_mesh_buffer(Some(&ends), 0, 0));
                                let threads = [8, 1, 1];
                                ok(match step {
                                    'i' => encoder
                                        .draw_mesh_threadgroups_indirect(&grid, 0, [1; 3], threads),
                                    _ => encoder.draw_mesh_threadgroups([1; 3], [1; 3], threads),
                                });
                            }
                            _ => {}
                        }
                    }
                    encoder.end_encoding();
                    if part.ends_with('|') {
                        ok(cb.encode_signal_event(&event, 1));
                    }
                }
                ran(name, &cb);
                let seen = (
                    global_barriers(handle) - before,
                    device.counters().metrics().rendering_interrupts - early,
                );
                println!("mesh task barriers: {name}: {steps}: {seen:?}");
                assert_eq!(seen, (globals, interrupts), "{name}: {steps}");
            }
        });
    }

    /// A mesh draw reads what the command buffer committed before its own copied, behind fills
    /// large enough that the copy is still to come as the draw's command buffer starts: its object
    /// function's grid out of a buffer (`mesh_draws_object`), and an indirect draw's counts, which
    /// the launcher reads. Both command buffers wait for a shared event's value, which the host
    /// signals once both are committed, so the queue has the draw while the fills run. A read ahead
    /// of the copy finds zeros and draws nothing. Red on Mesa's RADV without the barrier the test
    /// above counts.
    #[test]
    fn a_mesh_draw_reads_what_the_command_buffer_before_it_wrote() {
        let draws = library(&engine_dir().join("mesh_draws.ll"));
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let state = |object: Option<&str>, mesh: &str| {
                let mut d = MeshPipelineDescriptor::new(stage(&draws, mesh));
                d.object = object.map(|o| stage(&draws, o));
                d.fragment = Some(stage(&draws, "mesh_draws_fragment"));
                for color in d.color_attachments.iter_mut().take(2) {
                    *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
                }
                made(name, &device, &d, listed)
            };
            let object = state(Some("mesh_draws_object"), "mesh_draws_mesh");
            let (Some(object), Some(launched)) = (object, state(None, "mesh_draws_grid")) else {
                skipped(name, "no mesh set");
                return;
            };
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let len = MemoryClass::Private.block_len();
            let block = (device.take_block(MemoryClass::Private, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let private = |at: u64, bytes: u64| {
                (device.new_buffer(block.id, at, bytes, None))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let large = (len - (1 << 16)).min(1 << 24);
            let (words, filled) = (private(0, 256), private(1 << 16, large));
            let mut buffers = Buffers::new(&device);
            // The object function's grid of 1 by 2 and 2 by 2 mesh threadgroups, and an indirect
            // draw's counts of 3.
            let source = buffers.of(
                &device,
                &[1u32, 2, 0, 0, 3, 1, 1, 0].map(u32::to_le_bytes).concat(),
            );
            let queue = device.new_command_queue(8).expect("a queue");
            let pixels = |colors: &[Texture; 2]| {
                (read(&colors[1], 16).chunks(16))
                    .filter(|texel| texel.iter().any(|&byte| byte != 0))
                    .count()
            };
            let event = device.new_shared_event().expect("a shared event");
            let mut seen = Vec::new();
            for turn in 1..=8 {
                let clear = queue.command_buffer().expect("a command buffer");
                let mut blit = clear.blit_command_encoder().expect("a blit encoder");
                ok(blit.fill_buffer(&words, 0..256, 0));
                blit.end_encoding();
                ran(name, &clear);
                let write = queue.command_buffer().expect("a command buffer");
                ok(write.encode_wait_for_event(event.as_event(), turn));
                let mut blit = write.blit_command_encoder().expect("a blit encoder");
                // The words go through the filled bytes, so each copy waits for the fills.
                for byte in 0..8 {
                    ok(blit.fill_buffer(&filled, 0..large, byte));
                }
                ok(blit.copy_from_buffer_to_buffer(&source, 0, &filled, 0, 32));
                ok(blit.copy_from_buffer_to_buffer(&filled, 0, &words, 0, 32));
                blit.end_encoding();
                ok(write.commit());
                let draw = queue.command_buffer().expect("a command buffer");
                let usage = TextureUsage::RENDER_TARGET;
                let targets =
                    [0; 2].map(|_| [0; 2].map(|_| target(&device, PixelFormat::RGBA32Uint, usage)));
                for (at, colors) in targets.iter().enumerate() {
                    let mut encoder = (draw.render_command_encoder(&two_colors(colors)))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    if at == 0 {
                        ok(encoder.set_render_pipeline_state(&object));
                        ok(encoder.set_object_buffer(Some(&words), 0, 0));
                        ok(encoder.draw_mesh_threadgroups([2, 1, 1], [2, 1, 1], [1; 3]));
                    } else {
                        ok(encoder.set_render_pipeline_state(&launched));
                        let size = [4, 1, 1];
                        ok(encoder.draw_mesh_threadgroups_indirect(&words, 16, [1; 3], size));
                    }
                    encoder.end_encoding();
                }
                ok(draw.commit());
                event.set_signaled_value(turn);
                ok(draw.wait_until_completed());
                assert_eq!(draw.error(), None, "{name}");
                seen.push(targets.each_ref().map(pixels));
            }
            println!("mesh task reads: {name}: pixels a turn {seen:?}");
            let want = under(2, (4, 2), [1; 3], [1, 2]).len();
            assert_eq!(seen, [[want, 3]; 8], "{name}: pixels drawn");
        });
    }

    /// A pass of two `RGBA32Uint` colours, cleared to zeros.
    fn two_colors(colors: &[Texture; 2]) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        for (at, color) in d.color_attachments.iter_mut().zip(colors) {
            at.texture = Some(color.clone());
            at.load_action = LoadAction::Clear;
            at.clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
        }
        d
    }

    /// Two mesh draws in a `Counting` mode, on either side of a memory barrier that ends the
    /// rendering, as a draw before them wrote memory. The second sets nothing and draws a grid of
    /// its own over the first one's pixels. Then a plain draw with only its pipeline state and
    /// buffers set draws triangles, where the draw before the mesh draws drew points. The mode's
    /// word counts the samples of all three.
    #[test]
    fn a_mesh_draw_keeps_its_grid_and_its_count_across_an_interruption() {
        let engine = engine_dir();
        let draws = library(&engine.join("mesh_draws.ll"));
        let merged = library(&engine.join("icb_merged_draws.ll"));
        let format = PixelFormat::RGBA32Uint;
        let mut storing = crate::tests::transient_resolve::storing(format);
        storing.raster_sample_count = 1;
        storing.color_attachments[1] = Some(ColorAttachmentDescriptor::new(format));
        let mut plain = RenderPipelineDescriptor::new(stage(&merged, "icb_merged_vertex"));
        plain.fragment = Some(stage(&merged, "icb_merged_fragment"));
        plain.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
        let mut masked = ColorAttachmentDescriptor::new(format);
        masked.write_mask = ColorWriteMask::empty();
        plain.color_attachments[1] = Some(masked);
        let mut meshed = MeshPipelineDescriptor::new(stage(&draws, "mesh_draws_grid"));
        meshed.fragment = Some(stage(&draws, "mesh_draws_fragment"));
        for color in meshed.color_attachments.iter_mut().take(2) {
            *color = Some(ColorAttachmentDescriptor::new(format));
        }
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let Some(meshed) = made(name, &device, &meshed, listed) else {
                skipped(name, "no mesh set");
                return;
            };
            let [plain, storing] = [&plain, &storing].map(|d| state(name, &device, d));
            let mut buffers = Buffers::new(&device);
            let words = |words: &[u32]| -> Vec<u8> {
                words.iter().flat_map(|word| word.to_le_bytes()).collect()
            };
            // The plain draw's triangles over rows 6 and 7, in pixels, and its mark.
            let [top, bottom] = [[0.0, 6.0, 8.0, 6.0], [0.0, 8.0, 8.0, 8.0]];
            let xy = [
                &top[..],
                &bottom[..2],
                &bottom[..2],
                &top[2..],
                &bottom[2..],
            ]
            .concat();
            let (mark, xy) = (
                buffers.of(&device, &words(&[77])),
                buffers.of(&device, &floats(&xy)),
            );
            let frame = buffers.of(&device, &floats(&[8.0, 8.0, 0.0, 0.0]));
            let out = buffers.of(&device, &crate::tests::transient_resolve::STORED);
            let visibility = buffers.of(&device, &[0xaa; 8]);
            let colors = [0, 1].map(|_| target(&device, format, TextureUsage::RENDER_TARGET));
            let mut d = two_colors(&colors);
            d.visibility_result_buffer = Some(visibility.clone());
            let queue = device.new_command_queue(4).expect("a queue");
            let before = device.counters().metrics().rendering_interrupts;
            let ok = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
            ok(e.set_render_pipeline_state(&storing));
            ok(e.set_vertex_buffer(Some(&out), 0, 0));
            ok(e.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0));
            ok(e.set_render_pipeline_state(&meshed));
            ok(e.draw_mesh_threadgroups([3, 2, 1], [1; 3], [4, 1, 1]));
            ok(e.memory_barrier());
            ok(e.draw_mesh_threadgroups([2, 1, 1], [1; 3], [4, 1, 1]));
            ok(e.set_render_pipeline_state(&plain));
            for (at, buffer) in [&mark, &frame, &xy].into_iter().enumerate() {
                ok(e.set_vertex_buffer(Some(buffer), 0, at as u32));
            }
            ok(e.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
            e.end_encoding();
            let interrupts = command_buffer.metrics_for_test().rendering_interrupts;
            assert_eq!(interrupts - before, 1, "{name}: the interruption");
            ran(name, &command_buffer);

            let mut want = [[[0u32; 4]; (SIDE * SIDE) as usize]; 2];
            let grids = [alone([3, 2, 1], [4, 1, 1]), alone([2, 1, 1], [4, 1, 1])];
            for ([x, y], words) in grids.concat() {
                for (want, word) in want.iter_mut().zip(words) {
                    want[(y * SIDE + x) as usize] = word;
                }
            }
            for (color, mut want) in colors.iter().zip(want) {
                let mut got: Vec<[u32; 4]> = (read(color, 16).as_chunks::<4>().0)
                    .chunks(4)
                    .map(|texel| std::array::from_fn(|at| u32::from_le_bytes(texel[at])))
                    .collect();
                // The plain draw's vertex, the second word, is one of its triangle's.
                if std::ptr::eq(color, &colors[0]) {
                    for at in (6 * SIDE as usize)..got.len() {
                        got[at][1] = 0;
                        want[at] = [77, 0, 0, 0];
                    }
                }
                assert_eq!(got, want, "{name}: the texels");
            }
            let contents = visibility.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds 8 bytes, which the finished command buffer wrote and whose
            // writes reach the host.
            let count = unsafe { contents.cast::<u64>().as_ptr().read() };
            assert_eq!(count, 6 + 2 + 16, "{name}: the samples of the three draws");
            println!("{name}: two mesh draws around an interruption, then a plain draw");
        });
    }

    /// Each mesh draw of `mesh_draws`' states draws the pixels and words Metal's builtins give
    /// (the fixture's comments), through the launcher without an object function and through the
    /// folded object function with one; an empty grid draws nothing; a threadgroup of no threads or
    /// past Metal's maximum, and a mesh draw of a vertex function's state, are refused before
    /// anything is recorded. Every draw runs and prints its outcome (its count of each form, then
    /// its pixels drawn, or how many are wrong and the first few) before a device's wrong draws
    /// fail the test together.
    #[test]
    fn a_mesh_draw_draws_metal_s_grids() {
        let draws = library(&engine_dir().join("mesh_draws.ll"));
        let vertex = examples();
        let ctl = [1, 2];
        let rows: [(Option<&str>, &str, Vec<Drawn>); 2] = [
            (
                None,
                "mesh_draws_grid",
                vec![
                    (
                        Draw::Groups([3, 2, 1], [1; 3], [4, 1, 1]),
                        alone([3, 2, 1], [4, 1, 1]),
                    ),
                    (
                        Draw::Threads([7, 5, 1], [1; 3], [2, 2, 1]),
                        alone([3, 2, 1], [2, 2, 1]),
                    ),
                    (Draw::Groups([0, 4, 1], [1; 3], [4, 1, 1]), Vec::new()),
                    (Draw::Threads([1, 5, 1], [1; 3], [2, 2, 1]), Vec::new()),
                    (
                        Draw::Indirect([3, 1, 1], 8, [1; 3], [8, 1, 1]),
                        alone([3, 1, 1], [8, 1, 1]),
                    ),
                    // Grids Metal draws nothing for: an axis past 65,535, and 2^20 threadgroups.
                    (
                        Draw::Indirect([65_536, 1, 1], 0, [1; 3], [1; 3]),
                        Vec::new(),
                    ),
                    (
                        Draw::Indirect([1024, 1024, 1], 4, [1; 3], [1; 3]),
                        Vec::new(),
                    ),
                ],
            ),
            (
                Some("mesh_draws_object"),
                "mesh_draws_mesh",
                vec![
                    (
                        Draw::Groups([2, 1, 1], [2, 1, 1], [1; 3]),
                        under(2, (4, 2), [1; 3], ctl),
                    ),
                    (
                        Draw::Threads([3, 1, 1], [2, 1, 1], [1; 3]),
                        under(2, (3, 2), [1; 3], ctl),
                    ),
                    (Draw::Groups([2, 0, 1], [2, 1, 1], [1; 3]), Vec::new()),
                ],
            ),
        ];
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut buffers = Buffers::new(&device);
            // Each wrong draw's line, failed together once every draw has run.
            let mut wrong = Vec::new();
            for (object, mesh, cases) in &rows {
                let mut d = MeshPipelineDescriptor::new(stage(&draws, mesh));
                d.object = object.map(|o| stage(&draws, o));
                d.fragment = Some(stage(&draws, "mesh_draws_fragment"));
                for color in d.color_attachments.iter_mut().take(2) {
                    *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
                }
                let case = format!("{name}: {object:?} {mesh}");
                let Some(mesh_state) = made(&case, &device, &d, listed) else {
                    skipped(&case, "no mesh set");
                    return;
                };
                for (draw, want) in cases {
                    let colors = [0, 1].map(|_| {
                        target(
                            &device,
                            PixelFormat::RGBA32Uint,
                            TextureUsage::RENDER_TARGET,
                        )
                    });
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&two_colors(&colors)))
                        .unwrap_or_else(|error| panic!("{case}: {error}"));
                    let ok = |result: Result<(), Error>| {
                        result.unwrap_or_else(|error| panic!("{case} {draw:?}: {error}"))
                    };
                    ok(encoder.set_render_pipeline_state(&mesh_state));
                    let bytes: Vec<u8> = [ctl[0], ctl[1], 0, 0]
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .collect();
                    ok(encoder.set_object_bytes(&bytes, 0));
                    let mut arguments = [0u8; 64];
                    if let Draw::Indirect(counts, at, ..) = *draw {
                        for (axis, count) in counts.iter().enumerate() {
                            let at = at as usize + 4 * axis;
                            arguments[at..at + 4].copy_from_slice(&count.to_le_bytes());
                        }
                    }
                    let arguments = buffers.of(&device, &arguments);
                    let forms = |metrics: crate::Metrics| {
                        [
                            metrics.mesh_draws_launched,
                            metrics.mesh_object_grids_whole,
                            metrics.mesh_object_grids_in_pieces,
                        ]
                    };
                    let before = forms(device.counters().metrics());
                    ok(match *draw {
                        Draw::Groups(grid, lo, lm) => encoder.draw_mesh_threadgroups(grid, lo, lm),
                        Draw::Threads(grid, lo, lm) => encoder.draw_mesh_threads(grid, lo, lm),
                        Draw::Indirect(_, at, lo, lm) => {
                            encoder.draw_mesh_threadgroups_indirect(&arguments, at, lo, lm)
                        }
                    });
                    encoder.end_encoding();
                    ran(&case, &command_buffer);
                    // Each recorded draw is counted by its form: the launcher's for a state
                    // without an object function (an indirect draw is recorded whatever its
                    // counts), the object grid whole for these small grids; a grid the host
                    // knows is empty records nothing.
                    let after = forms(device.counters().metrics());
                    let counted = [0, 1, 2].map(|at| after[at] - before[at]);
                    let empty = want.is_empty() && !matches!(draw, Draw::Indirect(..));
                    let expected = match (object.is_some(), empty) {
                        (_, true) => [0, 0, 0],
                        (false, false) => [1, 0, 0],
                        (true, false) => [0, 1, 0],
                    };
                    if counted != expected {
                        let line = format!(
                            "{case} {draw:?}: the mesh forms counted {counted:?}, want {expected:?}"
                        );
                        println!("mesh_draw: {line}");
                        wrong.push(line);
                    }
                    let [a, b] = colors.map(|color| {
                        let texels = read(&color, 16);
                        (texels.as_chunks::<16>().0.iter())
                            .map(|t| {
                                std::array::from_fn(|c| u32::from_le_bytes(t.as_chunks::<4>().0[c]))
                            })
                            .collect::<Vec<[u32; 4]>>()
                    });
                    let mut pixels = Vec::new();
                    for y in 0..SIDE {
                        for x in 0..SIDE {
                            let at = (y * SIDE + x) as usize;
                            let expected = (want.iter())
                                .find(|(pixel, _)| *pixel == [x, y])
                                .map_or([[0; 4]; 2], |(_, words)| *words);
                            if [a[at], b[at]] != expected {
                                pixels.push(format!(
                                    "({x}, {y}) {:?}, want {expected:?}",
                                    [a[at], b[at]]
                                ));
                            }
                        }
                    }
                    if pixels.is_empty() {
                        println!("mesh_draw: {case} {draw:?}: {} pixels drawn", want.len());
                    } else {
                        let line = format!(
                            "{case} {draw:?}: {} of {} pixels wrong ({} to draw), first {}",
                            pixels.len(),
                            SIDE * SIDE,
                            want.len(),
                            pixels
                                .iter()
                                .take(4)
                                .cloned()
                                .collect::<Vec<_>>()
                                .join("; ")
                        );
                        println!("mesh_draw: {line}");
                        wrong.push(line);
                    }
                }
                // Refused before anything is recorded: a threadgroup of no threads, one past
                // Metal's maximum (1024 for a function that states none), an indirect draw of a
                // state with an object function, and a mesh draw of a vertex function's state.
                let colors = [0, 1].map(|_| {
                    target(
                        &device,
                        PixelFormat::RGBA32Uint,
                        TextureUsage::RENDER_TARGET,
                    )
                });
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&two_colors(&colors)))
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                (encoder.set_render_pipeline_state(&mesh_state))
                    .unwrap_or_else(|error| panic!("{case}: {error}"));
                if object.is_some() {
                    let arguments = buffers.of(&device, &[1; 64]);
                    let drawn =
                        encoder.draw_mesh_threadgroups_indirect(&arguments, 0, [1; 3], [1; 3]);
                    assert!(
                        matches!(
                            drawn,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::IndirectObjectGrid
                            }))
                        ),
                        "{case}: an indirect draw with an object function: {drawn:?}"
                    );
                }
                for mesh_size in [[0, 1, 1], [1025, 1, 1], [32, 32, 2]] {
                    let drawn = encoder.draw_mesh_threadgroups([1; 3], [1; 3], mesh_size);
                    assert!(
                        matches!(
                            drawn,
                            Err(Error::Refused(Refusal::ThreadgroupSize { size, .. })) if size == mesh_size
                        ),
                        "{case}: a mesh threadgroup of {mesh_size:?}: {drawn:?}"
                    );
                }
                encoder.end_encoding();
                ran(&case, &command_buffer);
            }
            // A vertex function's state takes no mesh draw.
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let vertex_state = state(
                name,
                &device,
                &descriptor(&vertex, "colored_fragment", PixelFormat::RGBA8Unorm),
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_render_pipeline_state(&vertex_state))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let drawn = encoder.draw_mesh_threadgroups([1; 3], [1; 3], [1; 3]);
            assert!(
                matches!(drawn, Err(Error::Refused(Refusal::MeshDraw))),
                "{name}: a mesh draw with a vertex function's state: {drawn:?}"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            assert!(
                wrong.is_empty(),
                "{name}: {} mesh draws wrong: {}",
                wrong.len(),
                wrong.join("; ")
            );
        });
    }

    /// An object function's buffer bound off its argument's alignment is the draw's refusal, as a
    /// vertex function's is (`Refusal::BufferOffsetAlignment`), and the same buffer bound on it
    /// draws after it.
    #[test]
    fn a_mesh_draw_of_a_buffer_off_its_argument_s_alignment_is_refused() {
        let draws = library(&engine_dir().join("mesh_draws.ll"));
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let mut d = MeshPipelineDescriptor::new(stage(&draws, "mesh_draws_mesh"));
            d.object = Some(stage(&draws, "mesh_draws_object"));
            d.fragment = Some(stage(&draws, "mesh_draws_fragment"));
            for color in d.color_attachments.iter_mut().take(2) {
                *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            }
            let Some(mesh_state) = made(name, &device, &d, listed) else {
                skipped(name, "no mesh set");
                return;
            };
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut buffers = Buffers::new(&device);
            // `ctl`, a `constant uint4&`: one mesh threadgroup an object threadgroup.
            let words: Vec<u8> = [1u32, 1, 0, 0, 0, 0, 0, 0]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            let ctl = buffers.of(&device, &words);
            let queue = device.new_command_queue(4).expect("a queue");
            let colors = [0, 1].map(|_| {
                target(
                    &device,
                    PixelFormat::RGBA32Uint,
                    TextureUsage::RENDER_TARGET,
                )
            });
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&two_colors(&colors)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_render_pipeline_state(&mesh_state));
            ok(encoder.set_object_buffer(Some(&ctl), 4, 0));
            let drawn = encoder.draw_mesh_threadgroups([1; 3], [1; 3], [1; 3]);
            assert!(
                matches!(
                    drawn,
                    Err(Error::Refused(Refusal::BufferOffsetAlignment { .. }))
                ),
                "{name}: a buffer 4 bytes past a multiple of 16: {drawn:?}"
            );
            ok(encoder.set_object_buffer(Some(&ctl), 0, 0));
            ok(encoder.draw_mesh_threadgroups([1; 3], [1; 3], [1; 3]));
            encoder.end_encoding();
            ran(name, &command_buffer);
            println!("mesh_draw_unaligned: {name}: refused off its alignment, drawn on it");
        });
    }

    /// A mesh draw under a viewport depth range past `[0, 1]` is refused (`DrawKind::Viewport`),
    /// as its mesh function folds no range, though its pass has no depth attachment: its fragment
    /// function, from its AIR, is taken to read `[[position]]`'s z or w. The same draw under
    /// `[0, 1]` draws.
    #[test]
    fn a_mesh_draw_under_a_depth_range_past_0_1_is_refused() {
        let draws = library(&engine_dir().join("mesh_draws.ll"));
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let mut d = MeshPipelineDescriptor::new(stage(&draws, "mesh_draws_grid"));
            d.fragment = Some(stage(&draws, "mesh_draws_fragment"));
            for color in d.color_attachments.iter_mut().take(2) {
                *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            }
            let Some(mesh_state) = made(name, &device, &d, listed) else {
                skipped(name, "no mesh set");
                return;
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let colors = [0, 1].map(|_| {
                target(
                    &device,
                    PixelFormat::RGBA32Uint,
                    TextureUsage::RENDER_TARGET,
                )
            });
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&two_colors(&colors)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let viewport = |zfar: f64| Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(SIDE),
                height: f64::from(SIDE),
                znear: 0.0,
                zfar,
            };
            ok(encoder.set_render_pipeline_state(&mesh_state));
            ok(encoder.set_viewport(viewport(2.0)));
            let before = device.counters().metrics();
            let refused = encoder.draw_mesh_threadgroups([1; 3], [1; 3], [4, 1, 1]);
            assert!(
                matches!(
                    refused,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::Viewport
                    }))
                ),
                "{name}: {refused:?}"
            );
            ok(encoder.set_viewport(viewport(1.0)));
            ok(encoder.draw_mesh_threadgroups([1; 3], [1; 3], [4, 1, 1]));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            assert_eq!(
                after.mesh_draws_launched - before.mesh_draws_launched,
                1,
                "{name}: the draw under [0, 1] alone is recorded"
            );
            println!("mesh_depth_range: {name}: refused under [0, 2], drawn under [0, 1]");
        });
    }

    /// A mesh function's lines draw the pixels a vertex function's do, by Bresenham's rule: the
    /// four lines of `engine/mesh_lines`, whose ends lie off the pixels' centres, where a device's
    /// default rule (a rectangle of the line's width) covers other end pixels. The first line,
    /// from (1.75, 1.5) to (5.75, 1.5), exits the diamonds of columns 1 to 4 and no other. At
    /// line width 2 the mesh draw is `DrawKind::LineWidth`, as a draw of lines is.
    #[test]
    fn a_mesh_function_s_lines_draw_the_pixels_a_vertex_function_s_do() {
        let lines = library(&engine_dir().join("mesh_lines.ll"));
        let pixels = [
            [1.75, 1.5],
            [5.75, 1.5],
            [0.25, 3.0],
            [6.25, 3.0],
            [7.5, 1.75],
            [7.5, 5.75],
            [0.25, 4.25],
            [5.75, 7.5],
        ];
        let half = SIDE as f32 / 2.0;
        let ends = floats(
            &pixels
                .map(|[x, y]| [x / half - 1.0, 1.0 - y / half])
                .concat(),
        );
        let color = ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint);
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let mut d = MeshPipelineDescriptor::new(stage(&lines, "mesh_lines_mesh"));
            d.fragment = Some(stage(&lines, "mesh_lines_fragment"));
            d.color_attachments[0] = Some(color);
            let Some(mesh_state) = made(name, &device, &d, listed) else {
                skipped(name, "no mesh set");
                return;
            };
            let mut d = RenderPipelineDescriptor::new(stage(&lines, "mesh_lines_vertex"));
            d.fragment = Some(stage(&lines, "mesh_lines_fragment"));
            d.color_attachments[0] = Some(color);
            let vertex_state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let ends = buffers.of(&device, &ends);
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // Each texel's line, a row of digits a row, 0 where none drew.
            let drawn = |draw: &dyn Fn(&mut RenderCommandEncoder)| {
                let color = target(
                    &device,
                    PixelFormat::RGBA32Uint,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                draw(&mut encoder);
                encoder.end_encoding();
                ran(name, &command_buffer);
                let digits = |row: &[u8]| -> String {
                    (row.chunks(16)).map(|texel| texel[0].to_string()).collect()
                };
                (read(&color, 16).chunks(16 * SIDE as usize))
                    .map(digits)
                    .collect::<Vec<_>>()
            };
            let by_vertex = drawn(&|encoder| {
                ok(encoder.set_render_pipeline_state(&vertex_state));
                ok(encoder.set_vertex_buffer(Some(&ends), 0, 0));
                ok(encoder.draw_primitives(PrimitiveType::Line, 0, 8, 1, 0));
            });
            let by_mesh = drawn(&|encoder| {
                ok(encoder.set_render_pipeline_state(&mesh_state));
                ok(encoder.set_mesh_buffer(Some(&ends), 0, 0));
                ok(encoder.draw_mesh_threadgroups([1; 3], [1; 3], [8, 1, 1]));
            });
            println!("mesh_lines: {name}: vertex {by_vertex:?}; mesh {by_mesh:?}");
            assert_eq!(by_vertex[1][..7], *"0111100", "{name}: the first line");
            assert_eq!(by_mesh, by_vertex, "{name}: the mesh function's lines");
            // At another width its lines are refused, as a vertex function's are.
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_render_pipeline_state(&mesh_state));
            ok(encoder.set_mesh_buffer(Some(&ends), 0, 0));
            encoder.set_line_width(2.0);
            let wide = encoder.draw_mesh_threadgroups([1; 3], [1; 3], [8, 1, 1]);
            assert!(
                matches!(
                    wide,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::LineWidth
                    }))
                ),
                "{name}: a mesh function's lines at width 2: {wide:?}"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
        });
    }

    /// The encoder's depth bias moves a mesh function's triangles and not its lines, as Metal
    /// biases triangles alone. Vulkan leaves a biased line to the device ("Depth bias may also be
    /// applied to line and point topology primitives received by the rasterizer"), so a draw of
    /// lines records no bias. The four lines of `mesh_lines` and the triangle of
    /// `mesh_barrier_cover`, over the target's last pixel, which no line meets, all lie at the
    /// depth the pass clears to: under `Less` a draw writes there only where the bias, of -2^20,
    /// brings it nearer. A line draw after a triangle draw of the same encoder, and the other way
    /// round, records its own.
    #[test]
    fn a_mesh_function_s_lines_take_no_depth_bias() {
        let lines = library(&engine_dir().join("mesh_lines.ll"));
        let cover = library(&engine_dir().join("mesh_barrier.ll"));
        let ends = floats(&[
            -0.75, 0.5, 0.25, 0.5, -0.75, -0.25, 0.25, -0.25, -0.5, 0.75, -0.5, -0.75, -0.75,
            -0.75, 0.75, -0.5,
        ]);
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let of = |library: &crate::Library, mesh: &str, fragment: &str| {
                let mut d = MeshPipelineDescriptor::new(stage(library, mesh));
                d.fragment = Some(stage(library, fragment));
                d.depth_format = Some(PixelFormat::Depth32Float);
                made(name, &device, &d, listed)
            };
            let (Some(line_state), Some(triangle_state)) = (
                of(&lines, "mesh_lines_mesh", "mesh_lines_fragment"),
                of(&cover, "mesh_barrier_cover", "mesh_barrier_fragment"),
            ) else {
                skipped(name, "no mesh set");
                return;
            };
            let mut tests = DepthStencilDescriptor::default();
            tests.depth_compare_function = CompareFunction::Less;
            tests.depth_write_enabled = true;
            let tests = device.new_depth_stencil_state(&tests);
            let mut buffers = Buffers::new(&device);
            let ends = buffers.of(&device, &ends);
            let queue = device.new_command_queue(4).expect("a queue");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // Whether the command buffer holds the bias enabled after `draws`, each whether it is
            // the triangle's, whether they wrote the triangle's pixel, and how many others.
            let drawn = |draws: &[bool]| {
                let depth = target(
                    &device,
                    PixelFormat::Depth32Float,
                    TextureUsage::RENDER_TARGET,
                );
                let mut d = RenderPassDescriptor::default();
                d.depth_attachment.texture = Some(depth.clone());
                d.depth_attachment.load_action = LoadAction::Clear;
                d.depth_attachment.store_action = StoreAction::Store;
                d.depth_attachment.clear_depth = 0.5;
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_depth_stencil_state(Some(&tests)));
                encoder.set_depth_bias(-1_048_576.0, 0.0, 0.0);
                ok(encoder.set_mesh_buffer(Some(&ends), 0, 0));
                for &triangle in draws {
                    let (state, threads) = match triangle {
                        true => (&triangle_state, 3),
                        false => (&line_state, 8),
                    };
                    ok(encoder.set_render_pipeline_state(state));
                    ok(encoder.draw_mesh_threadgroups([1; 3], [1; 3], [threads, 1, 1]));
                }
                encoder.end_encoding();
                let biased = command_buffer.depth_biased_for_test();
                ran(name, &command_buffer);
                let mut wrote = [0, 0];
                for (at, texel) in read(&depth, 4).chunks(4).enumerate() {
                    let outside = at as u32 != SIDE * SIDE - 1;
                    wrote[usize::from(outside)] += u32::from(texel != 0.5_f32.to_le_bytes());
                }
                (biased, wrote[0] > 0, wrote[1])
            };
            let got = [&[false][..], &[true, false], &[false, true]].map(drawn);
            println!("mesh_lines_bias: {name}: {got:?}");
            let want = [
                (Some(false), false, 0),
                (Some(false), true, 0),
                (Some(true), true, 0),
            ];
            assert_eq!(
                got, want,
                "{name}: lines, a triangle then lines, lines then a triangle: the bias enabled, \
                 whether the triangle's pixel was written, how many others were"
            );
        });
    }

    /// A mesh function that writes `[[render_target_array_index]]` (`mesh_layered`) draws in a pass
    /// of as many layers as the device's `maxMeshOutputLayers`, 16 at most here, into the last of
    /// them, the others keeping the clear; in a pass of one layer more than the limit its draw is
    /// `Limit::MeshOutputLayers`, whatever layer it would choose, and one of an empty grid is not
    /// refused. A device whose limit is past 16 draws alone.
    #[test]
    fn a_mesh_function_that_writes_its_layer_draws_in_a_pass_the_device_takes() {
        let (layered, white) = (
            library(&engine_dir().join("mesh_amplified.ll")),
            library(&engine_dir().join("rt6_viewports.ll")),
        );
        const MOST: u32 = 16;
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let mut d = MeshPipelineDescriptor::new(stage(&layered, "mesh_layered"));
            d.fragment = Some(stage(&white, "rt6_white"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            let Some(state) = made(name, &device, &d, listed) else {
                skipped(name, "no mesh set");
                return;
            };
            let max = (device.core().translator.profile().limits().mesh).max_mesh_output_layers;
            let queue = device.new_command_queue(4).expect("a queue");
            let mut buffers = Buffers::new(&device);
            let ok = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            // The slices of a cleared pass of `layers` whose one triangle chooses the last, and
            // what its draw answered.
            let mut draw = |layers: u32| {
                let mut d = TextureDescriptor::new(
                    TextureType::Type2DArray,
                    PixelFormat::RGBA8Unorm,
                    SIDE,
                    SIDE,
                );
                d.array_length = layers;
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = StorageMode::Shared;
                let texture = (device.new_texture_for_views(&d)).expect("a target");
                let mut pass = RenderPassDescriptor {
                    render_target_array_length: layers,
                    ..RenderPassDescriptor::default()
                };
                pass.color_attachments[0].texture = Some(texture.clone());
                pass.color_attachments[0].load_action = LoadAction::Clear;
                pass.color_attachments[0].clear_color = ClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 0.0,
                };
                let chosen: Vec<u8> = [layers - 1, 0]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                let chosen = buffers.of(&device, &chosen);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_mesh_buffer(Some(&chosen), 0, 0));
                ok(encoder.draw_mesh_threadgroups([0, 1, 1], [1; 3], [3, 1, 1]));
                let drawn = encoder.draw_mesh_threadgroups([1; 3], [1; 3], [3, 1, 1]);
                encoder.end_encoding();
                ran(name, &command_buffer);
                let row = u64::from(SIDE) * 4;
                let slices: Vec<bool> = (0..layers)
                    .map(|slice| {
                        let bytes = texels_of(&texture, 0, slice, (row * u64::from(SIDE)) as usize);
                        bytes.contains(&0xFF)
                    })
                    .collect();
                (drawn, slices)
            };
            let layers = max.min(MOST);
            let (drawn, slices) = draw(layers);
            println!(
                "mesh_layers: {name}: {layers} layers of at most {max}: drawn into {slices:?}"
            );
            ok(drawn);
            let last: Vec<bool> = (1..=layers).map(|layer| layer == layers).collect();
            assert_eq!(slices, last, "{name}: the last of {layers} layers alone");
            if max > MOST {
                skipped(name, "takes more than 16 layers: no draw past its limit");
                return;
            }
            let (refused, slices) = draw(max + 1);
            println!("mesh_layers: {name}: {} layers: {refused:?}", max + 1);
            let limit = Limit::MeshOutputLayers {
                layers: max + 1,
                max,
            };
            assert!(
                matches!(refused, Err(Error::Limit(got)) if got == limit),
                "{name}: {refused:?}"
            );
            assert!(!slices.contains(&true), "{name}: nothing drawn: {slices:?}");
        });
    }

    /// The mesh function of `mesh_memory` declares 256 vertices and 128 primitives whose outputs take
    /// 32,768 bytes with its small outputs in shared locations and no primitive ID. Every pixel of
    /// its draw holds each output's own value. Behind a fragment function that reads
    /// `[[primitive_id]]` they take 34,816: the state is made where the device's
    /// `maxMeshOutputMemorySize` holds them, each pixel then reading the slot of its primitive, 126
    /// or 127, and refused naming `MeshShading` where it does not.
    #[test]
    fn a_mesh_function_that_fills_the_output_memory_draws_each_output() {
        let memory = library(&fixtures_dir().join("mesh_memory/mesh_memory.ll"));
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let descriptor = |fragment: &str| {
                let mut d = MeshPipelineDescriptor::new(stage(&memory, "mesh_memory_mesh"));
                d.fragment = Some(stage(&memory, fragment));
                for slot in d.color_attachments.iter_mut().take(2) {
                    *slot = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
                }
                d
            };
            let Some(state) = made(name, &device, &descriptor("mesh_memory_fragment"), listed)
            else {
                skipped(name, "no mesh set");
                return;
            };
            let queue = device.new_command_queue(4).expect("a queue");
            // The two words' texels of a draw of `state` over the whole target.
            let draw = |state: &RenderPipelineState| {
                let colors = [0, 1].map(|_| {
                    target(
                        &device,
                        PixelFormat::RGBA32Uint,
                        TextureUsage::RENDER_TARGET,
                    )
                });
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&two_colors(&colors)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                (encoder.set_render_pipeline_state(state))
                    .and_then(|()| encoder.draw_mesh_threadgroups([1; 3], [1; 3], [4, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
                colors.map(|color| {
                    let texels = read(&color, 16);
                    (texels.as_chunks::<16>().0.iter())
                        .map(|t| {
                            std::array::from_fn(|c| u32::from_le_bytes(t.as_chunks::<4>().0[c]))
                        })
                        .collect::<Vec<[u32; 4]>>()
                })
            };
            let first = [0x0403_0201, 0x0807_0605, 0x0C0B_0A09, 0x100F_0E0D];
            let second = [0x1413_1211, 0x1817_1615, 0x1C1B_1A19];
            let pixels = (SIDE * SIDE) as usize;
            let [a, b] = draw(&state);
            assert_eq!(a, vec![first; pixels], "{name}");
            assert_eq!(
                b,
                vec![[second[0], second[1], second[2], 0]; pixels],
                "{name}"
            );
            let max =
                (device.core().translator.profile().limits().mesh).max_mesh_output_memory_size;
            let with_id = descriptor("mesh_memory_fragment_id");
            match device
                .new_mesh_render_pipeline_state(&with_id, crate::tests::no_constexpr_samplers)
            {
                Ok(state) => {
                    assert!(max >= 34_816, "{name}: made at {max} bytes");
                    let [a, b] = draw(&state);
                    assert_eq!(a, vec![first; pixels], "{name}");
                    for word in b {
                        assert_eq!(word[..3], second, "{name}");
                        assert!([126, 127].contains(&word[3]), "{name}: {word:?}");
                    }
                    println!("mesh_memory: {name}: of {max} bytes, drawn with and without the ID");
                }
                Err(Error::Translation {
                    error: metal2vulkan::error::Error::Unsupported(u),
                    ..
                }) => {
                    assert!(max < 34_816, "{name}: refused at {max} bytes: {u:?}");
                    assert_eq!(u.feature, Feature::MeshShading, "{name}: {u:?}");
                    println!("mesh_memory: {name}: of {max} bytes, drawn, refused with the ID");
                }
                Err(error) => panic!("{name}: {error}"),
            }
        });
    }

    /// An object grid of 4,194,305 threadgroups along `x` is drawn as the device's task limits
    /// decide (`maxTaskWorkGroupCount`, `maxTaskWorkGroupTotalCount`, printed): one draw of its
    /// counts where it lies within them, counted whole (`Metrics::mesh_object_grids_whole`), and in
    /// pieces of one multi-draw where it lies past them, counted as such
    /// (`Metrics::mesh_object_grids_in_pieces`); either way its command buffer completes. Past them
    /// on every committed device, whose total is 4,194,304 and whose `x` count is at most that;
    /// within them under AMD's open Linux driver (AMDVLK 2025.Q2.1) on a Radeon 780M, which reports
    /// an `x` count of 4,294,967,295 and a total of 4,294,966,272, that count times its 1,024
    /// compute invocations in 32 bits: a grid past that is too long for a test, and the pieces go
    /// unrun there. Each object threadgroup launches `ctl.x + x` by `ctl.y` mesh threadgroups, and
    /// `ctl` is zero, so nothing is drawn and the attachments stay clear; the descriptor states one
    /// thread for the object stage, so a CPU device runs the grid in seconds.
    #[test]
    fn an_object_grid_of_4194305_threadgroups_draws_as_the_task_limits_decide() {
        let draws = library(&engine_dir().join("mesh_draws.ll"));
        const GROUPS: u32 = 4_194_305;
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let held = device.core().translator.profile().limits().mesh;
            let (count, total) = (
                held.max_task_work_group_count,
                held.max_task_work_group_total_count,
            );
            let within = GROUPS <= count[0] && GROUPS <= total;
            let mut d = MeshPipelineDescriptor::new(stage(&draws, "mesh_draws_mesh"));
            d.object = Some(stage(&draws, "mesh_draws_object"));
            d.fragment = Some(stage(&draws, "mesh_draws_fragment"));
            d.max_total_threads_per_object_threadgroup = Some(1);
            for color in d.color_attachments.iter_mut().take(2) {
                *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            }
            let Some(mesh_state) = made(name, &device, &d, listed) else {
                skipped(name, "no mesh set");
                return;
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let colors = [0, 1].map(|_| {
                target(
                    &device,
                    PixelFormat::RGBA32Uint,
                    TextureUsage::RENDER_TARGET,
                )
            });
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&two_colors(&colors)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            ok(encoder.set_render_pipeline_state(&mesh_state));
            ok(encoder.set_object_bytes(&[0; 16], 0));
            let before = device.counters().metrics();
            ok(encoder.draw_mesh_threadgroups([GROUPS, 1, 1], [1; 3], [1; 3]));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            let form = if within { "whole" } else { "in pieces" };
            assert_eq!(
                [
                    after.mesh_object_grids_in_pieces - before.mesh_object_grids_in_pieces,
                    after.mesh_object_grids_whole - before.mesh_object_grids_whole,
                ],
                if within { [0, 1] } else { [1, 0] },
                "{name}: the grid of {GROUPS} object threadgroups is drawn {form} under task \
                 counts {count:?} and total {total}"
            );
            for color in &colors {
                assert!(
                    read(color, 16).iter().all(|&byte| byte == 0),
                    "{name}: nothing is drawn"
                );
            }
            println!(
                "mesh_pieces: {name}: {GROUPS} object threadgroups drawn {form} under task counts \
                 {count:?} and total {total}"
            );
        });
    }

    /// The GPU time of a command buffer of one pass of `pass` whose commands `encode` gives,
    /// the median of nine after two unmeasured, in nanoseconds.
    #[cfg(m2v_gpu)]
    fn median_gpu_nanos(
        name: &str,
        queue: &crate::CommandQueue,
        pass: &RenderPassDescriptor,
        encode: impl Fn(&mut crate::RenderCommandEncoder) -> Result<(), Error>,
    ) -> u64 {
        let mut times = Vec::new();
        for at in 0..11 {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encode(&mut encoder).unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            if at >= 2 {
                times.push(
                    (command_buffer.gpu_end_time()).saturating_sub(command_buffer.gpu_start_time()),
                );
            }
        }
        times.sort_unstable();
        times[times.len() / 2]
    }

    /// The costs the runtime's mesh form adds, printed per card and asserting nothing about
    /// time: a state without an object function draws through its launcher's one task workgroup,
    /// and each stage's workgroup is the state's maximum `M`, the draw's threadgroup within it.
    /// Rows: a 1-group mesh-only draw against a 1-triangle vertex draw on the same kind of pass
    /// (the launcher's fixed cost), a 1-group draw of a state with an object function, whose task
    /// stage is the function's (the cost of any task stage beside the launcher's own), 65,535
    /// groups of 4 threads at the state's `M` and at `M` 4 (the idle invocations' cost), and the
    /// time per group between 1 and 65,535 groups. Run under `METAL2VULKAN_TEST_UNVALIDATED=1`,
    /// once per card: `--run-ignored only`.
    #[cfg(m2v_gpu)]
    #[test]
    #[ignore]
    fn mesh_costs_print_per_card() {
        let draws = library(&engine_dir().join("mesh_draws.ll"));
        let vertex = examples();
        each_device(|name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let queue = device.new_command_queue(4).expect("a queue");
            let mesh_state = |max: Option<u32>| {
                let mut d = MeshPipelineDescriptor::new(stage(&draws, "mesh_draws_grid"));
                d.fragment = Some(stage(&draws, "mesh_draws_fragment"));
                for color in d.color_attachments.iter_mut().take(2) {
                    *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
                }
                d.max_total_threads_per_mesh_threadgroup = max;
                made(name, &device, &d, listed)
            };
            let (Some(at_m), Some(at_4)) = (mesh_state(None), mesh_state(Some(4))) else {
                skipped(name, "no mesh set");
                return;
            };
            // A state with an object function, whose task stage is the function's, not the
            // launcher's.
            let mut d = MeshPipelineDescriptor::new(stage(&draws, "mesh_draws_mesh"));
            d.object = Some(stage(&draws, "mesh_draws_object"));
            d.fragment = Some(stage(&draws, "mesh_draws_fragment"));
            d.max_total_threads_per_object_threadgroup = Some(1);
            for color in d.color_attachments.iter_mut().take(2) {
                *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            }
            let object_state = made(name, &device, &d, listed).expect("an object state");
            let colors = [0, 1].map(|_| {
                target(
                    &device,
                    PixelFormat::RGBA32Uint,
                    TextureUsage::RENDER_TARGET,
                )
            });
            let mesh_pass = two_colors(&colors);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let vertex_state = state(
                name,
                &device,
                &descriptor(&vertex, "colored_fragment", PixelFormat::RGBA8Unorm),
            );
            let mut buffers = Buffers::new(&device);
            let (positions, colours) =
                crate::tests::draw::on_device::vertices(&device, &mut buffers);
            let vertex_pass = pass(&color, None);
            let mesh = |state: &RenderPipelineState, groups: u32| {
                let state = state.clone();
                move |encoder: &mut crate::RenderCommandEncoder| {
                    encoder.set_render_pipeline_state(&state)?;
                    encoder.draw_mesh_threadgroups([groups, 1, 1], [1; 3], [4, 1, 1])
                }
            };
            let triangle = median_gpu_nanos(name, &queue, &vertex_pass, |encoder| {
                encoder.set_render_pipeline_state(&vertex_state)?;
                encoder.set_vertex_buffer(Some(&positions), 0, 0)?;
                encoder.set_vertex_buffer(Some(&colours), 0, 1)?;
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
            });
            let one = median_gpu_nanos(name, &queue, &mesh_pass, mesh(&at_m, 1));
            let object_one = median_gpu_nanos(name, &queue, &mesh_pass, |encoder| {
                encoder.set_render_pipeline_state(&object_state)?;
                encoder.set_object_bytes(&[0; 16], 0)?;
                encoder.draw_mesh_threadgroups([1; 3], [1; 3], [1; 3])
            });
            let many = median_gpu_nanos(name, &queue, &mesh_pass, mesh(&at_m, 65_535));
            let many_at_4 = median_gpu_nanos(name, &queue, &mesh_pass, mesh(&at_4, 65_535));
            let m = at_m.max_total_threads_per_mesh_threadgroup();
            let per_group = many.saturating_sub(one) as f64 / 65_534.0;
            println!(
                "mesh_costs: {name}: vertex 1 triangle {triangle} ns; mesh-only 1 group {one} ns; \
                 object 1 group {object_one} ns; 65535 groups of 4 threads at M {m}: {many} ns, at M {}: {many_at_4} ns \
                 (x{:.2}); {per_group:.2} ns a group at M {m}",
                at_4.max_total_threads_per_mesh_threadgroup(),
                many as f64 / many_at_4.max(1) as f64,
            );
        });
    }
}
