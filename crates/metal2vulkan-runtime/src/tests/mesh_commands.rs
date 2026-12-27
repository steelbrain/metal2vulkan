//! Mesh draws of an indirect command buffer that the CPU encodes
//! (`crate::render_encoder`'s `execute_commands_in_buffer`), under a device cfg on every device of
//! the cfg's kind. Where the device has the mesh set:
//!
//! - an execution draws what the same draws encoded one by one do, through states with an object
//!   function and without, each command with its own state and buffers or the encoder's, over a
//!   range the CPU gives and one a buffer holds; a later command draws over an earlier one, and a
//!   reset command and one never encoded draw nothing. A state made with
//!   `supportIndirectCommandBuffers` draws an encoder's own draws as one made without does.
//! - an object function's threadgroup memory holds the lengths its command set, whatever the
//!   encoder's.
//! - what no execution can draw is refused by its type: a call of another kind of command, a state
//!   made without the flag, a threadgroup past Metal's maximum, an object grid past one draw's, and
//!   a buffer a function may write.
//!
//! Elsewhere a buffer of mesh draws is refused as `IndirectCommandsKind::MeshStages`.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{
        first_words, library, pass, read, stage, target, Buffers, SIDE,
    };
    use crate::tests::skips::skipped;
    use crate::{
        Buffer, ColorAttachmentDescriptor, Device, DispatchType, Error, Gap, IndirectCommandBuffer,
        IndirectCommandBufferDescriptor, IndirectCommandType, IndirectCommandsKind, Limit,
        LoadAction, MeshPipelineDescriptor, PixelFormat, PrimitiveType, Refusal,
        RenderCommandEncoder, RenderPassDescriptor, RenderPipelineState, Resource, ResourceUsage,
        Texture, TextureUsage,
    };
    use metal2vulkan_devtools::engine_dir;

    /// The state of `mesh`, and of `object` where there is one, of the fixture `file` into `colors`
    /// `RGBA32Uint` colours, for indirect command buffers where `flagged`; none on a device without
    /// the mesh set.
    fn state(
        device: &Device,
        file: &str,
        (object, mesh, fragment): (Option<&str>, &str, &str),
        (colors, flagged): (usize, bool),
    ) -> Option<RenderPipelineState> {
        (device.extensions().iter())
            .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME)
            .then(|| {
                let library = library(&engine_dir().join(file));
                let mut d = MeshPipelineDescriptor::new(stage(&library, mesh));
                d.object = object.map(|object| stage(&library, object));
                d.fragment = Some(stage(&library, fragment));
                for color in d.color_attachments.iter_mut().take(colors) {
                    *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
                }
                d.support_indirect_command_buffers = flagged;
                (device.new_mesh_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                    .unwrap_or_else(|error| panic!("{mesh}: {error}"))
            })
    }

    /// The states of `mesh_draws` with its object function and without.
    fn states(device: &Device, flagged: bool) -> Option<[RenderPipelineState; 2]> {
        let fragment = "mesh_draws_fragment";
        let of = |object, mesh| {
            let functions = (object, mesh, fragment);
            state(device, "mesh_draws.ll", functions, (2, flagged))
        };
        Some([
            of(Some("mesh_draws_object"), "mesh_draws_mesh")?,
            of(None, "mesh_draws_grid")?,
        ])
    }

    /// A descriptor of mesh draws of one object buffer, whose commands take the encoder's state and
    /// buffers.
    fn descriptor() -> IndirectCommandBufferDescriptor {
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types =
            IndirectCommandType::DRAW_MESH_THREADGROUPS | IndirectCommandType::DRAW_MESH_THREADS;
        d.max_object_buffer_bind_count = 1;
        d.inherit_pipeline_state = true;
        d.inherit_buffers = true;
        d
    }

    /// A draw of `mesh_draws`' states: its grid in threads, or in threadgroups, its object and mesh
    /// threads per threadgroup, and which of the control words its object function reads, where its
    /// state has one.
    #[derive(Clone, Copy, Debug)]
    struct Drawn {
        threads: bool,
        grid: [u32; 3],
        sizes: [[u32; 3]; 2],
        control: Option<u64>,
    }

    /// The commands: each covers pixels the ones before it drew.
    const DRAWS: [Option<Drawn>; 5] = [
        Some(Drawn {
            threads: false,
            grid: [3, 2, 1],
            sizes: [[1; 3], [4, 1, 1]],
            control: None,
        }),
        // Never encoded.
        None,
        // Two whole object threadgroups along x, and a partial one.
        Some(Drawn {
            threads: true,
            grid: [5, 1, 1],
            sizes: [[2, 1, 1], [1; 3]],
            control: Some(1),
        }),
        Some(Drawn {
            threads: false,
            grid: [2, 1, 1],
            sizes: [[4, 1, 1], [3, 1, 1]],
            control: Some(0),
        }),
        // Rounded down to one threadgroup along y.
        Some(Drawn {
            threads: true,
            grid: [4, 3, 1],
            sizes: [[1; 3], [2, 2, 1]],
            control: None,
        }),
    ];

    /// The control words, 16 bytes each.
    fn control(device: &Device, buffers: &mut Buffers) -> Buffer {
        let words = [2u32, 1, 0, 0, 1, 2, 0, 0];
        buffers.of(device, words.map(u32::to_le_bytes).as_flattened())
    }

    fn two_colors(colors: &[Texture; 2]) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        for (at, color) in d.color_attachments.iter_mut().zip(colors) {
            at.texture = Some(color.clone());
            at.load_action = LoadAction::Clear;
        }
        d
    }

    /// What a pass that `encode` encodes leaves in its two colours.
    fn drawn(
        name: &str,
        device: &Device,
        encode: impl FnOnce(&mut RenderCommandEncoder) -> Result<(), Error>,
    ) -> [Vec<u8>; 2] {
        let usage = TextureUsage::RENDER_TARGET;
        let colors = [0; 2].map(|_| target(device, PixelFormat::RGBA32Uint, usage));
        let queue = device.new_command_queue(2).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&two_colors(&colors)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        encode(&mut encoder).unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
        colors.each_ref().map(|color| read(color, 16))
    }

    /// Encodes the draws `of` as the encoder's own, with `states`.
    fn one_by_one(
        encoder: &mut RenderCommandEncoder,
        [object, grid]: &[RenderPipelineState; 2],
        control: &Buffer,
        of: &[Option<Drawn>],
    ) -> Result<(), Error> {
        for draw in of.iter().flatten() {
            let state = match draw.control {
                Some(at) => {
                    encoder.set_object_buffer(Some(control), 16 * at, 0)?;
                    object
                }
                None => grid,
            };
            encoder.set_render_pipeline_state(state)?;
            let [object, mesh] = draw.sizes;
            match draw.threads {
                true => encoder.draw_mesh_threads(draw.grid, object, mesh)?,
                false => encoder.draw_mesh_threadgroups(draw.grid, object, mesh)?,
            }
        }
        Ok(())
    }

    /// The draws `of` as commands of a new buffer of `d`.
    fn commands(
        device: &Device,
        d: &IndirectCommandBufferDescriptor,
        [object, grid]: &[RenderPipelineState; 2],
        control: &Buffer,
        of: &[Option<Drawn>],
    ) -> Result<IndirectCommandBuffer, Error> {
        let buffer = device.new_indirect_command_buffer(d, of.len() as u32)?;
        for (at, draw) in (0..).zip(of) {
            let Some(draw) = draw else {
                continue;
            };
            let command = buffer.indirect_render_command(at)?;
            if !d.inherit_pipeline_state {
                command.set_render_pipeline_state(match draw.control {
                    Some(_) => object,
                    None => grid,
                })?;
            }
            if let (Some(at), false) = (draw.control, d.inherit_buffers) {
                command.set_object_buffer(Some(control), 16 * at, 0)?;
            }
            let [object, mesh] = draw.sizes;
            match draw.threads {
                true => command.draw_mesh_threads(draw.grid, object, mesh)?,
                false => command.draw_mesh_threadgroups(draw.grid, object, mesh)?,
            }
        }
        Ok(buffer)
    }

    /// The commands of a buffer draw what the same draws do one by one, whole, over a range and over
    /// ranges a buffer holds.
    #[test]
    fn mesh_commands_draw_what_their_draws_do() {
        each_device(|name, _, device| {
            let (Some(plain), Some(flagged)) = (states(&device, false), states(&device, true))
            else {
                skipped(name, "no mesh set");
                let made = device.new_indirect_command_buffer(&descriptor(), 1);
                assert!(refuses(&made, IndirectCommandsKind::MeshStages), "{name}");
                return;
            };
            let mut buffers = Buffers::new(&device);
            let control = control(&device, &mut buffers);
            let mut d = descriptor();
            d.inherit_pipeline_state = false;
            d.inherit_buffers = false;
            let whole = commands(&device, &d, &flagged, &control, &DRAWS)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // A range of the first three, one past the end, and an empty one.
            let ranges = [1u32, 3, 2, 9, 4, 0];
            let held = buffers.of(&device, ranges.map(u32::to_le_bytes).as_flattened());
            let cleared = drawn(name, &device, |_| Ok(()));
            let rows = [
                (0..5, None),
                (2..4, None),
                (1..4, Some(0)),
                (2..5, Some(8)),
                (4..4, Some(16)),
            ];
            for (range, at) in rows {
                let of = &DRAWS[range.start as usize..range.end as usize];
                let want = drawn(name, &device, |encoder| {
                    one_by_one(encoder, &plain, &control, of)
                });
                assert_eq!(want != cleared, !of.is_empty(), "{name}: {range:?} draws");
                let direct = drawn(name, &device, |encoder| {
                    one_by_one(encoder, &flagged, &control, of)
                });
                assert!(
                    direct == want,
                    "{name}: {range:?} drawn by the flagged states"
                );
                let executed = drawn(name, &device, |encoder| {
                    // The commands draw with buffers of their own, and what the encoder set stays.
                    encoder.set_object_bytes(&[0xff; 16], 0)?;
                    match at {
                        Some(at) => {
                            encoder.execute_commands_in_buffer_with_range(&whole, &held, at)
                        }
                        None => encoder.execute_commands_in_buffer(&whole, range.clone()),
                    }
                });
                assert!(
                    executed == want,
                    "{name}: commands {range:?}, held at {at:?}"
                );
            }
        });
    }

    /// Commands that inherit the encoder's state and buffers draw with them, and an encoder's own
    /// draw after them with what the encoder set. A reset command draws nothing.
    #[test]
    fn mesh_commands_draw_with_what_they_inherit() {
        each_device(|name, _, device| {
            let Some(states) = states(&device, true) else {
                skipped(name, "no mesh set");
                return;
            };
            let mut buffers = Buffers::new(&device);
            let control = control(&device, &mut buffers);
            // The draws of the state with an object function, and one that is reset.
            let of = [DRAWS[2], DRAWS[3], DRAWS[2]];
            let made = commands(&device, &descriptor(), &states, &control, &of)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (made.indirect_render_command(2).expect("a command")).reset();
            let [object, grid] = &states;
            let last = DRAWS[0].expect("a draw");
            let want = drawn(name, &device, |encoder| {
                encoder.set_object_buffer(Some(&control), 16, 0)?;
                encoder.set_render_pipeline_state(object)?;
                for draw in of[..2].iter().flatten() {
                    let [object, mesh] = draw.sizes;
                    match draw.threads {
                        true => encoder.draw_mesh_threads(draw.grid, object, mesh)?,
                        false => encoder.draw_mesh_threadgroups(draw.grid, object, mesh)?,
                    }
                }
                encoder.set_render_pipeline_state(grid)?;
                encoder.draw_mesh_threadgroups(last.grid, last.sizes[0], last.sizes[1])
            });
            let before = device.counters().metrics();
            let executed = drawn(name, &device, |encoder| {
                encoder.set_object_buffer(Some(&control), 16, 0)?;
                encoder.set_render_pipeline_state(object)?;
                encoder.execute_commands_in_buffer(&made, 0..3)?;
                encoder.set_render_pipeline_state(grid)?;
                encoder.draw_mesh_threadgroups(last.grid, last.sizes[0], last.sizes[1])
            });
            assert!(executed == want, "{name}");
            let after = device.counters().metrics();
            assert_eq!(
                [
                    after.indirect_executions - before.indirect_executions,
                    after.indirect_execution_commands - before.indirect_execution_commands,
                    after.mesh_draws_launched - before.mesh_draws_launched,
                ],
                [1, 3, 1],
                "{name}: what was counted"
            );
        });
    }

    /// An object function's threadgroup memory holds the lengths each command set, and the
    /// encoder's own draw after them the encoder's.
    #[test]
    fn mesh_commands_set_their_object_threadgroup_memory() {
        each_device(|name, _, device| {
            let functions = (Some("mol_object"), "mol_mesh", "mol_fragment");
            let Some(state) = state(&device, "mesh_object_lengths.ll", functions, (1, true)) else {
                skipped(name, "no mesh set");
                return;
            };
            const COMMANDS: u32 = 3;
            let mut buffers = Buffers::new(&device);
            let out = buffers.of(&device, &[0; (COMMANDS as usize + 1) * 16]);
            let uses: Vec<u8> = (0..=COMMANDS)
                .flat_map(|draw| [128 * (draw + 1), 4, draw, 0])
                .flat_map(u32::to_le_bytes)
                .collect();
            let uses = buffers.of(&device, &uses);
            let mut d = descriptor();
            d.inherit_buffers = false;
            d.max_object_buffer_bind_count = 2;
            d.max_object_threadgroup_memory_bind_count = 2;
            let ok = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let made = (device.new_indirect_command_buffer(&d, COMMANDS)).expect("a buffer");
            for at in 0..COMMANDS {
                let command = made.indirect_render_command(at).expect("a command");
                ok(command.set_object_buffer(Some(&uses), 16 * u64::from(at), 0));
                ok(command.set_object_buffer(Some(&out), 0, 1));
                ok(command.set_object_threadgroup_memory_length(4 * 128 * (at + 1), 0));
                ok(command.set_object_threadgroup_memory_length(16, 1));
                ok(command.draw_mesh_threadgroups([1; 3], [16, 1, 1], [1; 3]));
            }
            let past = (made.indirect_render_command(0).expect("a command"))
                .set_object_threadgroup_memory_length(16, 2);
            assert!(
                matches!(past, Err(Error::Refused(Refusal::BufferIndex { index: 2 }))),
                "{name}: {past:?}"
            );
            let color = target(
                &device,
                PixelFormat::RGBA32Uint,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_object_buffer(Some(&uses), 16 * u64::from(COMMANDS), 0));
            ok(encoder.set_object_buffer(Some(&out), 0, 1));
            ok(encoder.set_object_threadgroup_memory_length(4 * 128 * (COMMANDS + 1), 0));
            ok(encoder.set_object_threadgroup_memory_length(16, 1));
            ok(encoder.execute_commands_in_buffer(&made, 0..COMMANDS));
            ok(encoder.draw_mesh_threadgroups([1; 3], [16, 1, 1], [1; 3]));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let records = first_words(&out, (COMMANDS as usize + 1) * 4);
            for (record, draw) in records.as_chunks::<4>().0.iter().zip(0..) {
                let words = 128 * (draw + 1);
                let seed = (draw + 1) * 0x10001;
                let last = [seed ^ ((words - 1) * 7), seed + 3 * 13];
                assert_eq!(record[2..], last, "{name}: draw {draw} of {words} words");
            }
        });
    }

    /// Whether `result` is the refusal of an indirect command buffer by `of`.
    fn refuses<T>(result: &Result<T, Error>, of: IndirectCommandsKind) -> bool {
        matches!(result, Err(Error::Unsupported(Gap::IndirectCommandBuffers { kind })) if *kind == of)
    }

    /// What no execution draws, and what no command of a buffer of mesh draws takes, by its type.
    #[test]
    fn mesh_commands_refuse_what_they_cannot_draw() {
        each_device(|name, _, device| {
            let (Some(plain), Some(flagged)) = (states(&device, false), states(&device, true))
            else {
                skipped(name, "no mesh set");
                return;
            };
            let kind = |result: Result<(), Error>| {
                matches!(result, Err(Error::Refused(Refusal::CommandKind)))
            };
            let mut mixed = descriptor();
            mixed.command_types = mixed.command_types | IndirectCommandType::DRAW;
            let made = device.new_indirect_command_buffer(&mixed, 1);
            assert!(
                refuses(&made, IndirectCommandsKind::DrawsAndMeshDraws),
                "{name}: a mesh draw beside another"
            );
            let mut d = descriptor();
            d.inherit_pipeline_state = false;
            let made = (device.new_indirect_command_buffer(&d, 1)).expect("a buffer");
            let command = made.indirect_render_command(0).expect("a command");
            assert!(
                kind(command.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)),
                "{name}: a draw of primitives"
            );
            assert!(
                kind(command.set_vertex_buffer(None, 0, 0)),
                "{name}: a vertex buffer"
            );
            let mut plain_draws = IndirectCommandBufferDescriptor::new();
            plain_draws.command_types = IndirectCommandType::DRAW;
            if let Ok(draws) = device.new_indirect_command_buffer(&plain_draws, 1) {
                let draw = draws.indirect_render_command(0).expect("a command");
                assert!(
                    kind(draw.draw_mesh_threadgroups([1; 3], [1; 3], [1; 3])),
                    "{name}: a mesh draw of a buffer of draws"
                );
                assert!(
                    kind(draw.set_object_buffer(None, 0, 0)),
                    "{name}: an object buffer of a buffer of draws"
                );
            }
            let unflagged = command.set_render_pipeline_state(&plain[1]);
            assert!(
                refuses(&unflagged, IndirectCommandsKind::UnflaggedState),
                "{name}: {unflagged:?}"
            );
            // At the execution: the threadgroup and the grid are the state's to take.
            let execute =
                |inherited: &RenderPipelineState, grid: [u32; 3], sizes: [[u32; 3]; 2]| {
                    let made =
                        (device.new_indirect_command_buffer(&descriptor(), 1)).expect("a buffer");
                    let command = made.indirect_render_command(0).expect("a command");
                    (command.draw_mesh_threadgroups(grid, sizes[0], sizes[1])).expect("a draw");
                    let usage = TextureUsage::RENDER_TARGET;
                    let colors = [0; 2].map(|_| target(&device, PixelFormat::RGBA32Uint, usage));
                    let queue = device.new_command_queue(2).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&two_colors(&colors)))
                        .expect("an encoder");
                    encoder
                        .set_render_pipeline_state(inherited)
                        .expect("a state");
                    encoder.set_object_bytes(&[0; 16], 0).expect("bytes");
                    let executed = encoder.execute_commands_in_buffer(&made, 0..1);
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    executed
                };
            let [object, alone] = &flagged;
            let unflagged = execute(&plain[1], [1; 3], [[1; 3]; 2]);
            assert!(
                refuses(&unflagged, IndirectCommandsKind::UnflaggedState),
                "{name}: {unflagged:?}"
            );
            let threads = execute(alone, [1; 3], [[1; 3], [1025, 1, 1]]);
            assert!(
                matches!(
                    threads,
                    Err(Error::Refused(Refusal::ThreadgroupSize {
                        size: [1025, 1, 1],
                        ..
                    }))
                ),
                "{name}: {threads:?}"
            );
            // An object grid of no more than Metal's, past every device's task total.
            let grid = [u32::MAX, 1, 1];
            let beyond = execute(object, grid, [[1; 3]; 2]);
            assert!(
                matches!(
                    beyond,
                    Err(Error::Limit(Limit::ObjectThreadgroups { groups, .. })) if groups == grid
                ),
                "{name}: {beyond:?}"
            );
            // No function writes a mesh draw yet.
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            let declared =
                encoder.use_resource(Resource::IndirectCommandBuffer(&made), ResourceUsage::WRITE);
            assert!(
                refuses(&declared, IndirectCommandsKind::EncodedMeshes),
                "{name}: {declared:?}"
            );
            encoder.end_encoding();
            ran(name, &command_buffer);
            const { assert!(SIDE >= 8) };
        });
    }
}
