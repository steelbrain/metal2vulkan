//! Which reads through the attachment feedback loop at the fragments' own pixels wait on a
//! by-region barrier, under a device cfg on every device of the cfg's kind that has the loop: one
//! that draws in or beside a rectangle a draw since the pass's last barrier rendered, whatever
//! recorded that draw, and no other (`RenderCommandEncoder::near_drawn`).
//!
//! Each pass's texels are compared with what the draws leave in order, and its barriers inside the
//! rendering with those the rectangles ask for. The functions, written here in AIR, run a loop
//! whose length a buffer gives before they write, so that a read a barrier does not hold back has
//! the time to overtake the write it should follow.
//!
//! The rectangles name no attachment. A draw that wrote another colour of the pass than the one
//! read is waited on too, which is how attachments that share bytes are held apart with no table of
//! them.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{fixture, stage, state, texels_of, Buffers};
    use crate::tests::indirect::on_device::{commands, ok};
    use crate::tests::skips::skipped;
    use crate::tests::small_draws::on_device::Random;
    use crate::{
        Buffer, ClearColor, ColorAttachmentDescriptor, Device, IndexBuffer, IndexClass, IndexType,
        IndirectCommandBuffer, IndirectCommandBufferDescriptor, IndirectCommandType, Library,
        LoadAction, MeshPipelineDescriptor, Metrics, PixelFormat, PrimitiveType,
        RenderCommandEncoder, RenderPassDescriptor, RenderPipelineDescriptor, RenderPipelineState,
        ScissorRect, StorageMode, StoreAction, Texture, TextureDescriptor, TextureType,
        TextureUsage, Viewport,
    };
    use metal2vulkan::metal::ColorWriteMask;
    use metal2vulkan_devtools::llvm_assemble_text;

    /// The targets' side, in pixels.
    const SIDE: u32 = 128;
    /// The loop length of a draw another should wait on.
    const SLOW: u32 = 2048;
    const FORMAT: PixelFormat = PixelFormat::RGBA32Uint;

    type Rect = [[u32; 2]; 2];

    /// A fragment function `name` of the arguments `more` past its position and its loop's length:
    /// `value` computes `%value` from `%late`, four words that are 0 and that only the loop's end
    /// tells.
    fn function(name: &str, more: &str, value: &str) -> String {
        format!(
            "define <4 x i32> @{name}(<4 x float> %position, ptr addrspace(2) %rounds{more}) {{
entry:
  %fx = extractelement <4 x float> %position, i64 0
  %x = call i32 @air.convert.u.i32.f.f32(float %fx)
  %fy = extractelement <4 x float> %position, i64 1
  %y = call i32 @air.convert.u.i32.f.f32(float %fy)
  %column = mul i32 %x, 4099
  %row = mul i32 %y, 65537
  %pixel = add i32 %column, %row
  %seed = add i32 %pixel, 1
  %length = load i32, ptr addrspace(2) %rounds, align 4
  br label %head

head:
  %at = phi i32 [ 0, %entry ], [ %next, %body ]
  %word = phi i32 [ %seed, %entry ], [ %w6, %body ]
  %more = icmp ult i32 %at, %length
  br i1 %more, label %body, label %done

body:
  %w1 = shl i32 %word, 13
  %w2 = xor i32 %word, %w1
  %w3 = lshr i32 %w2, 17
  %w4 = xor i32 %w2, %w3
  %w5 = shl i32 %w4, 5
  %w6 = xor i32 %w4, %w5
  %next = add i32 %at, 1
  br label %head

done:
  %zero = icmp eq i32 %word, 0
  %bit = zext i1 %zero to i32
  %first = insertelement <4 x i32> poison, i32 %bit, i64 0
  %late = shufflevector <4 x i32> %first, <4 x i32> poison, <4 x i32> zeroinitializer
{value}
  ret <4 x i32> %value
}}

"
        )
    }

    /// `loop_fetch` reads colour 0 by a colour read, `loop_read` through a texture at its own
    /// pixel, and each writes [`counted`] of what it read; `loop_solid` writes [`SOLID`],
    /// `loop_storing` too, and a word of a buffer; `loop_beside` writes it into colour 1.
    fn functions() -> Library {
        const COUNT: &str = "  %thrice = mul <4 x i32> %own, <i32 3, i32 3, i32 3, i32 3>
  %more_of = add <4 x i32> %thrice, <i32 1, i32 2, i32 3, i32 4>
  %value = add <4 x i32> %more_of, %late";
        const PLAIN: &str = "  %value = add <4 x i32> <i32 9, i32 9, i32 9, i32 9>, %late";
        let read = format!(
            "  %place = shufflevector <4 x float> %position, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %pixels = call <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float> %place)
  %sampler = call ptr addrspace(2) @air.get_read_sampler()
  %texel = call {{ <4 x i32>, i8 }} @air.read_texture_2d.u.v4i32(ptr addrspace(1) readonly captures(none) %under, ptr addrspace(2) %sampler, <2 x i32> %pixels, <2 x i32> zeroinitializer, i32 0, i32 1)
  %own = extractvalue {{ <4 x i32>, i8 }} %texel, 0
{COUNT}"
        );
        let storing = format!("  store i32 7, ptr addrspace(1) %out, align 4\n{PLAIN}");
        let mut text = String::from(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

declare i32 @air.convert.u.i32.f.f32(float)
declare <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float>)
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(ptr addrspace(1) readonly captures(none), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

"#,
        );
        text += &function("loop_fetch", ", <4 x i32> %own", COUNT);
        text += &function("loop_read", ", ptr addrspace(1) %under", &read);
        text += &function("loop_solid", "", PLAIN);
        text += &function(
            "loop_storing",
            r#", ptr addrspace(1) noundef "air-buffer-no-alias" %out"#,
            &storing,
        );
        text += &function("loop_beside", "", PLAIN);
        text += r#"!air.fragment = !{!0, !1, !2, !3, !4}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @loop_fetch, !7, !9}
!1 = !{ptr @loop_read, !7, !10}
!2 = !{ptr @loop_solid, !7, !11}
!3 = !{ptr @loop_storing, !7, !12}
!4 = !{ptr @loop_beside, !8, !11}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
!7 = !{!13}
!8 = !{!14}
!9 = !{!15, !16, !17}
!10 = !{!15, !16, !18}
!11 = !{!15, !16}
!12 = !{!15, !16, !19}
!13 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint4"}
!14 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"uint4"}
!15 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!16 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"rounds"}
!17 = !{i32 2, !"air.render_target", i32 0, !"air.arg_type_name", !"uint4", !"air.arg_name", !"own"}
!18 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<uint, read>", !"air.arg_name", !"under"}
!19 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
"#;
        Library::from_air(&llvm_assemble_text(&text)).expect("the library")
    }

    /// What `loop_solid` writes.
    const SOLID: [u32; 4] = [9; 4];

    /// What `loop_fetch` and `loop_read` write over `own`: draws in another order leave another
    /// value.
    fn counted(own: [u32; 4]) -> [u32; 4] {
        std::array::from_fn(|k| own[k].wrapping_mul(3).wrapping_add(k as u32 + 1))
    }

    /// What recorded the draw before the one that reads.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Writer {
        /// `drawPrimitives`, which asks all a draw asks.
        Direct,
        /// The same after another of its kind, recorded through what that one left.
        Again,
        /// The same after two that write no colour, its state set between.
        Changed,
        Indexed,
        Indirect,
        /// The execution of an indirect command buffer.
        Commands,
        Mesh,
        /// Through the second of two viewports, the first's scissor holding one pixel of it.
        SecondViewport,
        /// One that writes memory too.
        Storing,
        /// One that writes colour 1 alone, and no pixel of what is read.
        OtherColor,
        /// One that reads colour 0 by a colour read itself.
        Fetching,
        /// One whose points Metal does not rasterize, which renders nothing.
        Hidden,
    }

    impl Writer {
        const ALL: [Writer; 12] = [
            Writer::Direct,
            Writer::Again,
            Writer::Changed,
            Writer::Indexed,
            Writer::Indirect,
            Writer::Commands,
            Writer::Mesh,
            Writer::SecondViewport,
            Writer::Storing,
            Writer::OtherColor,
            Writer::Fetching,
            Writer::Hidden,
        ];
    }

    /// The states of the draws; none for a mesh draw on a device that has none.
    struct States {
        fetch: RenderPipelineState,
        read: RenderPipelineState,
        solid: RenderPipelineState,
        masked: RenderPipelineState,
        storing: RenderPipelineState,
        beside: RenderPipelineState,
        second: RenderPipelineState,
        commands: RenderPipelineState,
        mesh: Option<RenderPipelineState>,
    }

    impl States {
        fn new(name: &str, device: &Device) -> States {
            let fragments = functions();
            let whole = fixture("slow_reads");
            let select = fixture("rt6_viewports");
            let color = || Some(ColorAttachmentDescriptor::new(FORMAT));
            let described = |vertex: (&Library, &str), fragment: &str| {
                let mut d = RenderPipelineDescriptor::new(stage(vertex.0, vertex.1));
                d.fragment = Some(stage(&fragments, fragment));
                (d.color_attachments[0], d.color_attachments[1]) = (color(), color());
                d
            };
            let of = |vertex: (&Library, &str), fragment: &str, inherited: bool| {
                let mut d = described(vertex, fragment);
                d.support_indirect_command_buffers = inherited;
                state(name, device, &d)
            };
            let whole = (&whole, "slow_whole");
            let mut masked = described(whole, "loop_solid");
            for color in masked.color_attachments.iter_mut().flatten() {
                color.write_mask = ColorWriteMask::NONE;
            }
            let mut mesh =
                MeshPipelineDescriptor::new(stage(&fixture("mesh_barrier"), "mesh_barrier_cover"));
            mesh.fragment = Some(stage(&fragments, "loop_solid"));
            (mesh.color_attachments[0], mesh.color_attachments[1]) = (color(), color());
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let mesh = listed.then(|| {
                let made = device
                    .new_mesh_render_pipeline_state(&mesh, crate::tests::no_constexpr_samplers);
                let made = ok(name, made);
                ok(name, made.finish_pipeline());
                made
            });
            States {
                fetch: of(whole, "loop_fetch", false),
                read: of(whole, "loop_read", false),
                solid: of(whole, "loop_solid", false),
                masked: state(name, device, &masked),
                storing: of(whole, "loop_storing", false),
                beside: of(whole, "loop_beside", false),
                second: of((&select, "rt6_select"), "loop_solid", false),
                commands: of(whole, "loop_solid", true),
                mesh,
            }
        }
    }

    /// What the draws read: the loop lengths of a fast and a slow one, a triangle's indices, a
    /// draw's arguments, the depth `rt6_select` takes, a word to write, and the commands of one
    /// draw, where the device takes any.
    struct Resources {
        fast: Buffer,
        slow: Buffer,
        indices: Buffer,
        arguments: Buffer,
        depth: Buffer,
        word: Buffer,
        commands: Option<IndirectCommandBuffer>,
        _held: Buffers,
    }

    impl Resources {
        fn new(name: &str, device: &Device) -> Resources {
            let mut held = Buffers::new(device);
            let mut words = |words: &[u32]| {
                held.of(
                    device,
                    &words
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
            };
            let mut d = IndirectCommandBufferDescriptor::new();
            d.command_types = IndirectCommandType::DRAW;
            d.inherit_pipeline_state = true;
            d.inherit_buffers = true;
            let commands = commands(name, device, &d, 1);
            if let Some(commands) = &commands {
                let command = ok(name, commands.indirect_render_command(0));
                ok(
                    name,
                    command.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                );
            }
            Resources {
                fast: words(&[0]),
                slow: words(&[SLOW]),
                indices: words(&[0, 1, 2]),
                arguments: words(&[3, 1, 0, 0]),
                depth: words(&[0, 0]),
                word: words(&[0]),
                commands,
                _held: held,
            }
        }
    }

    /// The two targets of a pass, colour 0 one shaders read.
    fn targets(name: &str, device: &Device) -> [Texture; 2] {
        ok(name, device.grant_indices(IndexClass::Texture, 4096, 1));
        let mut d = TextureDescriptor::new(TextureType::Type2D, FORMAT, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Shared;
        let color = ok(name, device.new_texture(&d, Some(4096)));
        d.usage = TextureUsage::RENDER_TARGET;
        [color, ok(name, device.new_texture_for_views(&d))]
    }

    fn pass(targets: &[Texture; 2]) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        for (c, texture) in d.color_attachments.iter_mut().zip(targets) {
            c.texture = Some(texture.clone());
            c.load_action = LoadAction::Clear;
            c.clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
            c.store_action = StoreAction::Store;
        }
        d
    }

    fn scissor([x, y]: Rect) -> ScissorRect {
        ScissorRect {
            x: x[0].into(),
            y: y[0].into(),
            width: (x[1] - x[0]).into(),
            height: (y[1] - y[0]).into(),
        }
    }

    fn whole() -> Viewport {
        Viewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: SIDE.into(),
            height: SIDE.into(),
            znear: 0.0,
            zfar: 1.0,
        }
    }

    fn triangle(name: &str, e: &mut RenderCommandEncoder) {
        ok(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
    }

    /// Whether `read`, a pixel wider each way, holds a pixel of `drawn`.
    fn near(read: Rect, drawn: Rect) -> bool {
        (0..2).all(|axis| read[axis][0] < drawn[axis][1] + 1 && drawn[axis][0] < read[axis][1] + 1)
    }

    fn pixels([x, y]: Rect) -> impl Iterator<Item = usize> {
        (y[0]..y[1]).flat_map(move |y| (x[0]..x[1]).map(move |x| (y * SIDE + x) as usize))
    }

    fn words(texture: &Texture) -> Vec<[u32; 4]> {
        (texels_of(texture, 0, 0, (SIDE * SIDE * 16) as usize)
            .as_chunks::<4>()
            .0)
            .chunks(4)
            .map(|texel| std::array::from_fn(|at| u32::from_le_bytes(texel[at])))
            .collect()
    }

    /// The barriers inside a rendering, the reads through the loop and the renderings ended between
    /// two reads of the counters.
    fn grew(before: &Metrics, after: &Metrics) -> [u64; 3] {
        [
            after.in_pass_barriers - before.in_pass_barriers,
            after.attachment_loop_reads - before.attachment_loop_reads,
            after.rendering_interrupts - before.rendering_interrupts,
        ]
    }

    /// Whether the test leaves `device` out: one with no feedback loop.
    fn without_the_loop(name: &str, device: &Device) -> bool {
        let without = !device.core().capabilities.feedback_loop;
        if without {
            skipped(name, "no attachment feedback loop");
        }
        without
    }

    /// Records `writer`'s draw, slow, over `at`; false where the device has none.
    fn draw_writer(
        (name, e): (&str, &mut RenderCommandEncoder),
        (states, resources): (&States, &Resources),
        writer: Writer,
        at: Rect,
    ) -> bool {
        let state = match writer {
            Writer::Direct
            | Writer::Again
            | Writer::Indexed
            | Writer::Indirect
            | Writer::Hidden => &states.solid,
            Writer::Commands => &states.commands,
            Writer::Mesh => match &states.mesh {
                Some(mesh) => mesh,
                None => return false,
            },
            Writer::SecondViewport => &states.second,
            Writer::Storing => &states.storing,
            Writer::OtherColor => &states.beside,
            Writer::Fetching => &states.fetch,
            Writer::Changed => &states.masked,
        };
        ok(name, e.set_render_pipeline_state(state));
        ok(name, e.set_fragment_buffer(Some(&resources.slow), 0, 0));
        e.set_scissor_rect(scissor(at));
        match writer {
            Writer::Direct | Writer::Storing | Writer::OtherColor | Writer::Fetching => {
                triangle(name, e);
            }
            Writer::Again => {
                // Two over a corner of it first, after which a draw of the state asks no more.
                let corner = at.map(|[first, _]| [first, first + 1]);
                e.set_scissor_rect(scissor(corner));
                triangle(name, e);
                triangle(name, e);
                e.set_scissor_rect(scissor(at));
                triangle(name, e);
            }
            Writer::Changed => {
                triangle(name, e);
                triangle(name, e);
                ok(name, e.set_render_pipeline_state(&states.solid));
                triangle(name, e);
            }
            Writer::Indexed => {
                let indices = IndexBuffer {
                    buffer: &resources.indices,
                    offset: 0,
                    index_type: IndexType::UInt32,
                };
                let ty = PrimitiveType::Triangle;
                ok(name, e.draw_indexed_primitives(ty, 3, indices, 1, 0, 0));
            }
            Writer::Indirect => ok(
                name,
                e.draw_primitives_indirect(PrimitiveType::Triangle, &resources.arguments, 0),
            ),
            Writer::Commands => match &resources.commands {
                Some(commands) => ok(name, e.execute_commands_in_buffer(commands, 0..1)),
                None => return false,
            },
            Writer::Mesh => {
                // `mesh_barrier_cover`'s triangle, a cell of eight by eight, over the whole target.
                let mut wide = whole();
                (wide.width, wide.height) = (16.0 * wide.width, 16.0 * wide.height);
                (wide.origin_x, wide.origin_y) = (-14.5 * f64::from(SIDE), -14.5 * f64::from(SIDE));
                ok(name, e.set_viewport(wide));
                ok(name, e.draw_mesh_threadgroups([1; 3], [1; 3], [1; 3]));
                ok(name, e.set_viewport(whole()));
            }
            Writer::SecondViewport => {
                let corner = at.map(|[first, _]| [first, first + 1]);
                ok(name, e.set_viewports(&[whole(), whole()]));
                ok(name, e.set_scissor_rects(&[scissor(corner), scissor(at)]));
                ok(name, e.set_vertex_buffer(Some(&resources.depth), 0, 0));
                let ty = PrimitiveType::Triangle;
                ok(name, e.draw_primitives(ty, 0, 3, 1, 1));
                ok(name, e.set_viewport(whole()));
            }
            Writer::Hidden => ok(name, e.draw_primitives(PrimitiveType::Point, 0, 3, 1, 0)),
        }
        true
    }

    /// Where each writer's draw lies in the pass, and the draws that read, and how the two lie.
    const DRAWN: Rect = [[33, 95], [31, 90]];
    const READS: [(Rect, &str); 8] = [
        (DRAWN, "the same"),
        ([[41, 52], [47, 61]], "inside it"),
        ([[94, 120], [89, 120]], "one pixel shared"),
        ([[95, 120], [31, 90]], "beside it"),
        ([[95, 120], [90, 120]], "at its corner"),
        ([[96, 120], [31, 90]], "a pixel away"),
        ([[33, 95], [0, 30]], "a pixel above"),
        ([[100, 120], [100, 120]], "apart"),
    ];

    /// A draw of every kind renders a rectangle, then one that reads colour 0 at its own pixels, by
    /// a colour read or, a memory barrier before it, through a texture, draws the same rectangle,
    /// one that shares a pixel with it, one beside it, or one apart: it reads what the pass holds
    /// there, and it records one barrier inside the rendering where its rectangle, a pixel wider,
    /// meets the first's, and none elsewhere.
    #[test]
    fn a_read_through_the_loop_waits_on_the_draws_that_rendered_near_it() {
        each_device(|name, _, device| {
            if without_the_loop(name, &device) {
                return;
            }
            // Such a device reads a colour in place, in order with the draws before it.
            let tiled = device.core().capabilities.tile_image_color_read;
            let (states, resources) = (States::new(name, &device), Resources::new(name, &device));
            let targets = targets(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let (mut waited, mut free, mut faults) = (0, 0, Vec::new());
            for writer in Writer::ALL {
                for (read, how) in READS {
                    for fetches in [true, false] {
                        // A draw that writes memory ends the rendering at the memory barrier.
                        if writer == Writer::Storing && !fetches {
                            continue;
                        }
                        let before = device.counters().metrics();
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut e =
                            ok(name, command_buffer.render_command_encoder(&pass(&targets)));
                        ok(name, e.set_fragment_texture(Some(&targets[0]), 0));
                        ok(name, e.set_fragment_buffer(Some(&resources.word), 0, 1));
                        // The pass's first read through the loop, which moves its image.
                        let first = [[0, 4], [0, 4]];
                        ok(name, e.set_render_pipeline_state(&states.read));
                        ok(name, e.set_fragment_buffer(Some(&resources.fast), 0, 0));
                        e.set_scissor_rect(scissor(first));
                        triangle(name, &mut e);
                        let recorder = (name, &mut e);
                        let drew = draw_writer(recorder, (&states, &resources), writer, DRAWN);
                        if !fetches {
                            ok(name, e.memory_barrier());
                        }
                        ok(name, e.set_fragment_buffer(Some(&resources.fast), 0, 0));
                        let reader = if fetches { &states.fetch } else { &states.read };
                        ok(name, e.set_render_pipeline_state(reader));
                        e.set_scissor_rect(scissor(read));
                        triangle(name, &mut e);
                        e.end_encoding();
                        let again = command_buffer.draws_again_for_test();
                        ran(name, &command_buffer);
                        if !drew {
                            continue;
                        }
                        let case = format!("{writer:?}, {how}, fetches {fetches}");
                        if let Writer::Again | Writer::Changed = writer {
                            assert_eq!(again, 2, "{name}: {case}: draws through the last one's");
                        }
                        let mut want = vec![[0; 4]; (SIDE * SIDE) as usize];
                        pixels(first).for_each(|at| want[at] = counted([0; 4]));
                        pixels(DRAWN).for_each(|at| match writer {
                            Writer::OtherColor | Writer::Hidden => {}
                            Writer::Fetching => want[at] = counted(want[at]),
                            _ => want[at] = SOLID,
                        });
                        pixels(read).for_each(|at| want[at] = counted(want[at]));
                        let got = words(&targets[0]);
                        let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                        let waits = near(read, DRAWN) && writer != Writer::Hidden;
                        let owes = u64::from(waits && !(fetches && tiled));
                        let looped = [!tiled && writer == Writer::Fetching, !tiled || !fetches];
                        let reads = 1 + looped.map(u64::from).iter().sum::<u64>();
                        let after = device.counters().metrics();
                        let [barriers, loop_reads, ended] = grew(&before, &after);
                        // The move of the image ends the rendering, and so may a mesh draw or an
                        // indirect command buffer's execution, before it draws.
                        let most = match writer {
                            Writer::Mesh | Writer::Commands => 2,
                            _ => 1,
                        };
                        let ends = (1..=most).contains(&ended);
                        if (wrong, barriers, loop_reads, ends) != (0, owes, reads, true) {
                            faults.push(format!(
                                "{case}: {wrong} texels wrong, {barriers} barriers for {owes}, \
                                 {loop_reads} reads through the loop for {reads}, {ended} \
                                 renderings ended"
                            ));
                        }
                        *(if owes == 1 { &mut waited } else { &mut free }) += 1;
                    }
                }
            }
            println!(
                "loop_regions: {name}: {waited} reads waited on a barrier, {free} on none; tile \
                 image {tiled}"
            );
            assert!(faults.is_empty(), "{name}: {}", faults.join("\n"));
        });
    }

    /// Passes of pseudo-random draws, over rectangles of any place and size: some write a colour,
    /// some read it, by a colour read or through a texture after a memory barrier. Each pixel holds
    /// what the draws leave in order. The barriers inside the rendering are at least those that
    /// keep every rectangle apart, the fewest that order each read after the draws near it, and at
    /// most one a read that Metal orders after a draw, and over all the passes fewer.
    #[test]
    fn random_reads_through_the_loop_wait_on_no_less_than_they_need() {
        const PASSES: u32 = 48;
        const DRAWS: u32 = 40;
        each_device(|name, _, device| {
            if without_the_loop(name, &device) {
                return;
            }
            let tiled = device.core().capabilities.tile_image_color_read;
            let (states, resources) = (States::new(name, &device), Resources::new(name, &device));
            let targets = targets(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut random = Random(0x9e37_79b9_7f4a_7c15);
            let (mut total, mut every, mut fewest) = (0, 0, 0);
            for round in 0..PASSES {
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(name, command_buffer.render_command_encoder(&pass(&targets)));
                ok(name, e.set_fragment_texture(Some(&targets[0]), 0));
                let mut want = vec![[0; 4]; (SIDE * SIDE) as usize];
                // Where the draws rendered since the last barrier of the fewest, and the barriers
                // of the fewest and of one a read.
                let mut drawn: Vec<Rect> = Vec::new();
                let (mut needed, mut each) = (0u64, 0u64);
                // Small ones in most passes, which share few pixels, and large ones in the others.
                let most = [12, 24, 80][round as usize % 3];
                for draw in 0..DRAWS {
                    let mut span = || {
                        let first = random.below(u64::from(SIDE)) as u32;
                        [first, (first + 1 + random.below(most) as u32).min(SIDE)]
                    };
                    let at = [span(), span()];
                    // The first reads through the texture, which moves the image.
                    let kind = if draw == 0 { 2 } else { random.below(5) };
                    let slow = random.below(4) == 0;
                    let rounds = if slow {
                        &resources.slow
                    } else {
                        &resources.fast
                    };
                    if kind == 2 && draw != 0 {
                        ok(name, e.memory_barrier());
                    }
                    ok(name, e.set_fragment_buffer(Some(rounds), 0, 0));
                    let state = match kind {
                        1 => &states.fetch,
                        2 => &states.read,
                        _ => &states.solid,
                    };
                    ok(name, e.set_render_pipeline_state(state));
                    e.set_scissor_rect(scissor(at));
                    triangle(name, &mut e);
                    if draw != 0 && (kind == 2 || kind == 1 && !tiled) {
                        each += 1;
                        if drawn.iter().any(|&drawn| near(at, drawn)) {
                            needed += 1;
                            drawn.clear();
                        }
                    }
                    drawn.push(at);
                    pixels(at).for_each(|at| {
                        want[at] = match kind {
                            1 | 2 => counted(want[at]),
                            _ => SOLID,
                        }
                    });
                }
                e.end_encoding();
                ran(name, &command_buffer);
                let got = words(&targets[0]);
                let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                assert_eq!(wrong, 0, "{name}: pass {round}: texels wrong");
                let [barriers, _, ended] = grew(&before, &device.counters().metrics());
                assert_eq!(ended, 1, "{name}: pass {round}: the move alone ends it");
                assert!(
                    (needed..=each).contains(&barriers),
                    "{name}: pass {round}: {barriers} barriers, {needed} needed, {each} reads"
                );
                (total, every, fewest) = (total + barriers, every + each, fewest + needed);
            }
            println!(
                "loop_regions: {name}: {PASSES} passes: {total} barriers, {fewest} the fewest, \
                 {every} at one a read"
            );
            assert!(total < every, "{name}: {total} barriers for {every} reads");
        });
    }

    /// A read that leaves its barrier owed may have a later one record it, which one barrier for
    /// each read that owes one would have spared. So the barriers are counted at every read of
    /// pseudo-random passes, whose memory barriers stand apart from their reads: a pass never holds
    /// more of them than with one at each read that owed one by then, though some read records one
    /// that owed none, and over all the passes it holds fewer. A texture's read comes only where no
    /// draw since the last memory barrier rendered near it, so Metal orders all it reads.
    #[test]
    fn at_no_read_has_a_pass_recorded_more_barriers_than_one_for_each_that_owed_one() {
        const PASSES: u32 = 48;
        const DRAWS: u32 = 60;
        each_device(|name, _, device| {
            if without_the_loop(name, &device) {
                return;
            }
            let tiled = device.core().capabilities.tile_image_color_read;
            let (states, resources) = (States::new(name, &device), Resources::new(name, &device));
            let targets = targets(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut random = Random(0x2545_f491_4f6c_dd1d);
            let (mut total, mut every, mut moved) = (0, 0, 0);
            for round in 0..PASSES {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(name, command_buffer.render_command_encoder(&pass(&targets)));
                ok(name, e.set_fragment_texture(Some(&targets[0]), 0));
                ok(name, e.set_fragment_buffer(Some(&resources.fast), 0, 0));
                let mut want = vec![[0; 4]; (SIDE * SIDE) as usize];
                // Where the draws since the last memory barrier rendered; whether a read owes a
                // barrier; and the barriers of one at each read that owes one.
                let mut since: Vec<Rect> = Vec::new();
                let (mut owed, mut each, mut held) = (false, 0u64, 0u64);
                for draw in 0..DRAWS {
                    let mut span = || {
                        let first = random.below(u64::from(SIDE)) as u32;
                        [first, (first + 1 + random.below(24) as u32).min(SIDE)]
                    };
                    let at = [span(), span()];
                    let ordered = !since.iter().any(|&drawn| near(at, drawn));
                    // The first reads through the texture, which moves the image.
                    let kind = if draw == 0 { 2 } else { random.below(4) };
                    if kind == 3 {
                        ok(name, e.memory_barrier());
                        since.clear();
                        owed = true;
                    }
                    let state = match kind {
                        1 => &states.fetch,
                        2 if ordered => &states.read,
                        _ => &states.solid,
                    };
                    ok(name, e.set_render_pipeline_state(state));
                    e.set_scissor_rect(scissor(at));
                    triangle(name, &mut e);
                    let reads = kind == 1 || kind == 2 && ordered;
                    if draw != 0 && reads && !(kind == 1 && tiled) {
                        let owes = std::mem::take(&mut owed) || kind == 1;
                        each += u64::from(owes);
                        let barriers = e.in_pass_barriers_for_test();
                        assert!(
                            barriers <= each,
                            "{name}: pass {round}, draw {draw}: {barriers} barriers, {each} for \
                             each read that owed one"
                        );
                        moved += u64::from(barriers > held && !owes);
                        held = barriers;
                    }
                    since.push(at);
                    pixels(at).for_each(|at| {
                        want[at] = if reads { counted(want[at]) } else { SOLID };
                    });
                }
                e.end_encoding();
                ran(name, &command_buffer);
                let got = words(&targets[0]);
                let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                assert_eq!(wrong, 0, "{name}: pass {round}: texels wrong");
                (total, every) = (total + held, every + each);
            }
            println!(
                "loop_regions: {name}: {PASSES} passes: {total} barriers, {every} at one a read \
                 that owed one; {moved} at a read that owed none"
            );
            assert!(total < every, "{name}: {total} barriers for {every}");
            assert!(
                tiled || moved > 0,
                "{name}: no read recorded another's barrier"
            );
        });
    }

    /// Past eight rectangles the one that bounds them stands for them: a draw near none of them but
    /// inside it waits, once, as the barrier it waits on orders all of them.
    #[test]
    fn a_ninth_rectangle_leaves_the_bounds_of_them_all() {
        each_device(|name, _, device| {
            if without_the_loop(name, &device) {
                return;
            }
            let (states, resources) = (States::new(name, &device), Resources::new(name, &device));
            let targets = targets(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let cell = |x: u32, y: u32| [[x * 8, x * 8 + 4], [y * 8, y * 8 + 4]];
            // The rectangles drawn along two sides of a square after the first draw's, the reads
            // inside it and near none of them, each a rectangle too, and the pass's barriers.
            for (sides, reads, want) in [(6, 2, 0), (8, 1, 1), (8, 2, 1)] {
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut e = ok(name, command_buffer.render_command_encoder(&pass(&targets)));
                ok(name, e.set_fragment_texture(Some(&targets[0]), 0));
                ok(name, e.set_fragment_buffer(Some(&resources.fast), 0, 0));
                let mut draw = |state, at| {
                    ok(name, e.set_render_pipeline_state(state));
                    e.set_scissor_rect(scissor(at));
                    triangle(name, &mut e);
                };
                draw(&states.read, cell(0, 0));
                for at in 0..sides {
                    let far = 1 + at / 2;
                    let place = match at % 2 {
                        0 => cell(far, 0),
                        _ => cell(0, far),
                    };
                    draw(&states.solid, place);
                }
                for at in 2..2 + reads {
                    draw(&states.fetch, cell(at, at));
                }
                e.end_encoding();
                ran(name, &command_buffer);
                let [barriers, ..] = grew(&before, &device.counters().metrics());
                let want = match device.core().capabilities.tile_image_color_read {
                    true => 0,
                    false => want,
                };
                assert_eq!(barriers, want, "{name}: {sides} sides, {reads} reads");
            }
        });
    }
}
