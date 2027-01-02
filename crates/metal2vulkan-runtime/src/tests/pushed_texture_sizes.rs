//! The width and height a function asks of a texture slot, under a device cfg on every device of
//! the cfg's kind: each answers the texture bound there at the draw or the dispatch. The
//! translator reads them from a pushed word (`PushField::TextureSize`), so what these hold is that
//! the runtime states the word at every binding: a texture of three levels; a view of its level
//! 1, whose level 0 is that level; a texture of another size at the slot the last draw read, which
//! changes the slot's binding alone; and nil, of which Metal defines no answer and the runtime
//! states a width and a height of 0 (docs/FORMS.md).
//!
//! - `examples/size_queries`' `size_vertex` and `size_fragment` write texture 0's width, height
//!   and level count as a colour, in steps of 1/255: the four in one encoder, a band of the target
//!   each, by either stage.
//! - The same fragment function in a state made for indirect command buffers: one command that
//!   inherits the encoder's textures, executed once for each of the four, in either form of
//!   executions.
//! - An owned kernel writes them to a buffer: the four in one encoder.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{library, pass, read, stage, state, target, Buffers, SIDE};
    use crate::tests::indirect::on_device::{commands, each_form, kernel, ok};
    use crate::{
        ColorAttachmentDescriptor, Device, DispatchType, IndexClass,
        IndirectCommandBufferDescriptor, IndirectCommandType, Library, PixelFormat, PrimitiveType,
        RenderCommandEncoder, RenderPipelineDescriptor, RenderPipelineState, ScissorRect,
        StorageMode, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble_text};

    /// The first of the three texture indices a test takes.
    const FIRST: u32 = 4096;

    /// What each binding answers: its width, height and level count; nil's level count is not
    /// held.
    const WANT: [[u8; 3]; 4] = [[40, 20, 3], [20, 10, 1], [24, 56, 1], [0, 0, 0]];

    /// The rows of the target each binding's draw covers.
    const BAND: u32 = SIDE / 4;

    /// The owned synthetic kernel: texture 0's width and height, written to buffer 0.
    const KERNEL: &str = r#"; Owned synthetic kernel.
source_filename = "pushed_texture_sizes.metal"

define void @slot_sizes(ptr addrspace(1) %t, ptr addrspace(1) %out) {
  %w = call i32 @air.get_width_texture_2d(ptr addrspace(1) %t, i32 0)
  store i32 %w, ptr addrspace(1) %out, align 4
  %h = call i32 @air.get_height_texture_2d(ptr addrspace(1) %t, i32 0)
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  store i32 %h, ptr addrspace(1) %o, align 4
  ret void
}
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
declare i32 @air.get_height_texture_2d(ptr addrspace(1), i32)
!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @slot_sizes, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// [`WANT`]'s bindings: the texture of three levels, a view of its level 1, one of another
    /// size, and nil.
    fn bindings(name: &str, device: &Device) -> [Option<Texture>; 4] {
        ok(name, device.grant_indices(IndexClass::Texture, FIRST, 3));
        let made = |width: u32, height: u32, levels: u32, index: u32| {
            let format = PixelFormat::RGBA8Unorm;
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, height);
            d.mipmap_level_count = levels;
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            ok(name, device.new_texture(&d, Some(index)))
        };
        let three = made(40, 20, 3, FIRST);
        let view = ok(
            name,
            three.new_texture_view(
                PixelFormat::RGBA8Unorm,
                TextureType::Type2D,
                1..2,
                0..1,
                Some(FIRST + 1),
            ),
        );
        let other = made(24, 56, 1, FIRST + 2);
        [Some(three), Some(view), Some(other), None]
    }

    /// A pass of `state` that draws `record`'s draw once for each of `textures`, bound by `bind`,
    /// over its band of the target; each band's texels, checked against [`WANT`].
    fn bands(
        name: &str,
        what: &str,
        device: &Device,
        state: &RenderPipelineState,
        textures: &[Option<Texture>; 4],
        bind_and_draw: &dyn Fn(&mut RenderCommandEncoder, Option<&Texture>),
    ) {
        let format = PixelFormat::RGBA8Unorm;
        let color = target(device, format, TextureUsage::RENDER_TARGET);
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut e = ok(
            name,
            command_buffer.render_command_encoder(&pass(&color, None)),
        );
        ok(name, e.set_render_pipeline_state(state));
        for (y, texture) in (0..).step_by(BAND as usize).zip(textures) {
            e.set_scissor_rect(ScissorRect {
                x: 0,
                y,
                width: SIDE.into(),
                height: BAND.into(),
            });
            bind_and_draw(&mut e, texture.as_ref());
        }
        e.end_encoding();
        ran(name, &command_buffer);
        let texels = read(&color, 4);
        for (band, (rows, want)) in (texels.chunks((SIDE * BAND * 4) as usize))
            .zip(&WANT)
            .enumerate()
        {
            let held = if textures[band].is_some() { 3 } else { 2 };
            for texel in rows.chunks(4) {
                assert_eq!(
                    texel[..held],
                    want[..held],
                    "{name}: {what}: binding {band}"
                );
                assert_eq!(texel[3], 255, "{name}: {what}: binding {band} was drawn");
            }
        }
    }

    /// `vertex` and `fragment` of `library` into an `RGBA8Unorm` target.
    fn sizes_state(
        name: &str,
        device: &Device,
        library: &Library,
        (vertex, fragment): (&str, &str),
        for_commands: bool,
    ) -> RenderPipelineState {
        let mut d = RenderPipelineDescriptor::new(stage(library, vertex));
        d.fragment = Some(stage(library, fragment));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.support_indirect_command_buffers = for_commands;
        state(name, device, &d)
    }

    #[test]
    fn every_device_answers_each_draw_the_size_of_the_texture_bound_at_it() {
        let library = library(&fixtures_dir().join("examples/size_queries.ll"));
        each_device(|name, _, device| {
            let textures = bindings(name, &device);
            let draw = |e: &mut RenderCommandEncoder| {
                ok(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
            };
            let by_vertex = ("size_vertex", "seen_fragment");
            let by_vertex = sizes_state(name, &device, &library, by_vertex, false);
            bands(
                name,
                "the vertex function",
                &device,
                &by_vertex,
                &textures,
                &|e, texture| {
                    ok(name, e.set_vertex_texture(texture, 0));
                    draw(e);
                },
            );
            let by_fragment = ("corner_vertex", "size_fragment");
            let by_fragment = sizes_state(name, &device, &library, by_fragment, false);
            bands(
                name,
                "the fragment function",
                &device,
                &by_fragment,
                &textures,
                &|e, texture| {
                    ok(name, e.set_fragment_texture(texture, 0));
                    draw(e);
                },
            );
            println!("{name}: four bindings of a slot answered by both stages of a draw");
        });
    }

    #[test]
    fn every_device_answers_an_executed_command_the_size_of_the_texture_bound_at_it() {
        let library = library(&fixtures_dir().join("examples/size_queries.ll"));
        each_form(|name, _, device| {
            let mut d = IndirectCommandBufferDescriptor::new();
            d.command_types = IndirectCommandType::DRAW;
            d.inherit_pipeline_state = true;
            d.inherit_buffers = true;
            let Some(commands) = commands(name, &device, &d, 1) else {
                return;
            };
            let command = ok(name, commands.indirect_render_command(0));
            ok(
                name,
                command.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
            );
            let textures = bindings(name, &device);
            let stages = ("corner_vertex", "size_fragment");
            let state = sizes_state(name, &device, &library, stages, true);
            bands(
                name,
                "an executed command",
                &device,
                &state,
                &textures,
                &|e, texture| {
                    ok(name, e.set_fragment_texture(texture, 0));
                    ok(name, e.execute_commands_in_buffer(&commands, 0..1));
                },
            );
            println!("{name}: four bindings of a slot answered by an executed command");
        });
    }

    #[test]
    fn every_device_answers_each_dispatch_the_size_of_the_texture_bound_at_it() {
        let bitcode = llvm_assemble_text(KERNEL);
        let library = Library::from_air(&bitcode).expect("the library");
        each_device(|name, _, device| {
            let textures = bindings(name, &device);
            let state = kernel(name, &device, &library, "slot_sizes");
            let mut buffers = Buffers::new(&device);
            let out = buffers.of(&device, &[0xA5; 8 * 4]);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut e = ok(
                name,
                command_buffer.compute_command_encoder(DispatchType::Serial),
            );
            ok(name, e.set_compute_pipeline_state(&state));
            for (offset, texture) in (0..).step_by(8).zip(&textures) {
                ok(name, e.set_texture(texture.as_ref(), 0));
                ok(name, e.set_buffer(Some(&out), offset, 0));
                ok(name, e.dispatch_threads([1; 3], [1; 3]));
            }
            e.end_encoding();
            ran(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the dispatches that wrote the buffer completed, and their writes reach the
            // host.
            let got = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 8 * 4) };
            let want: Vec<u8> = (WANT.iter())
                .flat_map(|want| [want[0], want[1]])
                .flat_map(|side| u32::from(side).to_le_bytes())
                .collect();
            assert_eq!(got, &want[..], "{name}: each binding's width and height");
            println!("{name}: four bindings of a slot answered by a kernel");
        });
    }
}
