//! A draw whose function only asks a texture its own pass renders its size or level count reads no
//! texel of it, so it reads no attachment: it moves no image to the feedback layout, copies
//! nothing into a shadow and is refused nothing, from a vertex function, a fragment function and
//! a mesh draw's object and mesh functions alike, on every device. A query reads no texel (Vulkan's
//! "Query operations do not access any texels in the image", SPIR-V Image Query Instructions), and
//! the translator lists such a slot with no access (`TextureAccess` of no sample, read or write).
//!
//! `examples/size_queries`' `size_vertex` and `size_fragment` ask texture 0's width, height and
//! level count and write them as a colour, in steps of 1/255; `size_object` asks its width and
//! `size_mesh` its height and level count; `corner_vertex` and `seen_fragment` touch no texture.
//! `llvm-as` assembles them; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{library, read, readable, run, state, texels, SIDE};
    use crate::tests::labels::Label;
    use crate::tests::layouts::{feedback_moves, Recording};
    use crate::{
        ColorAttachmentDescriptor, Error, FunctionDescriptor, IndexClass, LoadAction,
        MeshPipelineDescriptor, PixelFormat, PrimitiveType, Region, RenderPassDescriptor,
        RenderPipelineDescriptor, StageSource, StoreAction,
    };
    use metal2vulkan_devtools::fixtures_dir;

    /// A loaded pass over a shader-read `RGBA8Unorm` render target, red before it: a draw whose
    /// vertex function asks the target's sizes, handed the target at its texture 0, writes them
    /// over every pixel; then one whose fragment function asks them, handed the target likewise.
    /// Then, on a device with mesh shading, a second such pass of a mesh draw whose object
    /// function asks its width and whose mesh function asks its height and level count, each
    /// handed the target. After each pass every texel holds the sizes, 8, 8 and 1, on every
    /// device, and the pass moved nothing to the feedback layout, read nothing through the loop,
    /// copied nothing into a shadow and ended no rendering (`Metrics::attachment_loop_reads`, `Metrics::attachment_read_copies`,
    /// `Metrics::attachment_read_copy_bytes`, `Metrics::rendering_interrupts`, and the moves the
    /// device's table records). Each device prints its form and each pass's counts.
    #[test]
    fn every_device_takes_a_size_query_of_its_attachment_as_no_read() {
        let _recording = Recording::start();
        let Some(library) = library(&fixtures_dir().join("examples/size_queries.ll")) else {
            return;
        };
        let function = |name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let render = |vertex: &str, fragment: &str| {
            let mut d = RenderPipelineDescriptor::new(function(vertex));
            d.fragment = Some(function(fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            d
        };
        let by_vertex = render("size_vertex", "seen_fragment");
        let by_fragment = render("corner_vertex", "size_fragment");
        let mut by_mesh = MeshPipelineDescriptor::new(function("size_mesh"));
        by_mesh.object = Some(function("size_object"));
        by_mesh.fragment = Some(function("seen_fragment"));
        by_mesh.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device(Label::SizeQueryReads, |name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            let handle = device.core().device.handle();
            (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let by_vertex = state(name, &device, &by_vertex);
            let by_fragment = state(name, &device, &by_fragment);
            let meshes = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let by_mesh = meshes.then(|| {
                let state = (device
                    .new_mesh_render_pipeline_state(&by_mesh, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: the mesh state: {error}"));
                (state.finish_pipeline())
                    .unwrap_or_else(|error| panic!("{name}: the mesh state finished: {error}"));
                state
            });
            let color = readable(&device, PixelFormat::RGBA8Unorm, 1, 4096);
            let red = texels(|_, _| [1.0, 0.0, 0.0, 1.0]);
            let row = u64::from(SIDE * 4);
            let whole = Region {
                origin: [0; 3],
                size: [SIDE, SIDE, 1],
            };
            let mut d = RenderPassDescriptor::default();
            let c = &mut d.color_attachments[0];
            c.texture = Some(color.clone());
            c.load_action = LoadAction::Load;
            c.store_action = StoreAction::Store;
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let draw = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let sizes = [SIDE as u8, SIDE as u8, 1, 255].repeat((SIDE * SIDE) as usize);
            // One loaded pass over the target, red before it, of `record`'s draws: what it moved,
            // read through the loop, copied and interrupted, once every texel holds the sizes.
            let pass = |what: &str, record: &dyn Fn(&mut crate::RenderCommandEncoder)| {
                (color.replace_region(
                    whole,
                    0,
                    0,
                    crate::HostBytes::from(&red[..]),
                    row,
                    row * u64::from(SIDE),
                ))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
                settled(&device);
                let before = counters.metrics();
                let moves = feedback_moves(handle);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                record(&mut encoder);
                encoder.end_encoding();
                run(name, &command_buffer);
                let after = counters.metrics();
                let grown = |m: fn(&crate::Metrics) -> u64| m(&after) - m(&before);
                let seen = (
                    feedback_moves(handle) - moves,
                    grown(|m| m.attachment_loop_reads),
                    grown(|m| m.attachment_read_copies),
                    grown(|m| m.attachment_read_copy_bytes),
                    grown(|m| m.rendering_interrupts),
                );
                println!(
                    "{name}: the loop {looped}, {what}: feedback moves, loop reads, shadow copies, \
                     their bytes and rendering interrupts {seen:?}"
                );
                assert_eq!(
                    read(&color, 4),
                    sizes,
                    "{name}: {what}: every texel the target's sizes"
                );
                seen
            };
            let none = (0, 0, 0, 0, 0);
            let seen = pass("the vertex and the fragment draw", &|encoder| {
                draw(encoder.set_render_pipeline_state(&by_vertex));
                draw(encoder.set_vertex_texture(Some(&color), 0));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                draw(encoder.set_render_pipeline_state(&by_fragment));
                draw(encoder.set_fragment_texture(Some(&color), 0));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            });
            assert_eq!(
                seen, none,
                "{name}: the vertex and the fragment draw's feedback moves, loop reads, shadow \
                 copies, their bytes and rendering interrupts"
            );
            match &by_mesh {
                Some(by_mesh) => {
                    let seen = pass("the mesh draw", &|encoder| {
                        draw(encoder.set_render_pipeline_state(by_mesh));
                        draw(encoder.set_object_texture(Some(&color), 0));
                        draw(encoder.set_mesh_texture(Some(&color), 0));
                        draw(encoder.draw_mesh_threadgroups([1; 3], [1; 3], [1; 3]));
                    });
                    assert_eq!(
                        seen, none,
                        "{name}: the mesh draw's feedback moves, loop reads, shadow copies, their \
                         bytes and rendering interrupts"
                    );
                }
                None => println!("{name}: no mesh shading, so no mesh draw"),
            }
        });
    }
}
