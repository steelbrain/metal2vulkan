//! The vertex a primitive's flat inputs are read from
//! (`RenderCommandEncoder::set_provoking_vertex_mode`, Apple's `setProvokingVertexMode:`), under a
//! device cfg, on every device of the cfg's kind, with `VK_EXT_provoking_vertex` where the device
//! has it and on a view of it without. The device answers the mode exactly where device creation
//! enabled the extension; elsewhere the last vertex is refused, `DrawKind::ProvokingVertex`, and
//! the encoder's draws read the first.
//!
//! - Lists, strips, strips with a restart, indexed draws with a base vertex, instances and indirect
//!   draws, of triangles and lines (engine `primitive_ids`), read each primitive's flat vertex ID
//!   from its first vertex, or its last, and the same primitive and instance under both.
//! - Each draw of an encoder reads by the mode set before it, whether its state was set before the
//!   mode or after, and the next encoder starts at the first vertex.
//! - The mode holds across an interruption of the pass, a barrier that ends its rendering and begins
//!   it again.
//! - `[[barycentric_coord]]` weighs a strip's odd triangle's vertices in Metal's order under each
//!   mode, with a flat input and without (engine `rt6_provoking`).
//! - A mesh function's triangles and lines, by their indices (engine `rt6_provoking_mesh`), and a
//!   triangle's edges in fill mode `Lines`, follow the mode.
//! - The commands of an indirect command buffer read the first vertex under both modes, by generated
//!   commands and as multi-draws over their records.
//! - Of a content's pipelines, one that reads no flat input and no weights, and one of points,
//!   is the same under both modes; another is made for the last vertex once, by its first draw.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::render::Raster;
    use crate::tests::command::on_device::{each_device, each_device_and_without, ran, Without};
    use crate::tests::draw::on_device::{
        fixture, floats, pass_of, stage, state, texels_of, Buffers,
    };
    use crate::tests::indirect::on_device::{each_form, ok};
    use crate::tests::skips::skipped;
    use crate::{
        Buffer, ClearColor, ColorAttachmentDescriptor, Device, DrawKind, Error, Gap, IndexBuffer,
        IndexType, IndirectCommandBufferDescriptor, IndirectCommandType, IndirectCommandsKind,
        LoadAction, MeshPipelineDescriptor, PixelFormat, PrimitiveType, ProvokingVertexMode,
        RenderCommandEncoder, RenderPassDescriptor, RenderPipelineDescriptor, RenderPipelineState,
        StorageMode, StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
        TriangleFillMode,
    };
    use ash::vk;
    use ProvokingVertexMode::{FirstVertex, LastVertex};

    /// The side of the target.
    const SIDE: u32 = 32;
    /// The rows an instance lies below the one before it.
    const INSTANCE_ROWS: f32 = 16.0;
    /// Vertices by their place in pixels, y down: a zigzag whose triangles tile a band, then the
    /// ends of lines along a row of pixel centres.
    const POINTS: [[f32; 2]; 10] = [
        [2.0, 12.0],
        [6.0, 4.0],
        [10.0, 12.0],
        [14.0, 4.0],
        [18.0, 12.0],
        [22.0, 4.0],
        [2.0, 14.5],
        [10.0, 14.5],
        [14.0, 14.5],
        [28.0, 14.5],
    ];

    /// The words of a buffer.
    fn words(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// A target of `format` with no index of its own.
    fn target(name: &str, device: &Device, format: PixelFormat) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Shared;
        ok(name, device.new_texture_for_views(&d))
    }

    /// A pass over `color` cleared to zeros, its alpha too, which every fragment here writes 1.
    fn cleared(color: &Texture) -> RenderPassDescriptor {
        let mut into = pass_of(color, LoadAction::Clear);
        into.color_attachments[0].clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
        into
    }

    /// The words of the texel of `target`, four words each, at pixel `[x, y]`.
    fn texel(target: &Texture, [x, y]: [u32; 2]) -> [u32; 4] {
        let bytes = texels_of(target, 0, 0, (SIDE * SIDE * 16) as usize);
        let at = ((y * SIDE + x) * 16) as usize;
        let words = bytes[at..at + 16].as_chunks::<4>().0;
        std::array::from_fn(|lane| u32::from_le_bytes(words[lane]))
    }

    /// Whether `device` takes the last vertex, by its answer, its capability and the extension it
    /// enabled, which agree; where it does not, an encoder refuses the mode.
    fn takes_last(name: &str, device: &Device) -> bool {
        let takes = device.supports_provoking_vertex_mode();
        assert_eq!(takes, device.core().capabilities.provoking_vertex_last);
        let enabled = (device.extensions().iter())
            .any(|extension| extension.as_c_str() == ash::ext::provoking_vertex::NAME);
        assert_eq!(takes, enabled, "{name}: the extension");
        takes
    }

    /// Sets `mode` where `takes`, or holds that the device refuses it.
    fn set(name: &str, e: &mut RenderCommandEncoder, mode: ProvokingVertexMode, takes: bool) {
        match e.set_provoking_vertex_mode(mode) {
            Ok(()) => assert!(takes || mode == FirstVertex, "{name}: {mode:?} taken"),
            Err(Error::Unsupported(Gap::Draw {
                kind: DrawKind::ProvokingVertex,
            })) => assert!(!takes && mode == LastVertex, "{name}: {mode:?} refused"),
            Err(error) => panic!("{name}: {mode:?}: {error}"),
        }
    }

    /// The state that writes each primitive's ID, flat vertex ID and instance.
    fn ids(name: &str, device: &Device, commands: bool) -> RenderPipelineState {
        let library = fixture("primitive_ids");
        let mut d = RenderPipelineDescriptor::new(stage(&library, "pi_place"));
        d.fragment = Some(stage(&library, "pi_ids"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        d.support_indirect_command_buffers = commands;
        state(name, device, &d)
    }

    /// The state, the vertices and the frame `pi_place` reads.
    struct Rig {
        state: RenderPipelineState,
        buffers: Buffers,
        points: Buffer,
        frame: Buffer,
    }

    impl Rig {
        fn new(name: &str, device: &Device, commands: bool) -> Rig {
            let mut buffers = Buffers::new(device);
            let points = buffers.of(device, &floats(POINTS.as_flattened()));
            let frame = [SIDE as f32, SIDE as f32, INSTANCE_ROWS, 0.0];
            let frame = buffers.of(device, &floats(&frame));
            Rig {
                state: ids(name, device, commands),
                buffers,
                points,
                frame,
            }
        }

        /// The state and what its vertex function reads, set on `e`.
        fn bind(&self, name: &str, e: &mut RenderCommandEncoder) {
            ok(name, e.set_render_pipeline_state(&self.state));
            ok(name, e.set_vertex_buffer(Some(&self.points), 0, 0));
            ok(name, e.set_vertex_buffer(Some(&self.frame), 0, 1));
        }

        /// The target after one pass that `body` records.
        fn drawn(
            &self,
            name: &str,
            device: &Device,
            body: impl FnOnce(&mut RenderCommandEncoder),
        ) -> Texture {
            let color = target(name, device, PixelFormat::RGBA32Uint);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let into = cleared(&color);
            let mut e = ok(name, command_buffer.render_command_encoder(&into));
            self.bind(name, &mut e);
            body(&mut e);
            e.end_encoding();
            ran(name, &command_buffer);
            color
        }
    }

    /// The pixel at the middle of the primitive of `vertices` in `instance`.
    fn middle(vertices: &[u32], instance: u32) -> [u32; 2] {
        let of = |axis: usize| {
            let sum: f32 = (vertices.iter())
                .map(|&vertex| POINTS[vertex as usize][axis])
                .sum();
            sum / vertices.len() as f32
        };
        [
            of(0) as u32,
            (of(1) + INSTANCE_ROWS * instance as f32) as u32,
        ]
    }

    /// Records one draw of the rig's vertices.
    type Draw<'a> = Box<dyn Fn(&mut RenderCommandEncoder) -> Result<(), Error> + 'a>;
    /// A draw, and its primitives: each one's vertices in the order Metal gives them to it under
    /// the first vertex, its last vertex last whatever the winding, and its instance.
    type Shape<'a> = (&'static str, Draw<'a>, Vec<(Vec<u32>, u32)>);

    #[test]
    fn every_device_reads_flat_inputs_from_the_vertex_the_mode_names() {
        use PrimitiveType as P;
        each_device_and_without(Without::ProvokingVertex, |name, _, device| {
            let takes = takes_last(name, &device);
            let mut rig = Rig::new(name, &device, false);
            let restarted: Vec<u8> = [0u16, 1, 2, 3, 0xffff, 3, 4, 5]
                .iter()
                .flat_map(|index| index.to_le_bytes())
                .collect();
            let restarted = rig.buffers.of(&device, &restarted);
            let listed = rig.buffers.of(&device, &words(&[2, 0, 1, 2, 4, 3]));
            // A plain draw's four arguments, then an indexed one's five.
            let arguments = words(&[6, 1, 0, 0, 0, 0, 0, 0, 6, 1, 0, 1, 0]);
            let arguments = rig.buffers.of(&device, &arguments);
            let restarted = IndexBuffer {
                buffer: &restarted,
                offset: 0,
                index_type: IndexType::UInt16,
            };
            let listed = IndexBuffer {
                buffer: &listed,
                offset: 0,
                index_type: IndexType::UInt32,
            };
            let arguments = &arguments;
            let one = |primitives: &[&[u32]]| -> Vec<(Vec<u32>, u32)> {
                primitives.iter().map(|&p| (p.to_vec(), 0)).collect()
            };
            let strip: [&[u32]; 4] = [&[0, 1, 2], &[1, 2, 3], &[2, 3, 4], &[3, 4, 5]];
            let shapes: Vec<Shape<'_>> = vec![
                (
                    "a list",
                    Box::new(|e| e.draw_primitives(P::Triangle, 0, 6, 1, 0)),
                    one(&[&[0, 1, 2], &[3, 4, 5]]),
                ),
                (
                    "a strip",
                    Box::new(|e| e.draw_primitives(P::TriangleStrip, 0, 6, 1, 0)),
                    one(&strip),
                ),
                (
                    "a strip from vertex 1",
                    Box::new(|e| e.draw_primitives(P::TriangleStrip, 1, 5, 1, 0)),
                    one(&strip[1..]),
                ),
                (
                    "a strip restarted",
                    Box::new(|e| {
                        e.draw_indexed_primitives(P::TriangleStrip, 8, restarted, 1, 0, 0)
                    }),
                    one(&[&[0, 1, 2], &[1, 2, 3], &[3, 4, 5]]),
                ),
                (
                    "an indexed list at base vertex 1",
                    Box::new(|e| e.draw_indexed_primitives(P::Triangle, 6, listed, 1, 1, 0)),
                    one(&[&[3, 1, 2], &[3, 5, 4]]),
                ),
                (
                    "two instances of a strip",
                    Box::new(|e| e.draw_primitives(P::TriangleStrip, 0, 6, 2, 0)),
                    (0..2)
                        .flat_map(|instance| strip.map(|p| (p.to_vec(), instance)))
                        .collect(),
                ),
                (
                    "an indirect strip",
                    Box::new(|e| e.draw_primitives_indirect(P::TriangleStrip, arguments, 0)),
                    one(&strip),
                ),
                (
                    "an indexed indirect list",
                    Box::new(|e| {
                        e.draw_indexed_primitives_indirect(P::Triangle, listed, arguments, 32)
                    }),
                    one(&[&[3, 1, 2], &[3, 5, 4]]),
                ),
                (
                    "a list of lines",
                    Box::new(|e| e.draw_primitives(P::Line, 6, 4, 1, 0)),
                    one(&[&[6, 7], &[8, 9]]),
                ),
                (
                    "a strip of lines",
                    Box::new(|e| e.draw_primitives(P::LineStrip, 6, 4, 1, 0)),
                    one(&[&[6, 7], &[7, 8], &[8, 9]]),
                ),
            ];
            for (shape, draw, primitives) in &shapes {
                let [first, last] = [FirstVertex, LastVertex].map(|mode| {
                    rig.drawn(name, &device, |e| {
                        set(name, e, mode, takes);
                        ok(name, draw(e));
                    })
                });
                let mut read = Vec::new();
                for (vertices, instance) in primitives {
                    let at = middle(vertices, *instance);
                    let [by_first, by_last] = [&first, &last].map(|t| texel(t, at));
                    let ends = [vertices[0], vertices[vertices.len() - 1]];
                    let wanted = [ends[0], ends[usize::from(takes)]];
                    let case = format!("{name}: {shape}: {vertices:?} of instance {instance}");
                    assert_eq!([by_first[1], by_last[1]], wanted, "{case}: at {at:?}");
                    assert_eq!([by_first[2], by_first[3]], [*instance, 1], "{case}");
                    assert_eq!(
                        [by_first[0], by_first[2], by_first[3]],
                        [by_last[0], by_last[2], by_last[3]],
                        "{case}: the primitive and instance under both modes"
                    );
                    read.push([by_first[1], by_last[1]]);
                }
                println!("provoking_vertex: {name}: {shape}: first, last: {read:?}");
            }
        });
    }

    #[test]
    fn every_draw_reads_by_the_mode_set_before_it_and_each_encoder_starts_at_the_first() {
        each_device_and_without(Without::ProvokingVertex, |name, _, device| {
            let takes = takes_last(name, &device);
            let rig = Rig::new(name, &device, false);
            let color = target(name, &device, PixelFormat::RGBA32Uint);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let draw = |e: &mut RenderCommandEncoder, first| {
                let drawn = e.draw_primitives(PrimitiveType::Triangle, first, 3, 1, 0);
                ok(name, drawn);
            };
            let into = cleared(&color);
            let mut e = ok(name, command_buffer.render_command_encoder(&into));
            // The mode set before the state, then changed between draws of it.
            set(name, &mut e, LastVertex, takes);
            rig.bind(name, &mut e);
            draw(&mut e, 0);
            set(name, &mut e, FirstVertex, takes);
            draw(&mut e, 1);
            set(name, &mut e, LastVertex, takes);
            set(name, &mut e, LastVertex, takes);
            draw(&mut e, 2);
            e.end_encoding();
            let into = pass_of(&color, LoadAction::Load);
            let mut e = ok(name, command_buffer.render_command_encoder(&into));
            rig.bind(name, &mut e);
            draw(&mut e, 3);
            e.end_encoding();
            ran(name, &command_buffer);
            let read = [0u32, 1, 2, 3].map(|first| {
                let vertices = [first, first + 1, first + 2];
                texel(&color, middle(&vertices, 0))[1]
            });
            println!("provoking_vertex: {name}: last, first, last, a new encoder: {read:?}");
            let last = if takes { 2 } else { 0 };
            assert_eq!(read, [last, 1, 2 + last, 3], "{name}");
        });
    }

    /// Two draws whose vertex function writes memory, on either side of a barrier that ends the
    /// rendering and begins it again: the mode, set before the first alone, holds for the second.
    #[test]
    fn the_mode_holds_across_an_interruption_of_the_pass() {
        let library = fixture("primitive_ids");
        each_device_and_without(Without::ProvokingVertex, |name, _, device| {
            let takes = takes_last(name, &device);
            let mut rig = Rig::new(name, &device, false);
            let count = rig.buffers.of(&device, &words(&[0]));
            let mut d = RenderPipelineDescriptor::new(stage(&library, "pi_counts"));
            d.fragment = Some(stage(&library, "pi_ids"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            rig.state = state(name, &device, &d);
            let color = target(name, &device, PixelFormat::RGBA32Uint);
            let queue = device.new_command_queue(4).expect("a queue");
            let before = device.counters().metrics().rendering_interrupts;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let into = cleared(&color);
            let mut e = ok(name, command_buffer.render_command_encoder(&into));
            rig.bind(name, &mut e);
            ok(name, e.set_vertex_buffer(Some(&count), 0, 2));
            set(name, &mut e, LastVertex, takes);
            ok(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            ok(name, e.memory_barrier());
            ok(name, e.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            e.end_encoding();
            let interrupts = command_buffer.metrics_for_test().rendering_interrupts - before;
            assert_eq!(interrupts, 1, "{name}: the interruption");
            ran(name, &command_buffer);
            let read = [0u32, 3].map(|first| {
                let vertices = [first, first + 1, first + 2];
                texel(&color, middle(&vertices, 0))[1]
            });
            println!("provoking_vertex: {name}: last, interrupted, not set again: {read:?}");
            assert_eq!(read, if takes { [2, 5] } else { [0, 3] }, "{name}");
        });
    }

    /// Three attachments of `rt6_provoking`'s fragment functions: the weights, the smooth vertex
    /// ID, and the flat one with the primitive's.
    fn three(name: &str, device: &Device) -> ([Texture; 3], RenderPassDescriptor) {
        let formats = [
            PixelFormat::RGBA32Float,
            PixelFormat::RGBA32Float,
            PixelFormat::RGBA32Uint,
        ];
        let targets = formats.map(|format| target(name, device, format));
        let mut into = RenderPassDescriptor::default();
        for (color, texture) in into.color_attachments.iter_mut().zip(&targets) {
            color.texture = Some(texture.clone());
            color.load_action = LoadAction::Clear;
            color.clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
            color.store_action = StoreAction::Store;
        }
        (targets, into)
    }

    #[test]
    fn every_device_weighs_a_strip_s_vertices_in_metal_s_order_under_each_mode() {
        let library = fixture("rt6_provoking");
        each_device_and_without(Without::ProvokingVertex, |name, _, device| {
            let takes = takes_last(name, &device);
            let weighs = (device.extensions().iter()).any(|extension| {
                extension.as_c_str() == ash::khr::fragment_shader_barycentric::NAME
            });
            if !weighs {
                skipped(name, "no fragmentShaderBarycentric");
                return;
            }
            let mut buffers = Buffers::new(&device);
            let half = SIDE as f32 / 2.0;
            let clip: Vec<f32> = (POINTS[..6].iter())
                .flat_map(|[x, y]| [x / half - 1.0, 1.0 - y / half, 0.0, 1.0])
                .collect();
            let positions = buffers.of(&device, &floats(&clip));
            for (vertex, fragment, flat) in [
                ("pv_vertex", "pv_both", true),
                ("pv_vertex_smooth", "pv_weights", false),
            ] {
                let mut d = RenderPipelineDescriptor::new(stage(&library, vertex));
                d.fragment = Some(stage(&library, fragment));
                for (color, format) in d.color_attachments.iter_mut().zip([
                    PixelFormat::RGBA32Float,
                    PixelFormat::RGBA32Float,
                    PixelFormat::RGBA32Uint,
                ]) {
                    *color = Some(ColorAttachmentDescriptor::new(format));
                }
                let state = state(name, &device, &d);
                for mode in [FirstVertex, LastVertex] {
                    let ([weights, smooth, ids], into) = three(name, &device);
                    let queue = device.new_command_queue(4).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut e = ok(name, command_buffer.render_command_encoder(&into));
                    ok(name, e.set_render_pipeline_state(&state));
                    ok(name, e.set_vertex_buffer(Some(&positions), 0, 0));
                    set(name, &mut e, mode, takes);
                    let strip = PrimitiveType::TriangleStrip;
                    ok(name, e.draw_primitives(strip, 0, 6, 1, 0));
                    e.end_encoding();
                    ran(name, &command_buffer);
                    let last = takes && mode == LastVertex;
                    for i in 0..4u32 {
                        let at = middle(&[i, i + 1, i + 2], 0);
                        let weights = texel(&weights, at).map(f32::from_bits);
                        let smooth = f32::from_bits(texel(&smooth, at)[0]);
                        // Metal's orders (an Apple M3 Max): Vulkan's of each mode.
                        let order = match (i % 2, last) {
                            (0, _) => [i, i + 1, i + 2],
                            (_, false) => [i, i + 2, i + 1],
                            (_, true) => [i + 1, i, i + 2],
                        };
                        let weighed: f32 = (order.iter().zip(weights))
                            .map(|(&vertex, weight)| vertex as f32 * weight)
                            .sum();
                        let case = format!("{name}: {fragment}: {mode:?}: triangle {i}");
                        // Each pixel lies off the triangle's centre, so its weights differ, and
                        // the vertices' IDs weighed in another order are another sum.
                        assert!(
                            (weighed - smooth).abs() < 1e-3,
                            "{case}: {weights:?} in the order {order:?} is {weighed}, not {smooth}"
                        );
                        let id = texel(&ids, at);
                        let read = if last { i + 2 } else { i };
                        assert_eq!([id[0], id[1]], [if flat { read } else { 0 }, i], "{case}");
                    }
                    println!("provoking_vertex: {name}: {fragment}: {mode:?}: Metal's order");
                }
            }
        });
    }

    #[test]
    fn a_mesh_function_s_primitives_and_triangles_edges_follow_the_mode() {
        let library = fixture("rt6_provoking_mesh");
        each_device_and_without(Without::ProvokingVertex, |name, _, device| {
            let takes = takes_last(name, &device);
            // The edges of a list's two triangles.
            let profile = device.translator().profile();
            let edges = metal2vulkan::metal::state::polygon_mode(TriangleFillMode::Lines, profile);
            let rig = Rig::new(name, &device, false);
            let modes = [FirstVertex, LastVertex];
            for mode in modes.into_iter().filter(|_| edges.is_ok()) {
                let color = rig.drawn(name, &device, |e| {
                    ok(name, e.set_triangle_fill_mode(TriangleFillMode::Lines));
                    set(name, e, mode, takes);
                    ok(name, e.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
                });
                let read = flat_ids(&color);
                println!("provoking_vertex: {name}: edges: {mode:?}: {read:?}");
                let last = takes && mode == LastVertex;
                assert_eq!(read, if last { [2, 5] } else { [0, 3] }, "{name}: {mode:?}");
            }
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            if !listed {
                skipped(name, "no mesh set");
                return;
            }
            // Each primitive's first index and its last, of the fixture's tables: no index is both.
            let meshes: [(&str, &[u32], &[u32]); 2] = [
                ("pm_triangles", &[0, 5, 8, 10], &[2, 4, 7, 9]),
                ("pm_lines", &[0, 3, 4, 6, 9, 11], &[1, 2, 5, 7, 8, 10]),
            ];
            for (mesh, firsts, lasts) in meshes {
                let mut d = MeshPipelineDescriptor::new(stage(&library, mesh));
                d.fragment = Some(stage(&library, "pm_flat"));
                for (color, format) in d.color_attachments.iter_mut().zip([
                    PixelFormat::RGBA32Float,
                    PixelFormat::RGBA32Float,
                    PixelFormat::RGBA32Uint,
                ]) {
                    *color = Some(ColorAttachmentDescriptor::new(format));
                }
                let state = ok(
                    name,
                    device.new_mesh_render_pipeline_state(&d, crate::tests::no_constexpr_samplers),
                );
                for mode in modes {
                    let ([.., ids], into) = three(name, &device);
                    let queue = device.new_command_queue(4).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut e = ok(name, command_buffer.render_command_encoder(&into));
                    ok(name, e.set_render_pipeline_state(&state));
                    set(name, &mut e, mode, takes);
                    ok(name, e.draw_mesh_threadgroups([1; 3], [1; 3], [12, 1, 1]));
                    e.end_encoding();
                    ran(name, &command_buffer);
                    let read = drawn_words(&ids, 0);
                    println!("provoking_vertex: {name}: {mesh}: {mode:?}: {read:?}");
                    let last = takes && mode == LastVertex;
                    let from = if last { lasts } else { firsts };
                    assert!(read.len() > 1, "{name}: {mesh}: {read:?}");
                    assert!(
                        read.iter().all(|id| from.contains(id)),
                        "{name}: {mesh}: {mode:?}: {read:?} are not of {from:?}"
                    );
                }
            }
        });
    }

    /// Lane `lane` of every drawn texel of `target`, cleared to zeros, whose fourth lane a draw
    /// writes 1, each once, sorted.
    fn drawn_words(target: &Texture, lane: usize) -> Vec<u32> {
        let bytes = texels_of(target, 0, 0, (SIDE * SIDE * 16) as usize);
        let mut words: Vec<u32> = (bytes.as_chunks::<16>().0.iter())
            .map(|texel| texel.as_chunks::<4>().0)
            .filter(|texel| u32::from_le_bytes(texel[3]) != 0)
            .map(|texel| u32::from_le_bytes(texel[lane]))
            .collect();
        words.sort_unstable();
        words.dedup();
        words
    }

    /// The flat vertex IDs `pi_ids` wrote.
    fn flat_ids(target: &Texture) -> Vec<u32> {
        drawn_words(target, 1)
    }

    /// Two commands that inherit the encoder's pipeline state and buffers, a list and a strip.
    fn executes_at_the_first(name: &str, device: &Device) {
        let takes = takes_last(name, device);
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types = IndirectCommandType::DRAW;
        d.inherit_pipeline_state = true;
        d.inherit_buffers = true;
        let commands = match device.new_indirect_command_buffer(&d, 2) {
            Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::Extension,
            })) => {
                skipped(name, "no form of indirect command buffers");
                return;
            }
            made => ok(name, made),
        };
        for (at, kind, first, count) in [
            (0, PrimitiveType::Triangle, 0, 3),
            (1, PrimitiveType::TriangleStrip, 1, 4),
        ] {
            let command = ok(name, commands.indirect_render_command(at));
            ok(name, command.draw_primitives(kind, first, count, 1, 0));
        }
        let rig = Rig::new(name, device, true);
        for mode in [FirstVertex, LastVertex] {
            let color = rig.drawn(name, device, |e| {
                set(name, e, mode, takes);
                ok(name, e.execute_commands_in_buffer(&commands, 0..2));
                // A draw beside them reads by the mode.
                ok(name, e.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            });
            let read = [0u32, 1, 2, 3].map(|first| {
                let vertices = [first, first + 1, first + 2];
                texel(&color, middle(&vertices, 0))[1]
            });
            println!("provoking_vertex: {name}: executed: {mode:?}: {read:?}");
            let beside = if takes && mode == LastVertex { 5 } else { 3 };
            assert_eq!(read, [0, 1, 2, beside], "{name}: {mode:?}");
        }
    }

    #[test]
    fn commands_read_the_first_vertex_under_both_modes() {
        each_form(|name, _, device| executes_at_the_first(name, &device));
    }

    #[test]
    fn only_a_state_the_mode_shows_in_makes_a_pipeline_for_it() {
        use vk::PrimitiveTopology as T;
        let library = fixture("rt6_provoking");
        each_device(|name, _, device| {
            if !takes_last(name, &device) {
                skipped(name, "no VK_EXT_provoking_vertex per pipeline");
                return;
            }
            for (vertex, fragment, shows) in [
                ("pv_vertex_smooth", "pv_smooth", false),
                ("pv_vertex", "pv_flat", true),
            ] {
                let mut d = RenderPipelineDescriptor::new(stage(&library, vertex));
                d.fragment = Some(stage(&library, fragment));
                for (color, format) in d.color_attachments.iter_mut().zip([
                    PixelFormat::RGBA32Float,
                    PixelFormat::RGBA32Float,
                    PixelFormat::RGBA32Uint,
                ]) {
                    *color = Some(ColorAttachmentDescriptor::new(format));
                }
                let state = state(name, &device, &d);
                let compiled = &*state.inner.compiled;
                let calls = |from: usize| lock(&compiled.passes)[from..].to_vec();
                assert!(
                    calls(0).iter().all(|call| !call.last_vertex),
                    "{name}: {fragment}: the state's own pipelines are of the first vertex"
                );
                for class in [
                    T::TRIANGLE_LIST,
                    T::TRIANGLE_STRIP,
                    T::LINE_LIST,
                    T::POINT_LIST,
                ] {
                    let of = |last| {
                        let raster = Raster {
                            last,
                            ..Raster::default()
                        };
                        ok(name, compiled.pipeline(class, raster, false, true))
                    };
                    let first = of(false);
                    let before = lock(&compiled.passes).len();
                    let last = of(true);
                    let made = calls(before);
                    let again = lock(&compiled.passes).len();
                    assert_eq!(of(true), last, "{name}: {fragment}: made once");
                    assert_eq!(lock(&compiled.passes).len(), again, "{name}: {fragment}");
                    let case = format!("{name}: {fragment}: topology {}", class.as_raw());
                    println!(
                        "provoking_vertex: {case}: {} calls for the last",
                        made.len()
                    );
                    if !shows || class == T::POINT_LIST {
                        assert_eq!((last, made.len()), (first, 0), "{case}");
                        continue;
                    }
                    // Of a strip's, the list's of its class.
                    assert_ne!(last, first, "{case}");
                    assert_eq!(made.is_empty(), class == T::TRIANGLE_STRIP, "{case}");
                    let vertex = vk::ShaderStageFlags::VERTEX.as_raw();
                    for call in &made {
                        let front = call.stages & vertex != 0;
                        assert_eq!(call.last_vertex, front, "{case}: {call:?}");
                    }
                    // Of a device with pipeline libraries: a front, no back, and a link.
                    if device.core().capabilities.pipeline_libraries {
                        let fragments = vk::ShaderStageFlags::FRAGMENT.as_raw();
                        assert!(
                            made.iter().all(|call| call.stages & fragments == 0),
                            "{case}: {made:?}"
                        );
                    }
                }
            }
        });
    }
}
