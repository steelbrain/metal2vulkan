//! A program whose buffers' types have no names, as Apple's OpenGL front end leaves them, under a
//! device cfg on every device of the cfg's kind: the fixture `metadata/open_gl_language.ll` with the
//! names taken out. Its pipelines are asked for their reflection, which states each buffer's size and
//! no type, then made, and what they draw and write is what the module with the names draws and writes.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{dispatched, each_device, ran};
    use crate::tests::draw::on_device::{
        bytes_of, floats, kernel_state, pass, read, stage, state, target, Buffers, SIDE,
    };
    use crate::{
        ColorAttachmentDescriptor, ComputePipelineDescriptor, Device, Error, Library, PixelFormat,
        PrimitiveType, RenderPipelineDescriptor, TextureUsage,
    };
    use metal2vulkan::metal::{DataType, VertexFormat};
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan::reflection::Binding;
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::{fixtures_dir, llvm_assemble_text};

    /// The kernel's threads, in one threadgroup.
    const THREADS: u32 = 8;

    /// The four columns of a matrix that changes nothing, a tint and a scale.
    const UNIFORMS: [[f32; 4]; 6] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [2.0, 0.0, 0.5, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];

    /// The fixture's library, and the one of the same module where no buffer names its type.
    fn libraries() -> [Library; 2] {
        let path = fixtures_dir().join("metadata/open_gl_language.ll");
        let named = std::fs::read_to_string(&path).expect("the fixture");
        let name = "!\"air.arg_type_name\", !\"float4\", ";
        let mut taken = 0;
        let mut unnamed = String::new();
        for line in named.lines() {
            if line.contains("!\"air.buffer\"") {
                taken += line.matches(name).count();
                unnamed += &line.replace(name, "");
            } else {
                unnamed += line;
            }
            unnamed += "\n";
        }
        assert_eq!(taken, 5, "the buffers' names");
        [&named, &unnamed]
            .map(|text| Library::from_air(&llvm_assemble_text(text)).expect("the library"))
    }

    /// The vertex function and the fragment function that discards every other pixel.
    fn drawing(library: &Library) -> RenderPipelineDescriptor {
        let mut d = RenderPipelineDescriptor::new(stage(library, "gl_vertex"));
        d.fragment = Some(stage(library, "gl_cutout"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let mut vertex = VertexDescriptor::new();
        for at in 0..2 {
            let attribute = VertexAttributeDescriptor::new(VertexFormat::Float4, 16 * at, 1);
            vertex.attributes.insert(at, attribute);
        }
        let layout = VertexBufferLayoutDescriptor::new(Some(32));
        vertex.layouts.insert(1, layout);
        d.vertex_descriptor = Some(vertex);
        d
    }

    /// The data type and size of each buffer of `bindings` that is an argument.
    fn buffers(bindings: &[Binding]) -> Vec<(DataType, u64)> {
        (bindings.iter().filter(|b| b.is_argument()))
            .filter_map(|b| b.buffer())
            .map(|b| (b.buffer_data_type(), b.buffer_data_size()))
            .collect()
    }

    /// A triangle over the target, whose colour comes out as opaque red.
    fn drawn(name: &str, device: &Device, d: &RenderPipelineDescriptor) -> Vec<u8> {
        let state = state(name, device, d);
        let mut held = Buffers::new(device);
        let uniforms = held.of(device, &floats(UNIFORMS.as_flattened()));
        let corners = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
        let corners = corners.map(|[x, y]| [x, y, 0.0, 1.0, 0.5, 1.0, 2.0, 1.0]);
        let vertices = held.of(device, &floats(corners.as_flattened()));
        let color = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
        ok(encoder.set_render_pipeline_state(&state));
        ok(encoder.set_vertex_buffer(Some(&uniforms), 0, 0));
        ok(encoder.set_vertex_buffer(Some(&vertices), 0, 1));
        ok(encoder.set_fragment_buffer(Some(&uniforms), 0, 0));
        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        encoder.end_encoding();
        ran(name, &command_buffer);
        read(&color, 4)
    }

    /// What the kernel writes: each thread its neighbour's vector, brought through threadgroup
    /// memory, and the tint.
    fn written(name: &str, device: &Device, library: &Library) -> Vec<u8> {
        let state = kernel_state(device, library, "gl_transform");
        let mut held = Buffers::new(device);
        let uniforms = held.of(device, &floats(UNIFORMS.as_flattened()));
        let given = held.of(device, &floats(vectors().as_flattened()));
        let out = held.of(device, &[0; 16 * THREADS as usize]);
        dispatched(name, device, &state, |encoder| {
            encoder.set_buffer(Some(&uniforms), 0, 0)?;
            encoder.set_buffer(Some(&given), 0, 1)?;
            encoder.set_buffer(Some(&out), 0, 2)?;
            encoder.set_threadgroup_memory_length(16 * THREADS, 0)?;
            encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])
        });
        bytes_of(&out)
    }

    /// The vector each thread reads.
    fn vectors() -> [[f32; 4]; THREADS as usize] {
        std::array::from_fn(|i| {
            let i = i as f32;
            [i, 2.0 * i, 3.0 * i, 1.0]
        })
    }

    #[test]
    fn every_device_draws_a_program_whose_buffers_name_no_type() {
        let [named, unnamed] = libraries();
        let budget = Budget::standard();
        for (library, ty) in [(&named, DataType::Float4), (&unnamed, DataType::None)] {
            let drawing = drawing(library).reflection(&budget).expect("reflection");
            assert_eq!(buffers(drawing.vertex_bindings()), [(ty, 16)]);
            assert_eq!(buffers(drawing.fragment_bindings()), [(ty, 16)]);
            let kernel = ComputePipelineDescriptor::new(stage(library, "gl_transform"));
            let kernel = kernel.reflection(&budget).expect("reflection");
            assert_eq!(buffers(kernel.bindings()), [(ty, 16); 3]);
        }
        let texels: Vec<u8> = (0..SIDE * SIDE)
            .flat_map(|at| match (at % SIDE + at / SIDE) & 1 {
                0 => [255, 0, 0, 255],
                _ => [0, 0, 0, 255],
            })
            .collect();
        let given = vectors();
        let words: Vec<f32> = (0..given.len())
            .flat_map(|i| std::array::from_fn::<f32, 4, _>(|c| given[i ^ 1][c] + UNIFORMS[4][c]))
            .collect();
        each_device(|name, _, device| {
            for (what, library) in [("named", &named), ("unnamed", &unnamed)] {
                let case = format!("{name}: {what}");
                assert_eq!(drawn(&case, &device, &drawing(library)), texels, "{case}");
                assert_eq!(written(&case, &device, library), floats(&words), "{case}");
            }
        });
    }
}
