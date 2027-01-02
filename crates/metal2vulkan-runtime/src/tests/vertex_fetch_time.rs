//! The GPU time of draws whose attributes vertex input fetches, beside the same draws on the same
//! device opened so that every vertex function fetches its attributes itself
//! (`DeviceDescription::vertex_buffers_across_bus`), under a device cfg on every device of the cfg's
//! kind, printed and asserting nothing of time.
//!
//! The vertices are of two `float4`, each attribute from a buffer of its own. Every position of a
//! mesh is one point, so no triangle has an area and a draw's vertices are its work. A pass holds
//! 10,000 indexed draws of 46 triangles, 138 vertices, or one draw of a strip of 2,000,000
//! ([`Work`]): the small draws all of one mesh, as a page draws many objects of one kind, each of a
//! mesh of its own, or of one mesh by two pipeline states in turn, which read the same bindings or
//! not. Each with the vertex buffers in Shared memory, in the test's own memory imported
//! (`Device::import_host_memory`), as a guest's is, and in Private memory; the indices are Private.
//!
//! Each pass is a command buffer of its own, timed by its GPU start and end
//! (`CommandBuffer::gpu_start_time`, `CommandBuffer::gpu_end_time`). A round runs nine of each on
//! each of the two devices, all taking turns, and takes each one's median. Unmeasured rounds run
//! first until a second has passed, so a GPU whose clocks rise under load has raised them; then
//! three rounds print the medians, for the small draws a draw's, with its encoding's time.
//!
//! Run it on one device with `--run-ignored only`.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::chroma_pairs::on_device::buffer_of;
    use crate::tests::command::on_device::ran;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::draw::on_device::{fixture, floats, pass, state, target};
    use crate::tests::import::on_device::HostImport;
    use crate::{
        Buffer, ColorAttachmentDescriptor, CommandQueue, Device, DeviceOptions, FunctionDescriptor,
        IndexBuffer, IndexType, MemoryClass, PixelFormat, PrimitiveType, RenderPipelineDescriptor,
        RenderPipelineState, StageSource, Texture, TextureUsage,
    };
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
    use metal2vulkan::metal::{ColorWriteMask, DataType, VertexFormat};
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use std::time::{Duration, Instant};

    /// A small mesh's vertices, three a triangle, and the draws of such in a pass.
    const SMALL: u32 = 138;
    const DRAWS: u32 = 10_000;
    /// The strip's vertices.
    const STRIP: u32 = 2_000_000;
    /// The passes of each kind on each device in a round, and the rounds printed.
    const RUNS: usize = 9;
    const ROUNDS: usize = 3;
    /// How long the unmeasured rounds run: at least one round.
    const WARM: Duration = Duration::from_secs(1);

    /// Where the vertex buffers lie.
    #[derive(Clone, Copy, Debug)]
    enum Place {
        Shared,
        Imported,
        Private,
    }

    /// What a pass draws.
    #[derive(Clone, Copy, Debug)]
    enum Work {
        /// One mesh, over and over.
        OneMesh,
        /// A mesh of its own each.
        OwnMeshes,
        /// One mesh, by two states in turn that differ in what they write alone.
        StatesAlike,
        /// One mesh, by two states in turn, one of which does not read the colours.
        StatesUnlike,
        /// The strip, once.
        Strip,
    }

    impl Work {
        const ALL: [Work; 5] = [
            Work::OneMesh,
            Work::OwnMeshes,
            Work::StatesAlike,
            Work::StatesUnlike,
            Work::Strip,
        ];
    }

    // Each draw of `Work::OwnMeshes` has vertices of its own.
    const _: () = assert!(DRAWS * SMALL <= STRIP);

    /// A state whose vertex function reads a `float4` position from buffer 0 and, for `colours`, a
    /// `float4` colour from buffer 1 that its fragment function reads.
    fn descriptor(colours: bool) -> RenderPipelineDescriptor {
        let library = fixture("fca_vertex_unread_attribute");
        let function = |name| {
            let mut f = FunctionDescriptor::new(library.function(name).expect("the function"));
            f.constants = FunctionConstantValues::defaults().with_index(
                0,
                FunctionConstantValue::new(DataType::Bool, [colours.into()]),
            );
            f.specialized = true;
            StageSource::Function(f)
        };
        let mut d = RenderPipelineDescriptor::new(function("fca_vertex_unread_attribute"));
        d.fragment = Some(function("fca_fragment_unread_attribute"));
        let color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        d.color_attachments[0] = Some(color);
        let mut vertex = VertexDescriptor::new();
        for stream in 0..2 {
            let attribute = VertexAttributeDescriptor::new(VertexFormat::Float4, 0, stream);
            vertex.attributes.insert(stream, attribute);
            let layout = VertexBufferLayoutDescriptor::new(Some(16));
            vertex.layouts.insert(stream, layout);
        }
        d.vertex_descriptor = Some(vertex);
        d
    }

    /// One device in one form, with what its passes draw.
    struct Form {
        device: Device,
        state: RenderPipelineState,
        /// A state that reads what `state` does and writes one channel, and one that reads no
        /// colours.
        alike: RenderPipelineState,
        unlike: RenderPipelineState,
        queue: CommandQueue,
        color: Texture,
        /// The two streams in each [`Place`] the device has.
        streams: Vec<(Place, [Buffer; 2])>,
        imports: Vec<HostImport>,
        indices: Buffer,
    }

    impl Form {
        fn new(name: &str, device: Device, streams: &[Vec<u8>; 2]) -> Form {
            let indices: Vec<u8> = (0..SMALL as u16).flat_map(u16::to_le_bytes).collect();
            let mut imports = Vec::new();
            let mut stream = |place, bytes: &[u8]| {
                let class = match place {
                    Place::Shared => MemoryClass::Shared,
                    Place::Private => MemoryClass::Private,
                    Place::Imported => {
                        let host = HostImport::sized(name, &device, bytes.len() as u64)?;
                        let into = host.pointer.as_ptr();
                        // SAFETY: the memory is as long as the bytes at least, the test's own, and
                        // no command reads it yet.
                        unsafe { (bytes.as_ptr()).copy_to_nonoverlapping(into, bytes.len()) };
                        let buffer = host.buffer.clone();
                        imports.push(host);
                        return Some(buffer);
                    }
                };
                Some(buffer_of(name, &device, class, bytes))
            };
            let streams = [Place::Shared, Place::Imported, Place::Private]
                .into_iter()
                .filter_map(|place| {
                    let [position, colour] = streams;
                    Some((place, [stream(place, position)?, stream(place, colour)?]))
                })
                .collect();
            let mut alike = descriptor(true);
            (alike.color_attachments.iter_mut().flatten())
                .for_each(|color| color.write_mask = ColorWriteMask::RED);
            Form {
                state: state(name, &device, &descriptor(true)),
                alike: state(name, &device, &alike),
                unlike: state(name, &device, &descriptor(false)),
                queue: device.new_command_queue(1).expect("a queue"),
                color: target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                ),
                streams,
                imports,
                indices: buffer_of(name, &device, MemoryClass::Private, &indices),
                device,
            }
        }

        /// Lets the buffers go, and frees the imports' memory once the device released it.
        fn end(self) {
            let Form {
                device,
                streams,
                imports,
                ..
            } = self;
            drop(streams);
            imports.into_iter().for_each(|import| import.end(&device));
        }

        /// The nanoseconds of the GPU, and of the encoding, that a pass of `work` with the vertices
        /// of `streams` takes.
        fn time(&self, name: &str, streams: &[Buffer; 2], work: Work) -> [u64; 2] {
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&self.color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_render_pipeline_state(&self.state)).expect("the state");
            for (at, stream) in (0..).zip(streams) {
                (encoder.set_vertex_buffer(Some(stream), 0, at)).expect("a stream");
            }
            let other = match work {
                Work::StatesAlike => Some(&self.alike),
                Work::StatesUnlike => Some(&self.unlike),
                Work::OneMesh | Work::OwnMeshes | Work::Strip => None,
            };
            let encoding = Instant::now();
            if let Work::Strip = work {
                (encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, STRIP, 1, 0))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            } else {
                for at in 0..DRAWS {
                    if let Some(other) = other {
                        let state = [other, &self.state][at as usize % 2];
                        (encoder.set_render_pipeline_state(state)).expect("a state");
                    }
                    let base = match work {
                        Work::OwnMeshes => (at * SMALL) as i32,
                        _ => 0,
                    };
                    let indices = IndexBuffer {
                        buffer: &self.indices,
                        offset: 0,
                        index_type: IndexType::UInt16,
                    };
                    let triangle = PrimitiveType::Triangle;
                    (encoder.draw_indexed_primitives(triangle, SMALL, indices, 1, base, 0))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                }
            }
            let encoding = encoding.elapsed().as_nanos() as u64;
            encoder.end_encoding();
            ran(name, &command_buffer);
            let gpu =
                (command_buffer.gpu_end_time()).saturating_sub(command_buffer.gpu_start_time());
            [gpu, encoding]
        }
    }

    #[test]
    #[ignore = "prints GPU times; run it on one device with --run-ignored only"]
    fn time_draws_by_what_fetches_their_attributes() {
        // Every position is the target's centre.
        let position = floats(&[0.0, 0.0, 0.5, 1.0]);
        let colours: Vec<f32> = (0..4 * STRIP).map(|at| (at % 251) as f32 / 250.0).collect();
        let streams = [position.repeat(STRIP as usize), floats(&colours)];
        let instance = crate::tests::validation::instance(&[]);
        for (name, physical) in &devices_of_the_cfgs_kind(&instance) {
            let own = |across: fn(_) -> _| {
                let options = DeviceOptions {
                    described: Some(across),
                    ..DeviceOptions::default()
                };
                Device::new(physical, options).unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let forms = [
                own(|mut d| {
                    d.vertex_buffers_across_bus = false;
                    d
                }),
                own(|mut d| {
                    d.vertex_buffers_across_bus = true;
                    d
                }),
            ]
            .map(|device| Form::new(name, device, &streams));
            let fetches = forms
                .each_ref()
                .map(|form| form.state.inner.compiled.draws.bindings.len());
            assert_eq!(
                fetches,
                [2, 0],
                "{name}: the bindings vertex input fetches from"
            );
            let kinds: Vec<_> = (0..forms[0].streams.len())
                .flat_map(|at| Work::ALL.map(|work| (at, work)))
                .collect();
            // Each kind's medians on each device, of the GPU and of the encoding.
            let round = || -> Vec<[[u64; 2]; 2]> {
                let mut times = vec![[(); 2].map(|()| [(); 2].map(|()| Vec::new())); kinds.len()];
                for _ in 0..RUNS {
                    for (&(at, work), times) in kinds.iter().zip(&mut times) {
                        for (form, times) in forms.iter().zip(times) {
                            let took = form.time(name, &form.streams[at].1, work);
                            (times.iter_mut().zip(took)).for_each(|(times, took)| times.push(took));
                        }
                    }
                }
                let median = |mut runs: Vec<u64>| {
                    runs.sort_unstable();
                    runs[RUNS / 2]
                };
                (times.into_iter())
                    .map(|kind| kind.map(|form| form.map(median)))
                    .collect()
            };
            let warming = Instant::now();
            while warming.elapsed() < WARM {
                round();
            }
            for r in 0..ROUNDS {
                for (&(at, work), [input, shader]) in kinds.iter().zip(round()) {
                    let place = forms[0].streams[at].0;
                    let ratio = shader[0] as f64 / input[0].max(1) as f64;
                    let (per, unit) = match work {
                        Work::Strip => (1000, "us"),
                        _ => (u64::from(DRAWS), "ns a draw"),
                    };
                    let [input, shader] = [input, shader].map(|times| times.map(|ns| ns / per));
                    println!(
                        "{name}: round {r}: {work:?}, {place:?}: {} {unit} by vertex input, {} in \
                         the shader, ratio {ratio:.3}; encoding {} and {}",
                        input[0], shader[0], input[1], shader[1]
                    );
                }
            }
            forms.into_iter().for_each(Form::end);
        }
    }
}
