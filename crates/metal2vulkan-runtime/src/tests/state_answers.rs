//! What a pipeline state answers of Metal's beside its threads, under a device cfg on every device
//! of the cfg's kind. The harness's `block_scan` holds 256 words of static threadgroup memory,
//! 1024 bytes as Metal reports them; `sample_down` holds none. Both answer a thread execution
//! width of 32 and, declaring no imageblock, an imageblock memory length of 0. A compute state
//! answers its descriptor's required threadgroup size, zeros where it set none, as Metal does, and
//! one of more than Metal's 1024 threads is refused by the translator's name, however many. A
//! render state of `R8Unorm` and `R32Float` colors answers Metal's measured sample of 8 bytes (the
//! float at its alignment), and 8 by 8 pixels of one sample 512 bytes. A state answers its
//! descriptor's `supportIndirectCommandBuffers`; a compute state that sets it is the content of one
//! that does not, and dispatches as it does. A render state answers its pipeline's content digest, the
//! translator's of the state's descriptor: one for two states of one content, another for a state
//! of another fragment function. A state answers `allocatedSize` as the bytes of its translated
//! SPIR-V: a compute state its kernel's module, a render state its stages' modules summed, the
//! translator's of its descriptor; never zero, and one size for two states of one content.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran, Arena};
    use crate::tests::compute::on_device::words;
    use crate::tests::draw::on_device::{descriptor, examples, library, state};
    use crate::tests::extended_range::on_device::coded;
    use crate::tests::no_constexpr_samplers;
    use crate::{
        ColorAttachmentDescriptor, ComputePipelineDescriptor, DispatchType, FunctionDescriptor,
        PixelFormat, RenderPipelineState, StageSource,
    };
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::fixtures_dir;

    #[test]
    fn every_device_answers_a_state_s_metal_answers() {
        let workloads = library(&fixtures_dir().join("harness/workloads.ll"));
        let kernel = |function: &str| {
            let function = workloads.function(function).expect("the kernel");
            ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)))
        };
        // `block_scan` runs 256 threads a threadgroup in the harness.
        let mut sized = kernel("block_scan");
        sized.support_indirect_command_buffers = true;
        sized.required_threads_per_threadgroup = Some([256, 1, 1]);
        let kernels = [
            ("block_scan", kernel("block_scan"), 1024, [0; 3]),
            ("sample_down", kernel("sample_down"), 0, [0; 3]),
            ("block_scan at 256", sized, 1024, [256, 1, 1]),
        ];
        let examples = examples();
        let mut drawn = descriptor(&examples, "first_texel_fragment", PixelFormat::R8Unorm);
        drawn.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Float));
        each_device(|name, _, device| {
            for (function, descriptor, length, required) in &kernels {
                let compute = (device
                    .new_compute_pipeline_state(descriptor, no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {function}: {error}"));
                assert_eq!(
                    compute.static_threadgroup_memory_length(),
                    *length,
                    "{name}: {function}"
                );
                assert_eq!(compute.thread_execution_width(), 32, "{name}: {function}");
                assert_eq!(
                    compute.required_threads_per_threadgroup(),
                    *required,
                    "{name}: {function}"
                );
                assert_eq!(
                    compute.support_indirect_command_buffers(),
                    descriptor.support_indirect_command_buffers,
                    "{name}: {function}"
                );
                let imageblock = (compute.imageblock_memory_length_for_dimensions([8, 8, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {function}: {error}"));
                assert_eq!(imageblock, 0, "{name}: {function}");
            }
            let render = state(name, &device, &drawn);
            let sample = (render.imageblock_sample_length())
                .unwrap_or_else(|error| panic!("{name}: the render state: {error}"));
            assert_eq!(sample, 8, "{name}: R8Unorm then R32Float");
            let pixels = (render.imageblock_memory_length_for_dimensions([8, 8, 1]))
                .unwrap_or_else(|error| panic!("{name}: the render state: {error}"));
            assert_eq!(pixels, 512, "{name}: 8 by 8 of one sample");
            assert!(!render.support_indirect_command_buffers(), "{name}");
            println!("{name}: a state's static threadgroup memory, width and imageblock answered");
        });
    }

    /// A compute state of a required size past Metal's 1024 threads is refused, by its threads:
    /// 2,048, and 2^32, which 32 bits count as none.
    #[test]
    fn every_device_refuses_a_required_size_past_metal_s_limit() {
        use metal2vulkan::error::{ComputePipelineProblem, DescriptorError};
        let workloads = library(&fixtures_dir().join("harness/workloads.ll"));
        let function = workloads.function("block_scan").expect("the kernel");
        let mut d = ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            function,
        )));
        each_device(|name, _, device| {
            for (size, count) in [([2048, 1, 1], 2048), ([1 << 16, 1 << 16, 1], 1 << 32)] {
                d.required_threads_per_threadgroup = Some(size);
                match device.new_compute_pipeline_state(&d, no_constexpr_samplers) {
                    Err(crate::Error::Translation {
                        error:
                            metal2vulkan::error::Error::InvalidDescriptor(
                                DescriptorError::ComputePipeline {
                                    problem:
                                        ComputePipelineProblem::RequiredOverLimit {
                                            threads,
                                            limit: 1024,
                                        },
                                },
                            ),
                        ..
                    }) => assert_eq!(threads, count, "{name}: {size:?}"),
                    Err(other) => panic!("{name}: {size:?}: another error: {other:?}"),
                    Ok(_) => panic!("{name}: {size:?}: made"),
                }
            }
        });
    }

    /// A program may set `supportIndirectCommandBuffers` on a state it dispatches itself.
    #[test]
    fn every_device_dispatches_a_state_made_for_indirect_command_buffers() {
        let examples = examples();
        let function = (examples.function("scale_and_offset")).expect("the kernel");
        let mut d = ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            function,
        )));
        each_device(|name, _, device| {
            let mut made = |for_commands| {
                d.support_indirect_command_buffers = for_commands;
                let state = (device.new_compute_pipeline_state(&d, no_constexpr_samplers))
                    .unwrap_or_else(|error| panic!("{name}: {for_commands}: {error}"));
                assert_eq!(state.support_indirect_command_buffers(), for_commands);
                state
            };
            made(false);
            let translations = || device.counters().metrics().translations;
            let plain = translations();
            let state = made(true);
            assert_eq!(translations(), plain, "{name}: one content");
            let mut arena = Arena::new(&device);
            let (zeros, out) = (arena.buffer(), arena.buffer());
            let queue = device.new_command_queue(1).expect("a queue");
            let commands = queue.command_buffer().expect("a command buffer");
            let mut e = (commands.compute_command_encoder(DispatchType::Serial))
                .expect("a compute encoder");
            e.set_compute_pipeline_state(&state).expect("the state");
            e.set_buffer(Some(&zeros), 0, 0).expect("the input");
            e.set_buffer(Some(&out), 0, 1).expect("the output");
            e.set_bytes(&1f32.to_le_bytes(), 2).expect("the scale");
            (e.dispatch_threads([4, 1, 1], [4, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: the dispatch: {error}"));
            e.end_encoding();
            ran(name, &commands);
            let want = [0f32, 1.0, 2.0, 3.0, 0.0].map(f32::to_bits);
            assert_eq!(words(&out)[..5], want, "{name}: its index in each float");
            println!("{name}: a state made for indirect command buffers dispatched");
        });
    }

    #[test]
    fn every_device_s_render_states_answer_their_pipelines_content_digest() {
        let examples = examples();
        let first = descriptor(&examples, "first_texel_fragment", PixelFormat::R8Unorm);
        let colored = descriptor(&examples, "colored_fragment", PixelFormat::R8Unorm);
        each_device(|name, _, device| {
            // The content of a state made while a texture whose codes need the map lives: the
            // translator's default lowering.
            let _coded = coded(name, &device);
            let asked = |state: &RenderPipelineState| {
                (state.content_digest()).unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let made = state(name, &device, &first);
            assert!(!made.digest_taken(), "{name}: none taken before a call");
            let digest = asked(&made);
            let other_state = state(name, &device, &first);
            assert!(other_state.digest_taken(), "{name}: taken for the content");
            let again = asked(&other_state);
            assert_eq!(again, digest, "{name}: two states of one content");
            let translated = (device.translator())
                .compile_render_pipeline(&first, &Budget::standard())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                translated.content_digest(),
                digest,
                "{name}: the translator's"
            );
            let other = asked(&state(name, &device, &colored));
            assert_ne!(other, digest, "{name}: another fragment function");
            println!("{name}: a render state answers its pipeline's content digest");
        });
    }

    #[test]
    fn every_device_s_states_answer_their_translated_spirv_s_bytes_as_allocated_size() {
        let workloads = library(&fixtures_dir().join("harness/workloads.ll"));
        let examples = examples();
        let first = descriptor(&examples, "first_texel_fragment", PixelFormat::R8Unorm);
        each_device(|name, _, device| {
            // `block_scan` observes its threadgroup partition and keeps its plain module;
            // `sample_down` does not, and keeps its partial-threadgroups variant.
            for function in ["block_scan", "sample_down"] {
                let kernel = workloads.function(function).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(kernel),
                ));
                let made = || {
                    (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
                        .unwrap_or_else(|error| panic!("{name}: {function}: {error}"))
                };
                let compute = made();
                let size = compute.allocated_size();
                assert_ne!(size, 0, "{name}: {function}");
                assert_eq!(
                    size,
                    compute.inner.compiled.whole.module_bytes(),
                    "{name}: {function}: the module the state keeps"
                );
                assert_eq!(
                    made().allocated_size(),
                    size,
                    "{name}: {function}: two states of one content"
                );
            }
            // The content of a state made while a texture whose codes need the map lives: the
            // translator's default lowering.
            let _coded = coded(name, &device);
            let render = state(name, &device, &first);
            let size = render.allocated_size();
            assert_ne!(size, 0, "{name}: the render state");
            let translated = (device.translator())
                .compile_render_pipeline(&first, &Budget::standard())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let stages: u64 = (translated.stages.iter())
                .map(|stage| size_of_val(&*stage.spirv) as u64)
                .sum();
            assert_eq!(size, stages, "{name}: the translator's stages");
            assert_eq!(
                state(name, &device, &first).allocated_size(),
                size,
                "{name}: two states of one content"
            );
            println!("{name}: a state answers its translated SPIR-V's bytes as allocatedSize");
        });
    }
}
