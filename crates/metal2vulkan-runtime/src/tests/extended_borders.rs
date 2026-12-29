//! The content that maps the border a sampler reads past the edge of an extended-range texture
//! (`Kinds::has_borders`, `LoweringInputs::extended_borders`): which dispatches make it and wait for
//! it, and that they read Metal's border, on every device of the cfg's kind. What each access reads
//! is the conformance suite's (`extended-range-borders-*`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{floats, Buffers};
    use crate::tests::extended_range::on_device::{filled, LANES_TEXEL};
    use crate::{
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, FunctionDescriptor,
        IndexClass, Library, PixelFormat, Resource, ResourceUsage, SamplerDescriptor, SamplerState,
        StageSource, Texture,
    };
    use metal2vulkan::metal::{SamplerAddressMode, SamplerBorderColor};
    use metal2vulkan_devtools::{engine_dir, llvm_assemble};

    /// The accesses a thread of `pph_accesses`' kernels writes, a `float4` each; the second is a
    /// sample.
    const ACCESSES: usize = 10;

    /// What `kernel` samples of `texture` through `sampler` a texel past its first edge, both bound
    /// at slots or, where `handles`, held by an argument buffer, and the contents made at the
    /// encode.
    fn sampled(
        name: &str,
        device: &Device,
        (kernel, handles): (&ComputePipelineState, bool),
        (texture, sampler): (&Texture, &SamplerState),
    ) -> ([f32; 4], u64) {
        let step = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut buffers = Buffers::new(device);
        let at = buffers.of(device, &floats(&[-0.5, -0.5, 0.0, 0.0]));
        let out = buffers.of(device, &[0; 16 * ACCESSES]);
        let made = || device.counters().metrics().translations_at_encode;
        let before = made();
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        step(encoder.set_compute_pipeline_state(kernel));
        if handles {
            let texture_id = texture.gpu_resource_id().to_bits();
            let ids = [texture_id, texture_id, sampler.gpu_resource_id().to_bits()];
            let held = buffers.of(device, &ids.map(u64::to_le_bytes).concat());
            step(encoder.set_buffer(Some(&held), 0, 0));
            step(encoder.use_resource(Resource::Texture(texture), ResourceUsage::READ));
        } else {
            step(encoder.set_texture(Some(texture), 0));
            step(encoder.set_texture(Some(texture), 1));
            step(encoder.set_sampler_state(Some(sampler), 0));
        }
        step(encoder.set_buffer(Some(&at), 0, 1));
        step(encoder.set_buffer(Some(&out), 0, 2));
        step(encoder.dispatch_threads([1; 3], [1; 3]));
        encoder.end_encoding();
        ran(name, &command_buffer);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the host; the
        // buffer holds a `float4` an access.
        let read =
            unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 4 * ACCESSES) };
        ([read[4], read[5], read[6], read[7]], made() - before)
    }

    /// A kernel makes the content for a border at its first dispatch of a sampler that reads one
    /// beside such a texture, both at its slots, and once: a sampler of the edge beside that
    /// texture, and one of a border beside any other, make none. One that samples through an
    /// argument buffer makes it at its first dispatch while a texture and a sampler of the two kinds
    /// live.
    #[test]
    fn a_border_beside_an_extended_range_texture_makes_its_content_once() {
        let library = llvm_assemble(&engine_dir().join("pph_accesses.ll"));
        let library = Library::from_air(&library).expect("the library");
        each_device(|name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            // Alive as the states are made, whose own contents so map its codes.
            let coded = filled(name, &device, PixelFormat::BGR10XR, 1, LANES_TEXEL);
            let plain = filled(name, &device, PixelFormat::RGBA8Unorm, 2, [0u8; 4]);
            let kernel = |entry: &str| {
                let function = library.function(entry).expect("the function");
                let of = StageSource::Function(FunctionDescriptor::new(function));
                let d = ComputePipelineDescriptor::new(of);
                (device.new_compute_pipeline_state(&d, |samplers| {
                    Ok((0..samplers.len() as u32).map(|at| 3 + at).collect())
                }))
                .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"))
            };
            let _constexprs = device.grant_indices(IndexClass::Sampler, 3, 8).unwrap();
            let slot = (&kernel("pph_slot"), false);
            let handle = (&kernel("pph_handle"), true);
            let sampler = |d: &SamplerDescriptor, index| {
                (device.new_sampler_state(d, index)).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let edge = sampler(&SamplerDescriptor::new(), 1);
            let (_, made) = sampled(name, &device, handle, (&coded, &edge));
            assert_eq!(made, 0, "{name}: a handle, where no sampler reads a border");
            let border = {
                let mut d = SamplerDescriptor::new();
                d.s_address_mode = SamplerAddressMode::ClampToBorderColor;
                d.t_address_mode = SamplerAddressMode::ClampToBorderColor;
                d.border_color = SamplerBorderColor::OpaqueWhite;
                sampler(&d, 2)
            };
            const WHITE: [f32; 4] = [1.0; 4];
            for (what, kernel, texture, sampler, makes, reads) in [
                ("the edge", slot, &coded, &edge, 0, None),
                (
                    "another texture's border",
                    slot,
                    &plain,
                    &border,
                    0,
                    Some(WHITE),
                ),
                ("the border", slot, &coded, &border, 1, Some(WHITE)),
                ("the edge again", slot, &coded, &edge, 0, None),
                ("the border again", slot, &coded, &border, 0, Some(WHITE)),
                ("a handle's edge", handle, &coded, &edge, 1, None),
                ("a handle's border", handle, &coded, &border, 0, Some(WHITE)),
            ] {
                let (read, made) = sampled(name, &device, kernel, (texture, sampler));
                assert_eq!(made, makes, "{name}: {what}: contents made");
                match reads {
                    Some(reads) => assert_eq!(read, reads, "{name}: {what}"),
                    None => assert_ne!(read, WHITE, "{name}: {what}"),
                }
            }
            println!("{name}: a content for the border at slots, and one through handles");
        });
    }
}
