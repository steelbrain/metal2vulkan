//! A compute encoder's argument tables (`crate::encoder`): on every device an encoder opens with
//! nothing bound, its tables those a whole one before it filled, in its own command buffer and in
//! one made after that one retired, which allocates none.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::encoder::{BUFFER_SLOTS, SAMPLER_SLOTS, TEXTURE_SLOTS};
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{run, Buffers};
    use crate::tests::labels::Label;
    use crate::{
        ComputeCommandEncoder, DispatchType, Error, IndexClass, PixelFormat, SamplerDescriptor,
        TextureDescriptor, TextureType, TextureUsage,
    };

    #[test]
    fn every_device_opens_a_compute_encoder_with_nothing_bound() {
        each_device(Label::ComputeTables, |name, _, device| {
            for (class, first) in [(IndexClass::Texture, 4096), (IndexClass::Sampler, 1)] {
                (device.grant_indices(class, first, 1))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            let mut t = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            t.usage = TextureUsage::SHADER_READ;
            let texture = device.new_texture(&t, Some(4096)).expect("a texture");
            let sampler =
                (device.new_sampler_state(&SamplerDescriptor::new(), 1)).expect("a sampler");
            let buffer = Buffers::new(&device).of(&device, &[0; 16]);
            let slots = (BUFFER_SLOTS + TEXTURE_SLOTS + SAMPLER_SLOTS) as usize;
            let fill = |encoder: &mut ComputeCommandEncoder| -> Result<(), Error> {
                for slot in 0..BUFFER_SLOTS {
                    match slot % 2 {
                        0 => encoder.set_buffer(Some(&buffer), 0, slot)?,
                        _ => encoder.set_bytes(&[1; 4], slot)?,
                    }
                }
                for slot in 0..TEXTURE_SLOTS {
                    encoder.set_texture(Some(&texture), slot)?;
                }
                for slot in 0..SAMPLER_SLOTS {
                    encoder.set_sampler_state(Some(&sampler), slot)?;
                }
                Ok(())
            };
            let queue = device.new_command_queue(1).expect("a queue");
            let mut held = None;
            // Allocations that take whatever room an encoder's end frees, so tables made anew
            // could not lie where the last ones did.
            let mut between: Vec<Vec<u8>> = Vec::new();
            for of in 0..3 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                for encoder in 0..3 {
                    let what = format!("{name}: command buffer {of}, encoder {encoder}");
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                    let (bound, at) = encoder.tables_for_test();
                    assert_eq!(bound, 0, "{what}: bound as it opens");
                    assert_eq!(
                        *held.get_or_insert(at),
                        at,
                        "{what}: the tables' allocation"
                    );
                    fill(&mut encoder).unwrap_or_else(|error| panic!("{what}: {error}"));
                    assert_eq!(encoder.tables_for_test().0, slots, "{what}: filled");
                    encoder.end_encoding();
                    between.extend((0..64).map(|_| Vec::with_capacity(1024)));
                }
                run(name, &command_buffer);
            }
            println!("{name}: nine encoders of three command buffers opened with nothing bound");
        });
    }
}
