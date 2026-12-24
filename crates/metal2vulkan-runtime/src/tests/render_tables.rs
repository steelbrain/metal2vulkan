//! The encoders' argument tables (`crate::tables`): clearing them empties every slot a binding
//! filled, the first and the last of each kind, and every count; on every device an encoder, a
//! compute or a render one, opens with nothing bound, its tables those a whole one before it
//! filled, in its own command buffer and in one made after that one retired, which allocates none.

use crate::encoder::{BUFFER_SLOTS, SAMPLER_SLOTS, TEXTURE_SLOTS};
use crate::ring::Placed;
use crate::tables::{Bound, Tables};

#[test]
fn clear_empties_every_buffer_slot_and_count() {
    let mut table = Box::<Tables>::default();
    let placed = Placed {
        address: 1,
        buffer: ash::vk::Buffer::null(),
        offset: 0,
    };
    for slot in 0..BUFFER_SLOTS as usize {
        table.set_buffer(slot, Bound::Bytes(placed, 4, 0));
    }
    for slot in 0..TEXTURE_SLOTS {
        table.set_texture(slot, None, true);
    }
    for slot in 0..SAMPLER_SLOTS {
        table.set_sampler(slot, None);
    }
    table.copied = 3;
    table.memoryless = 0b101;
    assert_eq!(table.odd_for_test(), u128::MAX);
    table.clear();
    assert_eq!(table.bound(), 0);
    assert_eq!((table.copied, table.memoryless), (0, 0));
    assert_eq!(table.odd_for_test(), 0);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::{BUFFER_SLOTS, SAMPLER_SLOTS, TEXTURE_SLOTS};
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{pass, target, Buffers};
    use crate::tests::labels::Label;
    use crate::{
        ComputeCommandEncoder, DispatchType, IndexClass, PixelFormat, RenderCommandEncoder,
        SamplerDescriptor, TextureDescriptor, TextureType, TextureUsage,
    };

    #[test]
    fn every_device_opens_an_encoder_with_nothing_bound() {
        each_device(Label::RenderTables, |name, _, device| {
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
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let slots = (BUFFER_SLOTS + TEXTURE_SLOTS + SAMPLER_SLOTS) as usize;
            let fill = |encoder: &mut RenderCommandEncoder| -> Result<(), crate::Error> {
                for slot in 0..BUFFER_SLOTS {
                    encoder.set_vertex_buffer(Some(&buffer), 0, slot)?;
                    encoder.set_fragment_bytes(&[1; 4], slot)?;
                }
                for slot in 0..TEXTURE_SLOTS {
                    encoder.set_vertex_texture(Some(&texture), slot)?;
                    encoder.set_fragment_texture(Some(&texture), slot)?;
                }
                for slot in 0..SAMPLER_SLOTS {
                    encoder.set_vertex_sampler_state(Some(&sampler), slot)?;
                    encoder.set_fragment_sampler_state(Some(&sampler), slot)?;
                }
                Ok(())
            };
            let fill_kernel = |encoder: &mut ComputeCommandEncoder| -> Result<(), crate::Error> {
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
            for of in 0..3 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                for turn in 0..3 {
                    let what = format!("{name}: command buffer {of}, compute encoder {turn}");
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
                    fill_kernel(&mut encoder).unwrap_or_else(|error| panic!("{what}: {error}"));
                    assert_eq!(encoder.tables_for_test().0, slots, "{what}: filled");
                    encoder.end_encoding();
                    let what = format!("{name}: command buffer {of}, render encoder {turn}");
                    let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    let (bound, at) = encoder.tables_for_test();
                    assert_eq!(bound, 0, "{what}: bound as it opens");
                    assert_eq!(
                        *held.get_or_insert(at),
                        at,
                        "{what}: the tables' allocation"
                    );
                    fill(&mut encoder).unwrap_or_else(|error| panic!("{what}: {error}"));
                    assert_eq!(encoder.tables_for_test().0, 2 * slots, "{what}: filled");
                    encoder.end_encoding();
                }
                ran(name, &command_buffer);
            }
            println!(
                "{name}: eighteen encoders of three command buffers opened with nothing bound"
            );
        });
    }
}
