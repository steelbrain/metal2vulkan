//! `Buffer::texture_copy_cause`, the answer whether `Buffer::new_texture` makes a texture over a
//! buffer in place, under a device cfg, on every device of the cfg's kind: each texture asked
//! about, then made, takes the form the answer named (in place, or copied for the cause it named,
//! `TextureObject::copied_over`), and the same call asked again answers the same; the asking
//! makes no texture (the textures gauge still) and counts no copy. The textures: a guest's two at
//! offset 32 with rows 3648 bytes apart over a Private buffer (R8Unorm 3648 x 2038 written by
//! shaders; RGBA8Unorm, BGRA8Unorm and R32Uint 912 x 2048 read by shaders); over a Shared and a
//! Private buffer, an RGBA8Unorm texture of 16 x 4 at the device's pitch for its rows (its row
//! rounded up to `minimum_linear_texture_alignment`) and at a place of its linear image's memory
//! alignment, in place over the Shared buffer on every device, and the same one linear rounding
//! past that pitch, copied for its pitch on every device. On lavapipe, whose linear images lay a
//! row of 3648 bytes at 3648 and take a memory alignment of 64, the guest's textures are copied
//! for their offset (`OverCause::Alignment`). Each answer is printed.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::counters::OverCause;
    use crate::tests::command::on_device::each_device;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, Device, IndexClass, MemoryClass, PixelFormat, Texture, TextureDescriptor,
        TextureType, TextureUsage,
    };

    /// The buffers' offset in their blocks: a multiple of every linear image's memory alignment.
    const AT: u64 = 65_536;

    /// A texture over a buffer to ask about and make.
    struct Case {
        what: &'static str,
        format: PixelFormat,
        size: (u32, u32),
        usage: TextureUsage,
        offset: u64,
        bytes_per_row: u64,
    }

    impl Case {
        fn descriptor(&self) -> TextureDescriptor {
            let (width, height) = self.size;
            let mut d = TextureDescriptor::new(TextureType::Type2D, self.format, width, height);
            d.usage = self.usage;
            d
        }
    }

    /// A buffer of `class` at [`AT`] in a block of its own, of the bytes from `case`'s offset to
    /// its last texel.
    fn buffer_for(name: &str, device: &Device, class: MemoryClass, case: &Case) -> Buffer {
        let texel = match case.format {
            PixelFormat::R8Unorm => 1,
            _ => 4,
        };
        let (width, height) = case.size;
        let len =
            case.offset + u64::from(height - 1) * case.bytes_per_row + u64::from(width) * texel;
        let block =
            (device.take_block(class, AT + len)).unwrap_or_else(|error| panic!("{name}: {error}"));
        (device.new_buffer(block.id, AT, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// Asks about `case` over `buffer` twice, then makes it at `index`: the two answers, equal,
    /// and the form made, equal to them; neither asking makes a texture or counts a copy. The
    /// answer, and the texture, which the caller keeps until every case is asked, so that no
    /// texture's release moves the gauge while one is asked.
    fn asked_then_made(
        name: &str,
        device: &Device,
        buffer: &Buffer,
        case: &Case,
        index: u32,
    ) -> (Option<OverCause>, Texture) {
        let label = format!("{name}: {}", case.what);
        let d = case.descriptor();
        let counters = device.counters();
        let (textures, copies) = (counters.gauges().textures, counters.metrics().over_copies);
        let ask = || {
            (buffer.texture_copy_cause(&d, case.offset, case.bytes_per_row))
                .unwrap_or_else(|error| panic!("{label}: the answer: {error}"))
        };
        let answer = ask();
        assert_eq!(ask(), answer, "{label}: asked again");
        assert_eq!(
            (counters.gauges().textures, counters.metrics().over_copies),
            (textures, copies),
            "{label}: the asking makes no texture and counts no copy"
        );
        let texture = (buffer.new_texture(&d, Some(index), case.offset, case.bytes_per_row))
            .unwrap_or_else(|error| panic!("{label}: the texture: {error}"));
        let made = texture.copied_over().map(|(_, copy)| copy.kind.cause);
        assert_eq!(made, answer, "{label}: the form made against the answer");
        println!(
            "copy cause: {label}: {:?} {}x{} {:?} at {}, rows {} apart: answered and made {}",
            case.format,
            case.size.0,
            case.size.1,
            case.usage,
            case.offset,
            case.bytes_per_row,
            match answer {
                None => "in place".to_string(),
                Some(cause) => format!("copied for {cause:?}"),
            }
        );
        (answer, texture)
    }

    #[test]
    fn every_device_makes_a_texture_over_a_buffer_in_the_form_it_answered() {
        each_device("copy cause", |name, _, device| {
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 16)).expect("a grant");
            let mut index = first;
            let lavapipe = cfg!(m2v_cpu_icd);
            let mut kept = Vec::new();

            // A guest's textures over a Private buffer at offset 32, rows 3648 bytes apart.
            let read = TextureUsage::SHADER_READ;
            let guest = [
                (
                    PixelFormat::R8Unorm,
                    (3648, 2038),
                    TextureUsage::SHADER_WRITE,
                ),
                (PixelFormat::RGBA8Unorm, (912, 2048), read),
                (PixelFormat::BGRA8Unorm, (912, 2048), read),
                (PixelFormat::R32Uint, (912, 2048), read),
            ];
            for (format, size, usage) in guest {
                let case = Case {
                    what: "the guest's texture over a Private buffer",
                    format,
                    size,
                    usage,
                    offset: 32,
                    bytes_per_row: 3648,
                };
                let buffer = buffer_for(name, &device, MemoryClass::Private, &case);
                let (answer, texture) = asked_then_made(name, &device, &buffer, &case, index);
                kept.push(texture);
                index += 1;
                if lavapipe {
                    assert_eq!(answer, Some(OverCause::Alignment), "{name}: {format:?}");
                }
            }

            // At the device's pitch, at a place of the linear image's memory alignment; and one
            // linear rounding past that pitch.
            let format = PixelFormat::RGBA8Unorm;
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, 16, 4);
            d.usage = read;
            let memory = (device.linear_memory_alignment(&d)).expect("a linear image");
            let pitch = 64u64.next_multiple_of(align);
            for class in [MemoryClass::Shared, MemoryClass::Private] {
                for (what, bytes_per_row) in [("at its pitch", pitch), ("past it", pitch + align)] {
                    let case = Case {
                        what,
                        format,
                        size: (16, 4),
                        usage: read,
                        offset: memory,
                        bytes_per_row,
                    };
                    let buffer = buffer_for(name, &device, class, &case);
                    let label = format!("{name}: {class:?}");
                    let (answer, texture) = asked_then_made(&label, &device, &buffer, &case, index);
                    kept.push(texture);
                    index += 1;
                    match (class, bytes_per_row == pitch) {
                        (MemoryClass::Shared, true) => assert_eq!(answer, None, "{label}"),
                        (_, false) => assert_eq!(answer, Some(OverCause::Pitch), "{label}"),
                        _ => {}
                    }
                }
            }
        });
    }
}
