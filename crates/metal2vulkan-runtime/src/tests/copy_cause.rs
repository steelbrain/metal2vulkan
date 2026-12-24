//! `Buffer::texture_copy_cause`, the answer whether `Buffer::new_texture` makes a texture over a
//! buffer in place, and `Buffer::new_texture_in_place`, the make in place alone, under a device
//! cfg, on every device of the cfg's kind and, on an integrated or CPU one, through its two-copy
//! view too: each texture asked about, then made, takes the form the answer named (in place, or
//! copied for the cause it named, `TextureObject::copied_over`), and the same call asked again
//! answers the same; the asking makes no texture (the textures gauge still) and counts no copy.
//! Made in place alone beside it, the texture is in place where the answer is in place, and
//! elsewhere refused with `Refusal::TextureNotInPlace` naming the answer's cause, making no
//! texture and counting no copy. The textures: a guest's two at offset 32 with rows 3648 bytes
//! apart over a Private buffer (R8Unorm 3648 x 2038 written by shaders; RGBA8Unorm, BGRA8Unorm
//! and R32Uint 912 x 2048 read by shaders); over a Shared and a Private buffer, an RGBA8Unorm
//! texture of 16 x 4 at the device's pitch for its rows (its row rounded up to
//! `minimum_linear_texture_alignment`) and at a place of its linear image's memory alignment, in
//! place over the Shared buffer on every device, and the same one linear rounding past that
//! pitch, copied for its pitch on every device; an RGBA8Unorm render target of 3 rows over a
//! buffer that ends at its last texel; an R8Unorm texture of 13 x 3 at the device's pitch over a
//! Shared buffer; and, where the device imports host memory, an RGBA8Unorm texture of 16 x 4 and
//! an R8Unorm one of 13 x 3 at the device's pitch over the import, copied for host memory on a
//! discrete or virtual device and in the two-copy view. On lavapipe, whose linear images lay a
//! row of 3648 bytes at 3648 and take a memory alignment of 64, the guest's textures are copied
//! for their offset (`OverCause::Alignment`), and the render target for its reach
//! (`OverCause::RenderReach`); its textures over host memory are in place, a CPU device whose
//! external image query offers their linear images. Each answer is printed.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::counters::OverCause;
    use crate::tests::command::on_device::each_device_in_both_forms;
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::labels::Label;
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, Device, Error, IndexClass, MemoryClass, PixelFormat, Refusal, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use std::sync::atomic::Ordering;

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

    /// Asks about `case` over `buffer` twice, then makes it at `index`, then makes it in place
    /// alone at `index + 1`: the two answers, equal, and the form made, equal to them; neither
    /// asking makes a texture or counts a copy; the make in place alone is in place where the
    /// answer is, and elsewhere refused for the answer's cause, making no texture and counting no
    /// copy. The answer, and the textures, which the caller keeps until every case is asked, so
    /// that no texture's release moves the gauge while one is asked.
    fn asked_then_made(
        name: &str,
        device: &Device,
        buffer: &Buffer,
        case: &Case,
        index: u32,
    ) -> (Option<OverCause>, Vec<Texture>) {
        let label = format!("{name}: {}", case.what);
        let d = case.descriptor();
        let counters = device.counters();
        let still = || (counters.gauges().textures, counters.metrics().over_copies);
        let (textures, copies) = still();
        let ask = || {
            (buffer.texture_copy_cause(&d, case.offset, case.bytes_per_row))
                .unwrap_or_else(|error| panic!("{label}: the answer: {error}"))
        };
        let answer = ask();
        assert_eq!(ask(), answer, "{label}: asked again");
        assert_eq!(
            still(),
            (textures, copies),
            "{label}: the asking makes no texture and counts no copy"
        );
        let texture = (buffer.new_texture(&d, Some(index), case.offset, case.bytes_per_row))
            .unwrap_or_else(|error| panic!("{label}: the texture: {error}"));
        let made = texture.copied_over().map(|(_, copy)| copy.kind.cause);
        assert_eq!(made, answer, "{label}: the form made against the answer");
        let mut kept = vec![texture];
        let before = still();
        let only =
            buffer.new_texture_in_place(&d, Some(index + 1), case.offset, case.bytes_per_row);
        match (answer, only) {
            (None, Ok(texture)) => {
                assert!(
                    texture.copied_over().is_none(),
                    "{label}: made in place alone, it is in place"
                );
                kept.push(texture);
            }
            (Some(cause), Err(Error::Refused(Refusal::TextureNotInPlace { cause: refused }))) => {
                assert_eq!(refused, cause, "{label}: refused for the answer's cause");
                assert_eq!(
                    still(),
                    before,
                    "{label}: the refusal makes no texture and counts no copy"
                );
            }
            (answer, Ok(texture)) => panic!(
                "{label}: answered {answer:?}, made in place alone as {:?}",
                texture.copied_over().map(|(_, copy)| copy.kind.cause)
            ),
            (answer, Err(error)) => {
                panic!("{label}: answered {answer:?}, made in place alone: {error}")
            }
        }
        println!(
            "copy cause: {label}: {:?} {}x{} {:?} at {}, rows {} apart: answered and made {}, \
             in place alone {}",
            case.format,
            case.size.0,
            case.size.1,
            case.usage,
            case.offset,
            case.bytes_per_row,
            match answer {
                None => "in place".to_string(),
                Some(cause) => format!("copied for {cause:?}"),
            },
            match answer {
                None => "made",
                Some(_) => "refused",
            }
        );
        (answer, kept)
    }

    #[test]
    fn every_device_makes_a_texture_over_a_buffer_in_the_form_it_answered() {
        each_device_in_both_forms(Label::CopyCause, |name, _, device| {
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 32)).expect("a grant");
            let mut index = first;
            let lavapipe = cfg!(m2v_cpu_icd);
            let unified = device.has_unified_memory();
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
                let (answer, textures) = asked_then_made(name, &device, &buffer, &case, index);
                kept.extend(textures);
                index += 2;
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
                    let (answer, textures) =
                        asked_then_made(&label, &device, &buffer, &case, index);
                    kept.extend(textures);
                    index += 2;
                    match (class, bytes_per_row == pitch) {
                        (MemoryClass::Shared, true) => assert_eq!(answer, None, "{label}"),
                        (_, false) => assert_eq!(answer, Some(OverCause::Pitch), "{label}"),
                        _ => {}
                    }
                }
            }

            // A render target of 3 rows over a buffer that ends at its last texel.
            let case = Case {
                what: "a render target over its texels alone",
                format,
                size: (16, 3),
                usage: TextureUsage::RENDER_TARGET,
                offset: memory,
                bytes_per_row: pitch,
            };
            let buffer = buffer_for(name, &device, MemoryClass::Shared, &case);
            let (answer, textures) = asked_then_made(name, &device, &buffer, &case, index);
            kept.extend(textures);
            index += 2;
            if lavapipe {
                assert_eq!(
                    answer,
                    Some(OverCause::RenderReach),
                    "{name}: render target"
                );
            }

            // Texels of one byte, a row of 13, at the device's pitch.
            let small = PixelFormat::R8Unorm;
            let small_align = (device.minimum_linear_texture_alignment(small))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let small_pitch = 13u64.next_multiple_of(small_align);
            let mut small_d = TextureDescriptor::new(TextureType::Type2D, small, 13, 3);
            small_d.usage = read;
            let small_memory = (device.linear_memory_alignment(&small_d)).expect("a linear image");
            let case = Case {
                what: "texels of one byte at its pitch",
                format: small,
                size: (13, 3),
                usage: read,
                offset: small_memory,
                bytes_per_row: small_pitch,
            };
            let buffer = buffer_for(name, &device, MemoryClass::Shared, &case);
            let (_, textures) = asked_then_made(name, &device, &buffer, &case, index);
            kept.extend(textures);
            index += 2;

            // Over host memory's import, where the device imports it.
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                skipped(name, "imports no host memory");
                return;
            };
            let len = (4 * pitch).next_multiple_of(alignment);
            let (pointer, mapping) = host_memory(len, alignment);
            let (release, released) = releasing();
            // SAFETY: the memory is the test's, allocated until it frees it after the import's
            // release.
            let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let imported = (device.new_buffer(import.id, 0, len, None)).expect("a buffer");
            for (what, format, size, bytes_per_row) in [
                ("over host memory at its pitch", format, (16, 4), pitch),
                (
                    "texels of one byte over host memory at its pitch",
                    small,
                    (13, 3),
                    small_pitch,
                ),
            ] {
                let case = Case {
                    what,
                    format,
                    size,
                    usage: read,
                    offset: 0,
                    bytes_per_row,
                };
                let (answer, textures) = asked_then_made(name, &device, &imported, &case, index);
                kept.extend(textures);
                index += 2;
                if !unified {
                    assert_eq!(answer, Some(OverCause::HostMemory), "{name}: {what}");
                } else if lavapipe {
                    assert_eq!(answer, None, "{name}: {what}");
                }
            }
            drop((kept, imported, import));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            free(mapping);
        });
    }
}
