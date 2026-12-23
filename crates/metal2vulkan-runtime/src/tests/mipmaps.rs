//! `generateMipmapsForTexture:` on the blit encoder.
//!
//! - Apple defines mipmaps of colour-renderable, filterable formats alone: a depth or stencil,
//!   compressed, YCbCr or integer format is not one (`mipmapped`).
//! - Under a device cfg, on every device of the cfg's kind: each level below the first of an
//!   8 by 8 `RGBA8Unorm` texture of four levels is, in every channel, within one code of the box
//!   of the four texels it halves in the level above as the device left them (the static note
//!   `BlitCommandEncoder::GENERATE_MIPMAPS_NOTE`: the filter is the device's), its first level
//!   kept; the chain is one submission and its four barriers, besides the segment's end, its
//!   first level's bytes uploaded and read back before it. A texture of one level records
//!   nothing, and one of an integer format is `Refusal::MipmapFormat`. The chain waits for a pass
//!   that rendered one of the levels it writes, which its own barrier over them names.
//! - A `BGR10_XR` and a `BGRA10_XR` texture's levels are averages of the codes above them, over the
//!   codes' whole range, each within one code; a `BGR10_XR_sRGB` texture's, whose codes are not
//!   linear, stay `Gap::MipmapFilter`.

use crate::blit::{averaged, filtered, mipmapped};
use crate::PixelFormat;
use metal2vulkan::metal::format::FormatEmulation;

#[test]
fn mipmaps_are_of_colour_renderable_filterable_formats() {
    for (pf, expected) in [
        (PixelFormat::RGBA8Unorm, true),
        (PixelFormat::RGBA8UnormSRGB, true),
        (PixelFormat::BGRA8Unorm, true),
        (PixelFormat::RGBA16Float, true),
        (PixelFormat::R32Float, true),
        (PixelFormat::RGBA8Uint, false),
        (PixelFormat::R32Sint, false),
        (PixelFormat::BC1RGBA, false),
        (PixelFormat::Depth32Float, false),
        (PixelFormat::Stencil8, false),
    ] {
        assert_eq!(mipmapped(pf), expected, "{pf:?}");
    }
}

/// Of the formats held as the UNORM codes of their bits, a resolve averages those whose codes are
/// linear in their values, and a blit makes the levels of those of one plane.
#[test]
fn only_linear_codes_average() {
    let codes = FormatEmulation::ExtendedRangeUnorm;
    for (pf, emulation, resolved, blitted) in [
        (PixelFormat::RGBA8Unorm, FormatEmulation::Direct, true, true),
        (PixelFormat::BGR10XR, codes, true, true),
        (PixelFormat::BGRA10XR, codes, true, true),
        (PixelFormat::BGR10XRSRGB, codes, false, false),
        (PixelFormat::RGB10A82PXR10, codes, true, false),
        (
            PixelFormat::BGRA10XRSRGB,
            FormatEmulation::ExtendedRange,
            false,
            false,
        ),
    ] {
        let found = (averaged(pf, emulation), filtered(pf, emulation));
        assert_eq!(found, (resolved, blitted), "{pf:?}");
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::tests::layouts::{image_barriers, Recording};
    use crate::{
        BlitCommandEncoder, ClearColor, Device, Error, Gap, LoadAction, PixelFormat, Refusal,
        Region, RenderPassDescriptor, StorageMode, StoreAction, Texture, TextureDescriptor,
        TextureType, TextureUsage,
    };
    use ash::vk;

    /// The texture's side, and its levels.
    const SIDE: u32 = 8;
    const LEVELS: u32 = 4;

    /// A Shared 2D texture of `pf`, `SIDE` square, of `levels` levels.
    fn texture(name: &str, device: &Device, pf: PixelFormat, levels: u32) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
        d.mipmap_level_count = levels;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// Level `level` of a texture of 4 bytes a texel, row by row.
    fn level_bytes(name: &str, texture: &Texture, level: u32) -> Vec<u8> {
        level_texels(name, texture, level, 4)
    }

    /// Level `level` of a texture of `texel` bytes a texel, row by row.
    fn level_texels(name: &str, texture: &Texture, level: u32, texel: u32) -> Vec<u8> {
        let side = (SIDE >> level).max(1);
        let mut bytes = vec![0u8; (side * side * texel) as usize];
        let whole = Region {
            origin: [0; 3],
            size: [side, side, 1],
        };
        let row = u64::from(side) * u64::from(texel);
        (texture.get_bytes(&mut bytes, row, row * u64::from(side), whole, level, 0))
            .unwrap_or_else(|error| panic!("{name}: level {level}: {error}"));
        bytes
    }

    /// One blit encoder's `generate_mipmaps` of `texture`, committed and finished.
    fn generate(name: &str, device: &Device, texture: &Texture) -> Result<(), Error> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder: BlitCommandEncoder =
            (command_buffer.blit_command_encoder()).expect("an encoder");
        let generated = encoder.generate_mipmaps(texture);
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        generated
    }

    /// Two passes clear level 0 green, then level 1 red, and the chain follows in their command
    /// buffer: it writes level 1 behind the pass, so every level is green. Its barrier over the
    /// levels it writes, which discards them, is the one that waits for the pass's write.
    #[test]
    fn every_device_makes_a_level_behind_the_pass_that_rendered_it() {
        let _recording = Recording::start();
        each_device(Label::MipmapRenderedLevel, |name, _, device| {
            let handle = device.core().device.handle();
            let mipmapped = texture(name, &device, PixelFormat::RGBA8Unorm, LEVELS);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            for (level, [red, green]) in [(0, [0.0, 1.0]), (1, [1.0, 0.0])] {
                let mut d = RenderPassDescriptor::default();
                let color = &mut d.color_attachments[0];
                color.texture = Some(mipmapped.clone());
                color.level = level;
                color.load_action = LoadAction::Clear;
                color.store_action = StoreAction::Store;
                color.clear_color = ClearColor::new(red, green, 0.0, 1.0);
                (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                    .end_encoding();
            }
            let before = image_barriers(handle).len();
            let mut encoder = (command_buffer.blit_command_encoder()).expect("an encoder");
            (encoder.generate_mipmaps(&mipmapped)).unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.end_encoding();
            let recorded = image_barriers(handle);
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            for level in 0..LEVELS {
                let bytes = level_bytes(name, &mipmapped, level);
                assert!(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|t| *t == [0, 255, 0, 255]),
                    "{name}: level {level}: {bytes:?}"
                );
            }
            let written: Vec<_> = (recorded[before..].iter())
                .filter(|b| b.from == vk::ImageLayout::UNDEFINED && b.range.base_mip_level == 1)
                .map(|b| b.writes)
                .collect();
            let writes = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::MEMORY_WRITE;
            assert!(
                matches!(written[..], [waited] if waited.intersects(writes)),
                "{name}: the barrier over the levels written waits for the pass's write: {:x?}",
                written.iter().map(|w| w.as_raw()).collect::<Vec<_>>()
            );
        });
    }

    #[test]
    fn every_device_makes_each_level_a_box_of_the_one_above() {
        each_device(Label::Mipmaps, |name, _, device| {
            let mipmapped = texture(name, &device, PixelFormat::RGBA8Unorm, LEVELS);
            // Texel (x, y)'s channel c, a pattern no box of four texels makes even.
            let first: Vec<u8> = (0..SIDE * SIDE * 4)
                .map(|i| {
                    let (texel, c) = (i / 4, i % 4);
                    ((texel % SIDE) * 37 + (texel / SIDE) * 59 + c * 83) as u8
                })
                .collect();
            let whole = Region {
                origin: [0; 3],
                size: [SIDE, SIDE, 1],
            };
            let row = u64::from(SIDE) * 4;
            (mipmapped.replace_region(
                whole,
                0,
                0,
                crate::HostBytes::from(&first[..]),
                row,
                row * u64::from(SIDE),
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Where the bytes are staged, they wait for the device's upload, which goes ahead of
            // the next submission; reading them back submits any such upload and waits for it, so
            // the chain's command buffer is measured alone, its upload's barrier outside it.
            assert_eq!(
                level_bytes(name, &mipmapped, 0),
                first,
                "{name}: level 0 uploaded"
            );
            let counters = device.counters();
            settled(&device);
            let before = counters.metrics();
            let closings = counters.closings();
            (generate(name, &device, &mipmapped)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let after = counters.metrics();
            // The chain's last barrier is of its image alone, whose memory nothing else reaches.
            let closed = counters.closings();
            assert_eq!(
                (closed.0 - closings.0, closed.1 - closings.1),
                (1, 0),
                "{name}: the chain's closing barrier and its global memory barriers"
            );
            assert_eq!(
                (
                    after.submissions - before.submissions,
                    after.barriers - before.barriers
                ),
                (1, u64::from(LEVELS) + 1),
                "{name}: submissions, barriers (the chain's and the segment's end)"
            );
            assert_eq!(level_bytes(name, &mipmapped, 0), first, "{name}: level 0");
            let mut worst = 0.0f32;
            for level in 1..LEVELS {
                let above = level_bytes(name, &mipmapped, level - 1);
                let got = level_bytes(name, &mipmapped, level);
                let (side, wide) = ((SIDE >> level) as usize, (SIDE >> (level - 1)) as usize);
                for y in 0..side {
                    for x in 0..side {
                        for c in 0..4 {
                            let at = |x: usize, y: usize| f32::from(above[(y * wide + x) * 4 + c]);
                            let (x2, y2) = (2 * x, 2 * y);
                            let boxed =
                                (at(x2, y2) + at(x2 + 1, y2) + at(x2, y2 + 1) + at(x2 + 1, y2 + 1))
                                    / 4.0;
                            let texel = f32::from(got[(y * side + x) * 4 + c]);
                            let off = (texel - boxed).abs();
                            worst = worst.max(off);
                            assert!(
                                off <= 1.0,
                                "{name}: level {level} texel ({x}, {y}) channel {c}: {texel} \
                                 against the box {boxed}"
                            );
                        }
                    }
                }
            }

            // One level: nothing to make, nothing recorded but the command buffer's own.
            let one = texture(name, &device, PixelFormat::RGBA8Unorm, 1);
            settled(&device);
            let before = counters.metrics();
            (generate(name, &device, &one)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let after = counters.metrics();
            assert_eq!(after.barriers, before.barriers, "{name}: one level");

            // An integer format: Apple defines no mipmaps of it.
            let integer = texture(name, &device, PixelFormat::RGBA8Uint, LEVELS);
            match generate(name, &device, &integer) {
                Err(Error::Refused(Refusal::MipmapFormat {
                    pixel_format: PixelFormat::RGBA8Uint,
                })) => {}
                other => panic!("{name}: an integer format's mipmaps: {other:?}"),
            }
            drop((mipmapped, one, integer));
            println!(
                "{name}: each of {} levels within {worst} of a code of the box above",
                LEVELS - 1
            );
        });
    }

    /// The three codes of a `BGR10_XR` word, or the four of a `BGRA10_XR` texel, in code steps:
    /// a 16-bit field's six low bits are the fraction.
    fn codes(format: PixelFormat, texel: &[u8]) -> Vec<f32> {
        match format {
            PixelFormat::BGRA10XR => (texel.as_chunks::<2>().0.iter())
                .map(|field| f32::from(u16::from_le_bytes(*field)) / 64.0)
                .collect(),
            _ => {
                let word = u32::from_le_bytes(texel.try_into().expect("a word"));
                [0, 10, 20].map(|at| (word >> at & 1023) as f32).to_vec()
            }
        }
    }

    #[test]
    fn every_device_averages_the_codes_of_the_linear_extended_range_formats() {
        each_device(Label::MipmapExtendedRange, |name, _, device| {
            for (format, size) in [(PixelFormat::BGR10XR, 4), (PixelFormat::BGRA10XR, 8)] {
                let name = &format!("{name}, {format:?}");
                let mipmapped = texture(name, &device, format, LEVELS);
                // A code of every channel of every texel, over the codes' whole range, so values
                // below 0 and above 1 are among them; alpha between 0 and 1, where Metal's average
                // is the codes'.
                let code = |texel: u32, c: u32| match c {
                    3 => 384 + (texel * 211) % 511,
                    _ => (texel * 397 + c * 331) % 1024,
                };
                let first: Vec<u8> = (0..SIDE * SIDE)
                    .flat_map(|texel| match format {
                        PixelFormat::BGRA10XR => (0..4)
                            .flat_map(|c| ((code(texel, c) as u16) << 6).to_le_bytes())
                            .collect::<Vec<u8>>(),
                        _ => (0..3)
                            .fold(3 << 30, |word, c| word | code(texel, c) << (10 * c))
                            .to_le_bytes()
                            .to_vec(),
                    })
                    .collect();
                let whole = Region {
                    origin: [0; 3],
                    size: [SIDE, SIDE, 1],
                };
                let row = u64::from(SIDE * size);
                (mipmapped.replace_region(
                    whole,
                    0,
                    0,
                    crate::HostBytes::from(&first[..]),
                    row,
                    row * u64::from(SIDE),
                ))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
                (generate(name, &device, &mipmapped)).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(
                    level_texels(name, &mipmapped, 0, size) == first,
                    "{name}: level 0 is kept"
                );
                let mut worst = 0.0f32;
                for level in 1..LEVELS {
                    let above = level_texels(name, &mipmapped, level - 1, size);
                    let got = level_texels(name, &mipmapped, level, size);
                    let (side, wide) = (SIDE >> level, SIDE >> (level - 1));
                    let at = |bytes: &[u8], wide: u32, x: u32, y: u32| {
                        let start = ((y * wide + x) * size) as usize;
                        codes(format, &bytes[start..start + size as usize])
                    };
                    for (x, y) in (0..side * side).map(|i| (i % side, i / side)) {
                        let four = [(0, 0), (1, 0), (0, 1), (1, 1)]
                            .map(|(i, j)| at(&above, wide, 2 * x + i, 2 * y + j));
                        for (c, got) in at(&got, side, x, y).into_iter().enumerate() {
                            let mean = four.iter().map(|codes| codes[c]).sum::<f32>() / 4.0;
                            worst = worst.max((got - mean).abs());
                            assert!(
                                (got - mean).abs() <= 1.0,
                                "{name}: level {level} texel ({x}, {y}) channel {c}: code {got} \
                                 against the average {mean}"
                            );
                        }
                    }
                }
                println!("{name}: each level within {worst} of a code of the average above");
            }
            let encoded = texture(name, &device, PixelFormat::BGR10XRSRGB, LEVELS);
            match generate(name, &device, &encoded) {
                Err(Error::Unsupported(Gap::MipmapFilter {
                    pixel_format: PixelFormat::BGR10XRSRGB,
                })) => {}
                other => panic!("{name}: a level of codes that are not linear: {other:?}"),
            }
        });
    }
}
