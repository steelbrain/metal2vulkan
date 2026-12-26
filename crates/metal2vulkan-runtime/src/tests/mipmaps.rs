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
//!   codes' whole range, each within one code; a `BGR10_XR_sRGB` and a `BGRA10_XR_sRGB` texture's,
//!   whose codes are not linear, are the codes of the averages of their values, of a target shaders
//!   do not read and of one read through a swizzle alike.
//! - The levels of an sRGB view of a `RGBA8Unorm` texture, and of a `RGBA8Unorm` view of an sRGB
//!   one, of sides that do not halve evenly, are the linear filter's means of the view's values:
//!   linear ones encoded, or the codes themselves. Of a 2D array each slice is its own, and of a cube
//!   each face; of a 3D texture the depth is an axis of the filter like the others. A slice and a
//!   level outside the view are kept, and the chain is one barrier a level.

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
        (PixelFormat::BGRA10XRSRGB, codes, false, false),
    ] {
        let found = (averaged(pf, emulation), filtered(pf, emulation));
        assert_eq!(found, (resolved, blitted), "{pf:?}");
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{put, texels_of};
    use crate::tests::layouts::{image_barriers, Recording};
    use crate::{
        BlitCommandEncoder, ClearColor, Device, Error, IndexClass, LoadAction, PixelFormat,
        Refusal, Region, RenderPassDescriptor, StorageMode, StoreAction, Texture,
        TextureDescriptor, TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage,
    };
    use ash::vk;

    /// The texture's side, and its levels.
    const SIDE: u32 = 8;
    const LEVELS: u32 = 4;
    /// The first texture index of the views that shaders read.
    const INDEX: u32 = 4096;

    /// A Shared 2D texture of `pf`, `SIDE` square, of `levels` levels.
    fn texture(name: &str, device: &Device, pf: PixelFormat, levels: u32) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
        d.mipmap_level_count = levels;
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// Level `level` of a texture of 4 bytes a texel, row by row.
    fn level_bytes(texture: &Texture, level: u32) -> Vec<u8> {
        level_texels(texture, level, 4)
    }

    /// Level `level` of a texture of `texel` bytes a texel, row by row.
    fn level_texels(texture: &Texture, level: u32, texel: u32) -> Vec<u8> {
        let side = (SIDE >> level).max(1);
        texels_of(texture, level, 0, (side * side * texel) as usize)
    }

    /// One blit encoder's `generate_mipmaps` of `texture`, committed and finished.
    fn generate(name: &str, device: &Device, texture: &Texture) -> Result<(), Error> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder: BlitCommandEncoder =
            (command_buffer.blit_command_encoder()).expect("an encoder");
        let generated = encoder.generate_mipmaps(texture);
        encoder.end_encoding();
        ran(name, &command_buffer);
        generated
    }

    /// Two passes clear level 0 green, then level 1 red, and the chain follows in their command
    /// buffer: it writes level 1 behind the pass, so every level is green. Its barrier over the
    /// levels it writes, which discards them, is the one that waits for the pass's write.
    #[test]
    fn every_device_makes_a_level_behind_the_pass_that_rendered_it() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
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
            ran(name, &command_buffer);
            for level in 0..LEVELS {
                let bytes = level_bytes(&mipmapped, level);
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
        each_device(|name, _, device| {
            let mipmapped = texture(name, &device, PixelFormat::RGBA8Unorm, LEVELS);
            // Texel (x, y)'s channel c, a pattern no box of four texels makes even.
            let first: Vec<u8> = (0..SIDE * SIDE * 4)
                .map(|i| {
                    let (texel, c) = (i / 4, i % 4);
                    ((texel % SIDE) * 37 + (texel / SIDE) * 59 + c * 83) as u8
                })
                .collect();
            put(&mipmapped, 0, 0, &first);
            // Where the bytes are staged, they wait for the device's upload, which goes ahead of
            // the next submission; reading them back submits any such upload and waits for it, so
            // the chain's command buffer is measured alone, its upload's barrier outside it.
            assert_eq!(
                level_bytes(&mipmapped, 0),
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
            assert_eq!(level_bytes(&mipmapped, 0), first, "{name}: level 0");
            let mut worst = 0.0f32;
            for level in 1..LEVELS {
                let above = level_bytes(&mipmapped, level - 1);
                let got = level_bytes(&mipmapped, level);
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
            PixelFormat::BGRA10XR | PixelFormat::BGRA10XRSRGB => (texel.as_chunks::<2>().0.iter())
                .map(|field| f32::from(u16::from_le_bytes(*field)) / 64.0)
                .collect(),
            _ => {
                let word = u32::from_le_bytes(texel.try_into().expect("a word"));
                [0, 10, 20].map(|at| (word >> at & 1023) as f32).to_vec()
            }
        }
    }

    /// The average of four codes of a channel: of the codes, or, of an sRGB format's colour, of the
    /// linear values they encode, as a code, not rounded.
    fn averaged(four: [f32; 4], encoded: bool) -> f32 {
        if !encoded {
            return four.iter().sum::<f32>() / 4.0;
        }
        let value = |code: f32| {
            let e = (code - 384.0) / 510.0;
            linear(e.abs() * 255.0).copysign(e)
        };
        let mean = four.map(value).iter().sum::<f32>() / 4.0;
        let e = match mean.abs() {
            v if v <= 0.003_130_8 => v * 12.92,
            v => 1.055 * v.powf(1.0 / 2.4) - 0.055,
        };
        384.0 + 510.0 * e.copysign(mean)
    }

    #[test]
    fn every_device_averages_the_codes_of_the_linear_extended_range_formats() {
        averages(&[
            (PixelFormat::BGR10XR, 4, false),
            (PixelFormat::BGRA10XR, 8, false),
        ]);
    }

    #[test]
    fn every_device_averages_the_values_of_the_srgb_extended_range_formats() {
        averages(&[
            (PixelFormat::BGR10XRSRGB, 4, false),
            (PixelFormat::BGR10XRSRGB, 4, true),
            (PixelFormat::BGRA10XRSRGB, 8, false),
            (PixelFormat::BGRA10XRSRGB, 8, true),
        ]);
    }

    /// On every device, the levels of a texture of each format, of so many bytes a texel, made
    /// through a swizzled view of it or itself: each within one code of the average of the level
    /// above ([`averaged`]).
    fn averages(formats: &[(PixelFormat, u32, bool)]) {
        each_device(|name, _, device| {
            use PixelFormat as P;
            (device.grant_indices(IndexClass::Texture, 1, formats.len() as u32)).expect("a grant");
            for (index, &(format, size, swizzled)) in (1..).zip(formats) {
                let encoded = matches!(format, P::BGR10XRSRGB | P::BGRA10XRSRGB);
                let name = &format!("{name}, {format:?}, swizzled {swizzled}");
                let mipmapped = texture(name, &device, format, LEVELS);
                let swizzle = TextureSwizzleChannels {
                    red: TextureSwizzle::Green,
                    green: TextureSwizzle::One,
                    blue: TextureSwizzle::Red,
                    alpha: TextureSwizzle::Blue,
                };
                let viewed = swizzled.then(|| {
                    let ty = TextureType::Type2D;
                    (mipmapped.new_texture_view_with_swizzle(
                        format,
                        ty,
                        0..LEVELS,
                        0..1,
                        swizzle,
                        Some(index),
                    ))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
                });
                // A code of every channel of every texel, over the codes' whole range, so values
                // below 0 and above 1 are among them; alpha between 0 and 1, where Metal's average
                // is the codes'.
                let code = |texel: u32, c: u32| match c {
                    3 => 384 + (texel * 211) % 511,
                    _ => (texel * 397 + c * 331) % 1024,
                };
                let first: Vec<u8> = (0..SIDE * SIDE)
                    .flat_map(|texel| match format {
                        P::BGRA10XR | P::BGRA10XRSRGB => (0..4)
                            .flat_map(|c| ((code(texel, c) as u16) << 6).to_le_bytes())
                            .collect::<Vec<u8>>(),
                        _ => (0..3)
                            .fold(3 << 30, |word, c| word | code(texel, c) << (10 * c))
                            .to_le_bytes()
                            .to_vec(),
                    })
                    .collect();
                put(&mipmapped, 0, 0, &first);
                (generate(name, &device, viewed.as_ref().unwrap_or(&mipmapped)))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(
                    level_texels(&mipmapped, 0, size) == first,
                    "{name}: level 0 is kept"
                );
                let mut worst = 0.0f32;
                for level in 1..LEVELS {
                    let above = level_texels(&mipmapped, level - 1, size);
                    let got = level_texels(&mipmapped, level, size);
                    let (side, wide) = (SIDE >> level, SIDE >> (level - 1));
                    let at = |bytes: &[u8], wide: u32, x: u32, y: u32| {
                        let start = ((y * wide + x) * size) as usize;
                        codes(format, &bytes[start..start + size as usize])
                    };
                    for (x, y) in (0..side * side).map(|i| (i % side, i / side)) {
                        let four = [(0, 0), (1, 0), (0, 1), (1, 1)]
                            .map(|(i, j)| at(&above, wide, 2 * x + i, 2 * y + j));
                        for (c, got) in at(&got, side, x, y).into_iter().enumerate() {
                            let four = std::array::from_fn(|i| four[i][c]);
                            let mean = averaged(four, encoded && c < 3);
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
        });
    }

    /// The linear value of an sRGB code, and the code of a linear value, not rounded.
    fn linear(code: f32) -> f32 {
        let c = code / 255.0;
        match c <= 0.04045 {
            true => c / 12.92,
            false => ((c + 0.055) / 1.055).powf(2.4),
        }
    }

    fn encoded(value: f32) -> f32 {
        let c = match value <= 0.003_130_8 {
            true => value * 12.92,
            false => 1.055 * value.powf(1.0 / 2.4) - 0.055,
        };
        c * 255.0
    }

    /// The two texels of a level `from` long that texel `at` of the next, `into` long, lies
    /// between, and the second's weight: the linear filter at the scaled texel centre.
    fn between(at: u32, from: u32, into: u32) -> ([u32; 2], f32) {
        let u = (at as f32 + 0.5) * from as f32 / into as f32 - 0.5;
        let held = |t: f32| t.clamp(0.0, (from - 1) as f32) as u32;
        ([held(u.floor()), held(u.floor() + 1.0)], u - u.floor())
    }

    #[test]
    fn every_device_draws_the_levels_of_a_view_in_another_format() {
        let shader_read = TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW;
        let (unorm, srgb) = (PixelFormat::RGBA8Unorm, PixelFormat::RGBA8UnormSRGB);
        each_device(|name, _, device| {
            use TextureType::{Cube, Type2D, Type2DArray, Type3D};
            let target = shader_read | TextureUsage::RENDER_TARGET;
            // Each: its formats and usage, its sides, over some of which the view's levels, past the
            // texture's first, do not halve evenly, and its slices.
            let views = [
                (unorm, srgb, shader_read, Type2D, [24, 14, 1], 1),
                (unorm, srgb, target, Type2DArray, [24, 14, 1], 3),
                (srgb, unorm, shader_read, Type2DArray, [24, 14, 1], 3),
                (unorm, srgb, shader_read, Cube, [28, 28, 1], 6),
                (unorm, srgb, shader_read, Type3D, [24, 14, 10], 1),
            ];
            let granted = views.len() as u32;
            (device.grant_indices(IndexClass::Texture, INDEX, granted)).expect("a grant");
            for (index, (base, view, usage, texture_type, large, slices)) in (INDEX..).zip(views) {
                let name = &format!("{name}, {view:?} of {base:?}, {texture_type:?}");
                let mut d = TextureDescriptor::new(texture_type, base, large[0], large[1]);
                d.depth = large[2];
                d.array_length = if texture_type == Type2DArray {
                    slices
                } else {
                    1
                };
                d.mipmap_level_count = 5;
                d.usage = usage;
                d.storage_mode = StorageMode::Shared;
                let texture = (device.new_texture_for_views(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let sides = |level: u32| large.map(|side| (side >> level).max(1));
                // A level's region, a row's bytes, a plane's and its own.
                let whole = |level: u32| {
                    let size = sides(level);
                    let origin = [0; 3];
                    let (row, plane) = (size[0] * 4, size[0] * size[1] * 4);
                    let len = (plane * size[2]) as usize;
                    (Region { origin, size }, [row, plane].map(u64::from), len)
                };
                // Black beside white in most places, whose means of codes and of values part.
                let first = |level: u32, slice: u32| -> Vec<u8> {
                    (0..whole(level).2 as u32)
                        .map(|i| match (i / 4 * 5 + i % 4 + slice + level) % 3 {
                            0 => 0,
                            1 => 255,
                            _ => (i * 37 + slice * 11) as u8,
                        })
                        .collect()
                };
                for (level, slice) in (0..5).flat_map(|l| (0..slices).map(move |s| (l, s))) {
                    let (region, [row, plane], _) = whole(level);
                    let bytes = first(level, slice);
                    let bytes = crate::HostBytes::from(&bytes[..]);
                    (texture.replace_region(region, level, slice, bytes, row, plane))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                }
                let read = |level: u32, slice: u32| {
                    let (region, [row, plane], len) = whole(level);
                    let mut bytes = vec![0; len];
                    (texture.get_bytes(&mut bytes, row, plane, region, level, slice))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    bytes
                };
                assert_eq!(read(0, 0), first(0, 0), "{name}: level 0 uploaded");
                // The view: levels 1 to 3, and of an array its last two slices.
                let from = u32::from(texture_type == Type2DArray);
                let viewed = (texture)
                    .new_texture_view(view, texture_type, 1..4, from..slices, Some(index))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let counters = device.counters();
                settled(&device);
                let before = counters.metrics();
                (generate(name, &device, &viewed)).unwrap_or_else(|e| panic!("{name}: {e}"));
                let after = counters.metrics();
                assert_eq!(
                    after.barriers - before.barriers,
                    3 + 1,
                    "{name}: barriers (the chain's and the segment's end)"
                );
                let mut worst = 0.0f32;
                for (level, slice) in (0..5).flat_map(|l| (0..slices).map(move |s| (l, s))) {
                    let got = read(level, slice);
                    if !(2..4).contains(&level) || slice < from {
                        assert!(
                            got == first(level, slice),
                            "{name}: {level}, {slice} is kept"
                        );
                        continue;
                    }
                    let above = read(level - 1, slice);
                    let ([wide, high, deep], [width, height, depth]) =
                        (sides(level - 1), sides(level));
                    let texels = (0..width * height * depth)
                        .map(|i| (i % width, i / width % height, i / width / height));
                    for (x, y, z) in texels {
                        let (columns, across) = between(x, wide, width);
                        let (rows, down) = between(y, high, height);
                        let (planes, behind) = between(z, deep, depth);
                        for c in 0..4 {
                            // Alpha is linear in either format.
                            let curved = view == srgb && c < 3;
                            let value = |x: u32, y: u32, z: u32| {
                                let at = ((z * high + y) * wide + x) * 4 + c;
                                let code = f32::from(above[at as usize]);
                                if curved {
                                    linear(code)
                                } else {
                                    code
                                }
                            };
                            let row = |y: u32, z: u32| {
                                value(columns[0], y, z) * (1.0 - across)
                                    + value(columns[1], y, z) * across
                            };
                            let plane =
                                |z: u32| row(rows[0], z) * (1.0 - down) + row(rows[1], z) * down;
                            let mean =
                                plane(planes[0]) * (1.0 - behind) + plane(planes[1]) * behind;
                            let mean = if curved { encoded(mean) } else { mean };
                            let at = ((z * height + y) * width + x) * 4 + c;
                            let texel = f32::from(got[at as usize]);
                            worst = worst.max((texel - mean).abs());
                            assert!(
                                (texel - mean).abs() <= 1.0,
                                "{name}: level {level} slice {slice} texel ({x}, {y}, {z}) \
                                 channel {c}: {texel} against the mean {mean}"
                            );
                        }
                    }
                }
                println!("{name}: each level within {worst} of a code of the mean above");
            }
        });
    }
}
