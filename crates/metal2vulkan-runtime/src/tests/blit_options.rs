//! A copy between a buffer and a texture of a `BlitOption`.
//!
//! - A plane option takes the aspect it names where the pixel format has it: the depth (4 bytes a
//!   texel) or the stencil (1) of `Depth32Float_Stencil8`, the depth of `Depth16Unorm` and the
//!   stencil of `Stencil8`, as Metal takes the option of a format of that aspect alone (the
//!   conformance crate's `buffer-depth-samples` rows), and copies a colour as `None` does, as plain
//!   Metal does (its `buffer-colour-texels` rows). `None` of a format of both, a plane option of a
//!   depth or stencil format without its aspect and, in the copy command's check, one of a multisample texture
//!   (a blit encoder's copy of one is its own work, `crate::blit::samples`) are
//!   `Gap::TextureBytes`, each of its cause; the depth of `Depth32Float_Stencil8` copies both
//!   ways, as `Depth32Float`'s does.
//! - Under a device cfg, on every device of the cfg's kind: a pass clears a `Depth32Float_Stencil8`
//!   texture's depth to 0.25 and its stencil to 0x5a; a copy of `StencilFromDepthStencil` writes a
//!   region's stencil from a buffer; copies of each plane option read the whole level back, the
//!   region's bytes with 0x5a around them and 0.25 at every depth texel. A `Depth16Unorm` texture's
//!   depth and a `Stencil8` texture's stencil go in and back out of their options bit for bit.
//! - Under the same: a new `Depth32Float_Stencil8` texture that is no render target reads zero in
//!   both planes, in memory a texture before it wrote, and each plane goes in and back out of its
//!   option bit for bit. RADV's clear leaves such an image
//!   other bytes on a Polaris card (`crate::texture`'s `Zero`).

use crate::blit::{buffer_copy, BufferCopy, Lies, Side};
use crate::error::{Error, Gap, TextureBytesCause};
use crate::texture::copy_unit;
use crate::{BlitOption, BufferLayout, PixelFormat, TextureDescriptor, TexturePlace, TextureType};
use ash::vk;
use metal2vulkan::metal::format::aspects;

/// What a copy of `option` between an 8 x 8 texture of `pf`, held in `format` with `samples`, and
/// a tight buffer answers, into the texture where `into_image`, a colour's texel of 4 bytes.
fn copy(
    pf: PixelFormat,
    format: vk::Format,
    samples: u32,
    option: BlitOption,
    into_image: bool,
) -> Result<Option<BufferCopy>, Error> {
    let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 8, 8);
    d.sample_count = samples;
    let aspects = aspects(pf).expect("a format's aspects").into();
    let side = Side {
        descriptor: &d,
        format,
        unit: copy_unit(pf, format, aspects, 4, samples),
        base: [0, 0],
        rows: None,
        bound: None,
    };
    let lies = Lies {
        buffer: vk::Buffer::null(),
        base: 0,
        len: 4096,
        layout: BufferLayout {
            offset: 0,
            bytes_per_row: 32,
            bytes_per_image: 256,
        },
    };
    let at = TexturePlace {
        slice: 0,
        level: 0,
        origin: [0; 3],
    };
    buffer_copy(&side.with_option(option)?, at, [8, 8, 1], lies, into_image)
}

/// The aspect (its bits) and the unit's bytes of the copy `result`, which copies something.
fn plane(result: Result<Option<BufferCopy>, Error>) -> (u32, u32) {
    match result {
        Ok(Some(copy)) => {
            let aspect = copy.unit.aspect;
            assert!(copy
                .slabs()
                .flatten()
                .all(|r| r.image_subresource.aspect_mask == aspect));
            (aspect.as_raw(), copy.unit.bytes)
        }
        Ok(None) => panic!("it copies nothing"),
        Err(error) => panic!("{error}"),
    }
}

fn gap(result: Result<Option<BufferCopy>, Error>) -> Gap {
    match result {
        Err(Error::Unsupported(gap)) => gap,
        Err(other) => panic!("not a gap: {other}"),
        Ok(_) => panic!("not a gap: it was checked"),
    }
}

#[test]
fn a_plane_option_copies_the_aspect_it_names_where_the_format_has_it() {
    use crate::BlitOption::{DepthFromDepthStencil as Depth, StencilFromDepthStencil as Stencil};
    use vk::ImageAspectFlags as A;
    let both = PixelFormat::Depth32FloatStencil8;
    let d32s8 = vk::Format::D32_SFLOAT_S8_UINT;
    for into_image in [false, true] {
        assert_eq!(
            plane(copy(both, d32s8, 1, Stencil, into_image)),
            (A::STENCIL.as_raw(), 1)
        );
        let d16 = (PixelFormat::Depth16Unorm, vk::Format::D16_UNORM);
        assert_eq!(
            plane(copy(d16.0, d16.1, 1, Depth, into_image)),
            (A::DEPTH.as_raw(), 2)
        );
        let s8 = (PixelFormat::Stencil8, vk::Format::S8_UINT);
        assert_eq!(
            plane(copy(s8.0, s8.1, 1, Stencil, into_image)),
            (A::STENCIL.as_raw(), 1)
        );
        // Plain Metal ignores the option of a colour.
        let rgba8 = (PixelFormat::RGBA8Unorm, vk::Format::R8G8B8A8_UNORM);
        for option in [Depth, Stencil] {
            assert_eq!(
                plane(copy(rgba8.0, rgba8.1, 1, option, into_image)),
                (A::COLOR.as_raw(), 4)
            );
        }
        use TextureBytesCause::{BothAspects, Multisample, NoSuchAspect};
        let refused = [
            (both, d32s8, 1, BlitOption::None, BothAspects),
            (s8.0, s8.1, 1, Depth, NoSuchAspect),
            (d16.0, d16.1, 1, Stencil, NoSuchAspect),
            (s8.0, s8.1, 4, Stencil, Multisample),
            (both, d32s8, 4, Depth, Multisample),
        ];
        for (pf, format, samples, option, cause) in refused {
            assert_eq!(
                gap(copy(pf, format, samples, option, into_image)),
                Gap::TextureBytes {
                    pixel_format: pf,
                    cause
                },
                "{pf:?} at {samples} samples, {option:?}"
            );
        }
    }
    for into_image in [false, true] {
        assert_eq!(
            plane(copy(both, d32s8, 1, Depth, into_image)),
            (A::DEPTH.as_raw(), 4)
        );
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{bytes_of, target, Buffers, SIDE};
    use crate::{
        BufferLayout, LoadAction, PixelFormat, RenderPassDescriptor, StorageMode, StoreAction,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };

    /// The size of the texture that is no render target.
    const WIDE: u32 = 150;
    const HIGH: u32 = 70;

    /// A place at `origin` in level 0 and slice 0.
    fn at(origin: [u32; 3]) -> TexturePlace {
        TexturePlace {
            slice: 0,
            level: 0,
            origin,
        }
    }

    /// A tight layout of rows of `row` bytes.
    fn tight(row: u64) -> BufferLayout {
        BufferLayout {
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: row * u64::from(SIDE),
        }
    }

    #[test]
    fn every_device_copies_each_plane_of_a_depth_and_stencil_texture() {
        each_device(|name, _, device| {
            use crate::BlitOption::{
                DepthFromDepthStencil as Depth, StencilFromDepthStencil as Stencil,
            };
            let render = TextureUsage::RENDER_TARGET;
            let both = target(&device, PixelFormat::Depth32FloatStencil8, render);
            let d16 = target(&device, PixelFormat::Depth16Unorm, render);
            let s8 = target(&device, PixelFormat::Stencil8, render);
            let side = SIDE as usize;
            let mut buffers = Buffers::new(&device);
            // A 3 x 2 region at (2, 1) of the stencil, its bytes 3 apart.
            let region: Vec<u8> = (0..6).map(|i| 0x10 + i * 0x21).collect();
            let stencil_in = buffers.of(&device, &region);
            let unwritten = |len: usize| vec![0xee; len];
            let stencil_out = buffers.of(&device, &unwritten(side * side));
            let depth_out = buffers.of(&device, &unwritten(4 * side * side));
            let d16_bytes: Vec<u8> = (0..side * side)
                .flat_map(|i| ((i * 7919 + 13) as u16).to_le_bytes())
                .collect();
            let s8_bytes: Vec<u8> = (0..side * side).map(|i| (i * 37 + 11) as u8).collect();
            let (d16_in, s8_in) = (
                buffers.of(&device, &d16_bytes),
                buffers.of(&device, &s8_bytes),
            );
            let d16_out = buffers.of(&device, &unwritten(2 * side * side));
            let s8_out = buffers.of(&device, &unwritten(side * side));

            let mut pass = RenderPassDescriptor::default();
            let z = &mut pass.depth_attachment;
            z.texture = Some(both.clone());
            z.load_action = LoadAction::Clear;
            z.store_action = StoreAction::Store;
            z.clear_depth = 0.25;
            let s = &mut pass.stencil_attachment;
            s.texture = Some(both.clone());
            s.load_action = LoadAction::Clear;
            s.store_action = StoreAction::Store;
            s.clear_stencil = 0x5a;
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .end_encoding();
            let mut blit = (command_buffer.blit_command_encoder())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let whole = [SIDE, SIDE, 1];
            ok(blit.copy_from_buffer_with_options(
                &stencil_in,
                tight(3),
                [3, 2, 1],
                &both,
                at([2, 1, 0]),
                Stencil,
            ));
            let tight_s8 = tight(u64::from(SIDE));
            ok(blit.copy_from_texture_to_buffer_with_options(
                &both,
                at([0; 3]),
                whole,
                &stencil_out,
                tight_s8,
                Stencil,
            ));
            ok(blit.copy_from_texture_to_buffer_with_options(
                &both,
                at([0; 3]),
                whole,
                &depth_out,
                tight(4 * u64::from(SIDE)),
                Depth,
            ));
            let tight_d16 = tight(2 * u64::from(SIDE));
            ok(blit.copy_from_buffer_with_options(
                &d16_in,
                tight_d16,
                whole,
                &d16,
                at([0; 3]),
                Depth,
            ));
            ok(blit.copy_from_texture_to_buffer_with_options(
                &d16,
                at([0; 3]),
                whole,
                &d16_out,
                tight_d16,
                Depth,
            ));
            ok(blit.copy_from_buffer_with_options(
                &s8_in,
                tight_s8,
                whole,
                &s8,
                at([0; 3]),
                Stencil,
            ));
            ok(blit.copy_from_texture_to_buffer_with_options(
                &s8,
                at([0; 3]),
                whole,
                &s8_out,
                tight_s8,
                Stencil,
            ));
            blit.end_encoding();
            ran(name, &command_buffer);

            let mut stencil = vec![0x5a; side * side];
            for (i, byte) in region.iter().enumerate() {
                stencil[(1 + i / 3) * side + 2 + i % 3] = *byte;
            }
            assert_eq!(bytes_of(&stencil_out), stencil, "{name}: the stencil plane");
            let depth: Vec<u8> = (0..side * side)
                .flat_map(|_| 0.25f32.to_le_bytes())
                .collect();
            assert_eq!(bytes_of(&depth_out), depth, "{name}: the depth plane");
            assert_eq!(
                bytes_of(&d16_out),
                d16_bytes,
                "{name}: Depth16Unorm's depth"
            );
            assert_eq!(bytes_of(&s8_out), s8_bytes, "{name}: Stencil8's stencil");
            println!(
                "{name}: the stencil and the depth plane of Depth32Float_Stencil8, the depth of \
                 Depth16Unorm and the stencil of Stencil8 copied through their options"
            );
        });
    }

    #[test]
    fn every_device_zeroes_and_copies_each_plane_of_a_texture_that_is_no_render_target() {
        each_device(|name, _, device| {
            use crate::BlitOption::{
                DepthFromDepthStencil as Depth, StencilFromDepthStencil as Stencil,
            };
            // More than a tile of 8 x 8 texels, which every layout holds alike.
            let (width, height) = (WIDE as usize, HIGH as usize);
            let texels = width * height;
            let depth_in: Vec<u8> = (0..texels)
                .flat_map(|i| ((i + 1) as f32 / (texels + 1) as f32).to_le_bytes())
                .collect();
            let stencil_in: Vec<u8> = (0..texels).map(|i| (i * 37 + 11) as u8 | 1).collect();
            let planes = [(Depth, 4, &depth_in), (Stencil, 1, &stencil_in)];
            let whole = [WIDE, HIGH, 1];
            let mut d = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::Depth32FloatStencil8,
                WIDE,
                HIGH,
            );
            d.storage_mode = StorageMode::Private;
            let queue = device.new_command_queue(4).expect("a queue");
            // Each round's texture may take the memory the round before gave back.
            for round in 0..4 {
                for usage in [TextureUsage::SHADER_READ, TextureUsage::empty()] {
                    let what = format!("{name}: round {round}, usage {usage:?}");
                    let ok = |result: Result<(), crate::Error>| {
                        result.unwrap_or_else(|error| panic!("{what}: {error}"))
                    };
                    d.usage = usage;
                    let texture = (device.new_texture_for_views(&d))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    let mut buffers = Buffers::sized(&device, 1 << 20);
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut blit = (command_buffer.blit_command_encoder())
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    let mut read_back = Vec::new();
                    for written in [false, true] {
                        for (option, texel, bytes) in planes {
                            let row = texel * u64::from(WIDE);
                            let layout = BufferLayout {
                                offset: 0,
                                bytes_per_row: row,
                                bytes_per_image: row * u64::from(HIGH),
                            };
                            if written {
                                let from = buffers.of(&device, bytes);
                                ok(blit.copy_from_buffer_with_options(
                                    &from,
                                    layout,
                                    whole,
                                    &texture,
                                    at([0; 3]),
                                    option,
                                ));
                            }
                            let to = buffers.of(&device, &vec![0xee; bytes.len()]);
                            ok(blit.copy_from_texture_to_buffer_with_options(
                                &texture,
                                at([0; 3]),
                                whole,
                                &to,
                                layout,
                                option,
                            ));
                            let expected = match written {
                                true => bytes.clone(),
                                false => vec![0; bytes.len()],
                            };
                            read_back.push((option, written, to, expected));
                        }
                    }
                    blit.end_encoding();
                    ran(name, &command_buffer);
                    for (option, written, to, expected) in read_back {
                        let got = bytes_of(&to);
                        let differ = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
                        assert_eq!(
                            differ,
                            0,
                            "{what}: {option:?} {}: bytes that differ of {}",
                            match written {
                                true => "written by a blit",
                                false => "of a new texture",
                            },
                            expected.len()
                        );
                    }
                }
            }
        });
    }
}
