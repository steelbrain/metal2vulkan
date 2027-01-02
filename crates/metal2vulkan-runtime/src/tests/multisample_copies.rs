//! A blit's copy between two multisample textures of one sample count, under a device cfg, on every
//! device of the cfg's kind: every sample of the region's texels lands at its own sample of the
//! destination's, and the texels outside the region keep theirs.
//!
//! Beside them, a view of some of a multisample array's slices as a multisample array: a kernel's
//! read through it (`unk_read_depth_ms_array`) and a copy out of it reach those slices.
//!
//! The samples go in and come out through the runtime's own save and restore of a texture's
//! contents (`Texture::import_contents`, `Texture::export_contents`), bit for bit, each sample's
//! bytes its own.

use crate::floor::DriverBug;
use crate::tests::command::on_device::{each_device, ran};
use crate::tests::draw::on_device::Buffers;
use crate::tests::skips::skipped;
use crate::tests::texture_contents::{made, refused_by_the_row, restore, save};
use crate::{
    BlitCommandEncoder, ComputePipelineDescriptor, Device, DispatchType, Error, FunctionDescriptor,
    Gap, IndexClass, Library, PixelFormat, StageSource, StorageMode, Texture, TextureDescriptor,
    TexturePlace, TextureType, TextureUsage,
};
use metal2vulkan_devtools::{engine_dir, llvm_assemble};

const WIDTH: u32 = 16;
const HEIGHT: u32 = 12;
const SAMPLES: u32 = 4;

/// The formats, each with the bytes of a sample in each of its aspects, in the contents' order.
const FORMATS: [(PixelFormat, &[usize]); 6] = [
    (PixelFormat::RGBA8Unorm, &[4]),
    (PixelFormat::RG16Unorm, &[4]),
    (PixelFormat::RGBA16Unorm, &[8]),
    (PixelFormat::Depth32Float, &[4]),
    (PixelFormat::Stencil8, &[1]),
    (PixelFormat::Depth32FloatStencil8, &[4, 1]),
];

fn has_stencil(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::Stencil8 | PixelFormat::Depth32FloatStencil8
    )
}

/// A Private render target of `format` and `slices` slices, of [`SAMPLES`] samples.
fn target(name: &str, device: &Device, format: PixelFormat, slices: u32) -> Texture {
    let ty = match slices {
        1 => TextureType::Type2DMultisample,
        _ => TextureType::Type2DMultisampleArray,
    };
    let mut d = TextureDescriptor::new(ty, format, WIDTH, HEIGHT);
    (d.storage_mode, d.sample_count) = (StorageMode::Private, SAMPLES);
    d.array_length = slices;
    d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
    (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{name}: {error}"))
}

/// Gives every sample of `texture` bytes of its own, and answers them.
fn filled(name: &str, texture: &Texture) -> Vec<u8> {
    let (info, zeros) = save(name, texture);
    let lens: Vec<usize> = zeros.iter().map(Vec::len).collect();
    let pieces = made(texture.descriptor(), &lens);
    restore(name, texture, &info, &pieces);
    pieces.concat()
}

/// One blit encoder's `copies`, committed and finished; what the first refused call answered.
fn blit(
    name: &str,
    device: &Device,
    copies: impl FnOnce(&mut BlitCommandEncoder) -> Result<(), Error>,
) -> Result<(), Error> {
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut encoder = (command_buffer.blit_command_encoder()).expect("an encoder");
    let answer = copies(&mut encoder);
    encoder.end_encoding();
    ran(name, &command_buffer);
    answer
}

const fn at(slice: u32, x: u32, y: u32) -> TexturePlace {
    TexturePlace {
        slice,
        level: 0,
        origin: [x, y, 0],
    }
}

/// `onto`'s contents once `size` texels from `from` in `source`'s are copied to `to`: of each
/// slice, each aspect's samples of `aspects` bytes, texel by texel.
fn copied(
    aspects: &[usize],
    source: &[u8],
    from: TexturePlace,
    size: [u32; 2],
    onto: &[u8],
    to: TexturePlace,
) -> Vec<u8> {
    let texels = (WIDTH * HEIGHT) as usize;
    let slice = texels * SAMPLES as usize * aspects.iter().sum::<usize>();
    let mut after = onto.to_vec();
    let mut aspect_at = 0;
    for sample in aspects {
        let texel = sample * SAMPLES as usize;
        let start = |place: TexturePlace, row: u32| {
            let [x, y, _] = place.origin;
            place.slice as usize * slice + aspect_at + ((y + row) * WIDTH + x) as usize * texel
        };
        let len = size[0] as usize * texel;
        for row in 0..size[1] {
            let (read, write) = (start(from, row), start(to, row));
            after[write..write + len].copy_from_slice(&source[read..read + len]);
        }
        aspect_at += texels * texel;
    }
    after
}

fn assert_contents(what: &str, texture: &Texture, want: &[u8]) {
    let got = save(what, texture).1.concat();
    let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
    assert!(
        got.len() == want.len() && differ == 0,
        "{what}: {differ} of {} bytes differ",
        want.len()
    );
}

/// A region of one texture into another at another place, then the whole of it, and a region of a
/// texture into itself beside it.
#[test]
fn every_device_copies_each_sample_between_multisample_textures() {
    each_device(|name, _, device| {
        for (format, aspects) in FORMATS {
            let what = &format!("{name}: {format:?}");
            let (source, destination) = (
                target(what, &device, format, 1),
                target(what, &device, format, 1),
            );
            if has_stencil(format) && refused_by_the_row(&device, what, &source) {
                continue;
            }
            let held = filled(what, &source);
            let empty = save(what, &destination).1.concat();
            let (from, size, to) = (at(0, 3, 2), [9, 5], at(0, 5, 6));
            blit(what, &device, |encoder| {
                encoder.copy_from_texture(&source, from, [size[0], size[1], 1], &destination, to)
            })
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            let want = copied(aspects, &held, from, size, &empty, to);
            assert!(want != empty, "{what}: the region holds something");
            assert_contents(&format!("{what}, a region"), &destination, &want);
            assert_contents(&format!("{what}, its source"), &source, &held);
            blit(what, &device, |encoder| {
                encoder.copy_from_texture_to_texture(&source, &destination)
            })
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            assert_contents(&format!("{what}, whole"), &destination, &held);
            let (from, size, to) = (at(0, 0, 0), [6, 4], at(0, 8, 5));
            blit(what, &device, |encoder| {
                encoder.copy_from_texture(&source, from, [size[0], size[1], 1], &source, to)
            })
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            let want = copied(aspects, &held, from, size, &held, to);
            assert_contents(&format!("{what}, within one"), &source, &want);
        }
    });
}

/// Two slices of a multisample array into the slices past the first of another, one command.
#[test]
fn every_device_copies_slices_of_a_multisample_array() {
    each_device(|name, _, device| {
        for (format, aspects) in [FORMATS[0], FORMATS[3]] {
            let what = &format!("{name}: {format:?}");
            let (source, destination) = (
                target(what, &device, format, 3),
                target(what, &device, format, 3),
            );
            let held = filled(what, &source);
            let mut want = save(what, &destination).1.concat();
            blit(what, &device, |encoder| {
                encoder.copy_from_texture_slices_and_levels(&source, 0..2, 0..1, &destination, 1, 0)
            })
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            for slice in 0..2 {
                let whole = [WIDTH, HEIGHT];
                let (from, to) = (at(slice, 0, 0), at(slice + 1, 0, 0));
                want = copied(aspects, &held, from, whole, &want, to);
            }
            assert_contents(what, &destination, &want);
        }
    });
}

/// Where the driver-bug row of multisample stencil copies applies, by a stand-in for the driver's
/// on any device, a copy between two textures with a stencil is refused, and no other's is.
#[test]
fn every_device_refuses_a_multisample_stencil_s_copy_under_the_driver_bug_row() {
    each_device(|name, _, device| {
        crate::device::lock(&device.core().stands.driver_bugs)
            .push(DriverBug::MultisampleStencilCopy);
        for (format, _) in FORMATS {
            let what = &format!("{name}: {format:?}");
            let (source, destination) = (
                target(what, &device, format, 1),
                target(what, &device, format, 1),
            );
            let answer = blit(what, &device, |encoder| {
                encoder.copy_from_texture_to_texture(&source, &destination)
            });
            match has_stencil(format) {
                true => assert!(
                    matches!(answer, Err(Error::Unsupported(Gap::TextureCopy { .. }))),
                    "{what}: {answer:?}"
                ),
                false => answer.unwrap_or_else(|error| panic!("{what}: {error}")),
            }
        }
    });
}

/// Where the driver-bug row of copies between two multisample formats applies, by a stand-in for the
/// driver's on any device, a copy between a view of a texture as another format and a texture of
/// that format is refused each way at 4 bytes a texel, as their images are of two formats; one
/// between two textures of the view's image's format is not. At 2 bytes a texel both ways are made,
/// each sample's bytes its own, but on KosmicKrisp (Mesa 26.3.1, on an Apple M3 Max), told by its
/// driver-bug row, which lays such a copy out for one sample (docs/runtime/TEXTURE-GAPS.md). No
/// copy between two formats of 4 bytes runs here.
#[test]
fn every_device_refuses_a_copy_between_two_multisample_formats_under_the_driver_bug_row() {
    each_device(|name, _, device| {
        crate::device::lock(&device.core().stands.driver_bugs)
            .push(DriverBug::MultisampleFormatCopy);
        let _grant = (device.grant_indices(IndexClass::Texture, 4096, 9))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let of = |format, usage, index: u32| {
            let mut d =
                TextureDescriptor::new(TextureType::Type2DMultisample, format, WIDTH, HEIGHT);
            (d.storage_mode, d.sample_count) = (StorageMode::Private, SAMPLES);
            d.usage = usage;
            (device.new_texture(&d, Some(4096 + index)))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        };
        let (texels, words) = (PixelFormat::RGBA8Unorm, PixelFormat::R32Uint);
        let read = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        let viewed = of(texels, read | TextureUsage::PIXEL_FORMAT_VIEW, 0);
        let ty = viewed.descriptor().texture_type;
        let view = (viewed.new_texture_view(words, ty, 0..1, 0..1, Some(4097)))
            .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
        let (own, same) = (of(words, read, 2), of(texels, read, 3));
        for (source, destination) in [(&view, &own), (&own, &view)] {
            let answer = blit(name, &device, |encoder| {
                encoder.copy_from_texture_to_texture(source, destination)
            });
            assert!(
                matches!(
                    answer,
                    Err(Error::Unsupported(Gap::TextureCopy { source, destination }))
                        if (source, destination) == (words, words)
                ),
                "{name}: {answer:?}"
            );
        }
        blit(name, &device, |encoder| {
            encoder.copy_from_texture_to_texture(&viewed, &same)
        })
        .unwrap_or_else(|error| panic!("{name}: one format: {error}"));

        let bugs = &device.core().capabilities.driver_bugs;
        if bugs.contains(&DriverBug::IndirectPatchInstances) {
            skipped(name, "KosmicKrisp copies between two formats as one sample");
            return;
        }
        let (texels, words) = (PixelFormat::RG8Unorm, PixelFormat::R16Uint);
        let viewed = of(texels, read | TextureUsage::PIXEL_FORMAT_VIEW, 4);
        let view = (viewed.new_texture_view(words, ty, 0..1, 0..1, Some(4101)))
            .unwrap_or_else(|error| panic!("{name}: the view of 2 bytes: {error}"));
        let (own, back) = (
            of(words, read, 6),
            of(texels, read | TextureUsage::PIXEL_FORMAT_VIEW, 7),
        );
        let held = filled(name, &viewed);
        blit(name, &device, |encoder| {
            encoder.copy_from_texture_to_texture(&view, &own)
        })
        .unwrap_or_else(|error| panic!("{name}: 2 bytes, out of the view: {error}"));
        assert_contents(name, &own, &held);
        let into = (back.new_texture_view(words, ty, 0..1, 0..1, Some(4104)))
            .unwrap_or_else(|error| panic!("{name}: the second view of 2 bytes: {error}"));
        blit(name, &device, |encoder| {
            encoder.copy_from_texture_to_texture(&own, &into)
        })
        .unwrap_or_else(|error| panic!("{name}: 2 bytes, into the view: {error}"));
        assert_contents(name, &back, &held);
        println!("{name}: the samples of 2-byte texels pass between two formats both ways");
    });
}

/// A view of slices 1 and 2 of a multisample array of four, as an array of two: its descriptor's
/// slices, what a kernel reads of every sample through it, and what a copy of its slices moves.
#[test]
fn every_device_views_some_slices_of_a_multisample_array() {
    let fixture = engine_dir().join("unk_read_depth_ms_array.ll");
    let library = Library::from_air(&llvm_assemble(&fixture)).expect("the library");
    each_device(|name, _, device| {
        let format = PixelFormat::Depth32Float;
        let array = target(name, &device, format, 4);
        let held = filled(name, &array);
        let slices = 1..3;
        let kind = TextureType::Type2DMultisampleArray;
        let _grant = (device.grant_indices(IndexClass::Texture, 4096, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let view = (array.new_texture_view(format, kind, 0..1, slices.clone(), Some(4096)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(view.descriptor().array_length, 2, "{name}");
        let slice = held.len() / 4;
        let want = &held[slices.start as usize * slice..slices.end as usize * slice];

        let function = library
            .function("unk_read_depth_ms_array")
            .expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = (device
            .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        // The kernel writes each sample's depth twice, read at 32- and at 16-bit coordinates.
        let mut buffers = Buffers::sized(&device, 65536);
        let read = buffers.of(&device, &vec![0xab; 2 * want.len()]);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let recorded = (encoder.set_compute_pipeline_state(&state))
            .and_then(|()| encoder.set_texture(Some(&view), 0))
            .and_then(|()| encoder.set_buffer(Some(&read), 0, 0))
            .and_then(|()| encoder.dispatch_threads([want.len() as u32 / 4, 1, 1], [64, 1, 1]));
        recorded.unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
        let contents = read.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive and as long, and no GPU work uses it.
        let got = unsafe { std::slice::from_raw_parts(contents.as_ptr(), 2 * want.len()) };
        let wrong = (want.chunks(4).zip(got.chunks(8)))
            .filter(|(want, got)| got[..4] != **want || got[4..] != **want)
            .count();
        assert_eq!(wrong, 0, "{name}: samples a read through the view misses");

        let destination = target(name, &device, format, 2);
        blit(name, &device, |encoder| {
            encoder.copy_from_texture_to_texture(&view, &destination)
        })
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_contents(name, &destination, want);
    });
}
