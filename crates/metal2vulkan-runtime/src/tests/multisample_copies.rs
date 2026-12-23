//! A blit's copy between two multisample textures of one sample count, under a device cfg, on every
//! device of the cfg's kind: every sample of the region's texels lands at its own sample of the
//! destination's, and the texels outside the region keep theirs.
//!
//! The samples go in and come out through the runtime's own save and restore of a texture's
//! contents (`Texture::import_contents`, `Texture::export_contents`), bit for bit, each sample's
//! bytes its own.

use crate::floor::DriverBug;
use crate::tests::command::on_device::{each_device, finished};
use crate::tests::labels::Label;
use crate::tests::texture_contents::{made, refused_by_the_row, restore, save};
use crate::{
    BlitCommandEncoder, Device, Error, Gap, PixelFormat, StorageMode, Texture, TextureDescriptor,
    TexturePlace, TextureType, TextureUsage,
};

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
    command_buffer.commit().expect("a commit");
    finished(name, &command_buffer);
    assert_eq!(command_buffer.error(), None, "{name}");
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
    each_device(Label::MultisampleCopies, |name, _, device| {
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
    each_device(Label::MultisampleCopiesSlices, |name, _, device| {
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
    each_device(Label::MultisampleCopiesRow, |name, _, device| {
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
