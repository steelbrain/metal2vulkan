//! A buffer copied into the samples of a multisample colour texture and back out
//! (`copyFromBuffer:...toTexture:...` and `copyFromTexture:...toBuffer:...`), under a device cfg,
//! on every device of the cfg's kind, in Metal's layout: texel `(x, y)` of the region, sample `s`,
//! is copy unit `(x * n + s)` of row `y`, rows `bytesPerRow` apart, bit for bit (the conformance
//! rows `buffer-colour-samples-*` hold Metal's own recording). A copy through the device's own copy
//! between two images may answer another code of the same value (a NaN, a signed normalized -1),
//! which docs/runtime/BLIT-ENCODERS.md names: those comparisons are of values, and each row prints
//! how many bytes took another code.
//!
//! - [`every_device_copies_bytes_into_and_out_of_each_sample_of_a_colour_texture`]: [`ROWS`], each
//!   at 2, 4 and 8 samples where the device makes the texture: a region copied in and out between
//!   rows with bytes of their own, which are kept, as are the samples outside it; then the whole
//!   texture. A kernel reads the samples too, through another texture they are copied into.
//! - [`every_device_copies_a_slice_s_colours_through_a_view_of_it`]: an array's slices.
//! - [`every_device_copies_a_colour_under_a_plane_option_as_under_none`].
//! - [`every_device_copies_the_hosts_bytes_into_and_out_of_each_sample`]: `replaceRegion:` and
//!   `getBytes:` of a Shared texture, in the same layout.
//! - [`every_device_draws_through_its_state_after_a_colour_sample_copy`]: the copies leave a render
//!   encoder's state its own.
//! - [`a_device_with_no_fetch_tail_reads_a_colour_through_its_own_element_alone`].
//! - [`every_device_passes_a_colour_s_samples_through_an_image_of_its_own_format`]: of every colour
//!   format, with no work submitted; [`every_device_copies_colour_bytes_by_no_copy_between_two_formats`]:
//!   the same copies where the driver-bug row refuses a copy between two formats.

use crate::own::units_format;
use crate::tests::command::on_device::{each_device, each_device_with, ran};
use crate::tests::depth_stencil_route::kernel;
use crate::tests::draw::on_device::{
    bytes_of, descriptor, examples, pass, read as texels_of, state, target, texels, vertices,
    Buffers, BLACK, GREEN,
};
use crate::tests::skips::skipped;
use crate::tests::texture_contents::values as one_code;
use crate::texture::TextureObject;
use crate::{
    BlitCommandEncoder, Buffer, BufferLayout, ClearColor, Device, DeviceOptions, DispatchType,
    Error, Gap, IndexClass, Library, Limit, LoadAction, PixelFormat as Pf, PrimitiveType,
    RenderPassDescriptor, StorageMode, StoreAction, Texture, TextureBytesCause, TextureDescriptor,
    TexturePlace, TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage,
};
use metal2vulkan::metal::format::{is_depth_stencil, second_plane};
use metal2vulkan::pipeline::{SampleAspect, TexelBytes};
use metal2vulkan_devtools::{engine_dir, llvm_assemble};

/// The textures' width and height: a tight row of 2 samples of a byte each is no whole number of
/// words.
const SIZE: [u32; 2] = [13, 7];
/// Their texels.
const TEXELS: u32 = SIZE[0] * SIZE[1];
/// The region inside them: its first texel and its size.
const PART: ([u32; 2], [u32; 2]) = ([2, 1], [4, 3]);
const WHOLE: ([u32; 2], [u32; 2]) = ([0, 0], SIZE);
/// The bytes between the region's rows, and before its first, in its buffers.
const GAP: usize = 16;
/// The byte a buffer copied into holds before the copy.
const UNWRITTEN: u8 = 0xee;

/// What a row's texture is made for: rendered and read, and viewed as other formats too, or one of
/// the two alone.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Use {
    Both,
    Viewed,
    Rendered,
    Read,
}

/// A row: the format, a texel's bytes, the use, whether red and blue are swizzled, and whether the
/// image has the view the runtime's own draw writes, then the one its kernel reads.
type Row = (Pf, u32, Use, bool, [bool; 2]);

const ROWS: [Row; 21] = [
    (Pf::R8Uint, 1, Use::Both, false, [true, true]),
    (Pf::R8Uint, 1, Use::Both, true, [true, true]),
    (Pf::R8Uint, 1, Use::Rendered, false, [true, false]),
    (Pf::R8Unorm, 1, Use::Both, false, [false, false]),
    (Pf::R8Snorm, 1, Use::Both, false, [false, false]),
    (Pf::R16Uint, 2, Use::Both, false, [true, true]),
    (Pf::RG8Unorm, 2, Use::Both, false, [false, false]),
    (Pf::R16Float, 2, Use::Viewed, false, [true, true]),
    (Pf::RGBA8Unorm, 4, Use::Both, false, [false, false]),
    (Pf::RGBA8Unorm, 4, Use::Viewed, false, [true, true]),
    (Pf::RGBA8Unorm, 4, Use::Viewed, true, [true, true]),
    (Pf::RGBA8Unorm, 4, Use::Read, false, [false, false]),
    (Pf::RGBA8Unorm, 4, Use::Rendered, false, [false, false]),
    (Pf::BGRA8UnormSRGB, 4, Use::Both, false, [false, false]),
    (Pf::RGB10A2Unorm, 4, Use::Both, false, [false, false]),
    (Pf::R32Float, 4, Use::Both, false, [false, false]),
    (Pf::RGBA16Float, 8, Use::Both, false, [false, false]),
    (Pf::RGBA16Float, 8, Use::Viewed, false, [true, true]),
    (Pf::RGBA32Uint, 16, Use::Both, false, [true, true]),
    (Pf::RGBA32Float, 16, Use::Both, false, [false, false]),
    (Pf::RGBA32Float, 16, Use::Viewed, false, [true, true]),
];

/// 32-bit floats whose bits a conversion may change: zeros, denormals, one, a float outside
/// `[0, 1]`, infinities and NaNs, a signalling one among them.
const EDGES_32: [u32; 12] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x807f_ffff,
    0x3f80_0000,
    0xc000_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0x7f80_0001,
    0xffc1_2345,
    0x7f7f_ffff,
];

/// The same of 16-bit floats.
const EDGES_16: [u16; 12] = [
    0x0000, 0x8000, 0x0001, 0x83ff, 0x3c00, 0xc000, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xfe35, 0x7bff,
];

/// `units` texels' bytes, of `bytes` each, for a texture of `format`: of a float format its edges
/// over and over, else distinct bytes, every one of 256 among them where there are as many.
fn values(format: Pf, units: usize, bytes: u32, seed: usize) -> Vec<u8> {
    let len = units * bytes as usize;
    match format {
        Pf::R32Float | Pf::RGBA32Float => (seed..seed + len / 4)
            .flat_map(|i| EDGES_32[i % 12].to_le_bytes())
            .collect(),
        Pf::R16Float | Pf::RGBA16Float => (seed..seed + len / 2)
            .flat_map(|i| EDGES_16[i % 12].to_le_bytes())
            .collect(),
        _ => (0..len).map(|i| (i * 37 + i / 256 + seed) as u8).collect(),
    }
}

/// A region's layout in a buffer, `gap` bytes before its first row and between its rows.
fn layout([width, height]: [u32; 2], samples: u32, unit: u32, gap: usize) -> BufferLayout {
    let bytes_per_row = u64::from(width * samples * unit) + gap as u64;
    BufferLayout {
        offset: gap as u64,
        bytes_per_row,
        bytes_per_image: bytes_per_row * u64::from(height),
    }
}

/// Copies region `(origin, size)` of slice `slice` of `texture` between it and `buffer`, into it
/// where `into`.
fn copy(
    blit: &mut BlitCommandEncoder,
    (texture, slice): (&Texture, u32),
    (origin, size): ([u32; 2], [u32; 2]),
    (buffer, layout): (&Buffer, BufferLayout),
    into: bool,
) -> Result<(), Error> {
    let at = TexturePlace {
        slice,
        level: 0,
        origin: [origin[0], origin[1], 0],
    };
    let size = [size[0], size[1], 1];
    match into {
        true => blit.copy_from_buffer(buffer, layout, size, texture, at),
        false => blit.copy_from_texture_to_buffer(texture, at, size, buffer, layout),
    }
}

/// `bytes` of the whole texture with region `(origin, size)`'s rows replaced by those `input`
/// holds in `laid`.
fn replaced(
    mut bytes: Vec<u8>,
    (origin, size): ([u32; 2], [u32; 2]),
    (input, laid): (&[u8], BufferLayout),
    texel: usize,
) -> Vec<u8> {
    let ([x, y], [w, h]) = (origin.map(|n| n as usize), size.map(|n| n as usize));
    for row in 0..h {
        let to = ((y + row) * SIZE[0] as usize + x) * texel;
        let from = laid.offset as usize + row * laid.bytes_per_row as usize;
        bytes[to..][..w * texel].copy_from_slice(&input[from..][..w * texel]);
    }
    bytes
}

/// The bytes of `got` that are not `want`'s: each of another code of the same value of `format`.
///
/// Panics as [`exact`] where a value differs.
fn same_values(what: &str, format: Pf, got: &[u8], want: &[u8], unit: u32) -> usize {
    let [a, b] = [got, want].map(|bytes| one_code(format, bytes));
    exact(what, &a, &b, unit);
    got.iter()
        .zip(want)
        .filter(|(got, want)| got != want)
        .count()
}

/// Panics where `got` is not `want`, naming the first copy unit that differs and how many do.
fn exact(what: &str, got: &[u8], want: &[u8], unit: u32) {
    assert_eq!(got.len(), want.len(), "{what}: the bytes");
    let units = || (got.chunks(unit as usize)).zip(want.chunks(unit as usize));
    let differ = units().filter(|(got, want)| got != want).count();
    let first = units().enumerate().find(|(_, (got, want))| got != want);
    assert_eq!(
        differ, 0,
        "{what}: the units that differ, the first {first:x?}"
    );
}

/// A multisample texture's descriptor.
fn of(format: Pf, samples: u32, usage: TextureUsage) -> TextureDescriptor {
    let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIZE[0], SIZE[1]);
    (d.sample_count, d.usage, d.storage_mode) = (samples, usage, StorageMode::Private);
    d
}

/// The owned fixture `rt6_samples`' library.
fn library() -> Library {
    Library::from_air(&llvm_assemble(&engine_dir().join("rt6_samples.ll"))).expect("the library")
}

/// `row` at `samples` on `device`; `false` where the device makes no such texture.
fn runs(name: &str, device: &Device, library: &Library, row: Row, samples: u32) -> bool {
    let (format, unit, used, swizzled, views) = row;
    let what = &format!("{name}: {format:?} at {samples} samples, {used:?}, swizzled {swizzled}");
    let both = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
    let usage = match used {
        Use::Both => both,
        Use::Viewed => both | TextureUsage::PIXEL_FORMAT_VIEW,
        Use::Rendered => TextureUsage::RENDER_TARGET,
        Use::Read => TextureUsage::SHADER_READ,
    };
    let mut d = of(format, samples, usage);
    if swizzled {
        d.swizzle = TextureSwizzleChannels {
            red: TextureSwizzle::Blue,
            blue: TextureSwizzle::Red,
            ..TextureSwizzleChannels::DEFAULT
        };
    }
    let (units, held) = units_format(TexelBytes::of(unit).expect("a texel's bytes"));
    let read = TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW;
    // The format its samples pass through where its image has no view of it, and are read in here.
    let passed = device.new_texture_for_views(&of(units, samples, both));
    let made = passed.and_then(|_| device.new_texture(&d, Some(4096)));
    let texture = match made {
        Err(Error::Limit(Limit::TextureSamples { .. })) => {
            skipped(
                name,
                format_args!("{row:?} at {samples}: makes no such texture"),
            );
            return false;
        }
        made => made.unwrap_or_else(|error| panic!("{what}: {error}")),
    };
    let twin = (device.new_texture(&of(format, samples, read), Some(4097)))
        .unwrap_or_else(|error| panic!("{what}: the twin: {error}"));
    let ty = TextureType::Type2DMultisample;
    let seen = (twin.new_texture_view(units, ty, 0..1, 0..1, Some(4098)))
        .unwrap_or_else(|error| panic!("{what}: the twin's view: {error}"));
    let tail = device.core().arrays.fetch_elements > 0;
    if tail {
        let draws = texture.units_attachment(0, held).expect("an attachment");
        let reads = texture.units_element(held).expect("an element");
        assert_eq!(
            [draws.is_some(), reads.is_some()],
            views,
            "{what}: the views"
        );
    }

    let texel = (unit * samples) as usize;
    let whole = TEXELS as usize * texel;
    let (tight, spaced) = (
        layout(WHOLE.1, samples, unit, 0),
        layout(PART.1, samples, unit, GAP),
    );
    let part_len = (spaced.offset + spaced.bytes_per_image) as usize;
    let mut buffers = Buffers::sized(device, (8 * whole as u64 + 4096).next_multiple_of(65536));
    let part_in = values(format, part_len / unit as usize, unit, 11);
    let whole_in = values(format, whole / unit as usize, unit, 5);
    let sources = [&part_in, &whole_in].map(|bytes| buffers.of(device, bytes));
    let mut blank = |len| buffers.of(device, &vec![UNWRITTEN; len]);
    let [cleared, after, last] = [whole; 3].map(&mut blank);
    let part_out = blank(part_len);
    let words = unit.div_ceil(4);
    let samples_read = blank((TEXELS * samples * words * 4) as usize);

    let ok = |result: Result<(), Error>, step: &str| {
        result.unwrap_or_else(|error| panic!("{what}: {step}: {error}"))
    };
    let before = device.counters().metrics();
    let queue = device.new_command_queue(4).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    if used != Use::Read {
        let mut pass = RenderPassDescriptor::default();
        let color = &mut pass.color_attachments[0];
        color.texture = Some(texture.clone());
        (color.load_action, color.store_action) = (LoadAction::Clear, StoreAction::Store);
        color.clear_color = ClearColor {
            red: 1.0,
            green: 0.5,
            blue: 0.25,
            alpha: 0.75,
        };
        (command_buffer.render_command_encoder(&pass))
            .unwrap_or_else(|error| panic!("{what}: the clear: {error}"))
            .end_encoding();
    }
    let mut blit = command_buffer.blit_command_encoder().expect("a blit");
    let on = (&texture, 0);
    let b = &mut blit;
    ok(
        copy(b, on, WHOLE, (&cleared, tight), false),
        "the clear out",
    );
    ok(
        copy(b, on, PART, (&sources[0], spaced), true),
        "a region in",
    );
    ok(copy(b, on, WHOLE, (&after, tight), false), "the whole out");
    let (at, size) = (TexturePlace::default(), [SIZE[0], SIZE[1], 1]);
    ok(
        b.copy_from_texture(&texture, at, size, &twin, at),
        "the twin",
    );
    ok(
        copy(b, on, PART, (&part_out, spaced), false),
        "a region out",
    );
    ok(
        copy(b, on, WHOLE, (&sources[1], tight), true),
        "the whole in",
    );
    ok(copy(b, on, WHOLE, (&last, tight), false), "the last out");
    blit.end_encoding();
    let state = kernel(name, device, library, &format!("rt6_read_words{words}"));
    let mut encoder =
        (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
    ok(encoder.set_compute_pipeline_state(&state), "the kernel");
    ok(encoder.set_texture(Some(&seen), 0), "the twin's view");
    ok(encoder.set_buffer(Some(&samples_read), 0, 0), "the words");
    let shape = [SIZE[0], samples].map(u32::to_le_bytes).concat();
    ok(encoder.set_bytes(&shape, 1), "the shape");
    let threads = [SIZE[0], SIZE[1], samples];
    ok(encoder.dispatch_threadgroups(threads, [1; 3]), "the reads");
    encoder.end_encoding();
    ran(what, &command_buffer);

    let copies = device.counters().metrics().sample_copies - before.sample_copies;
    assert_eq!(copies, 6, "{what}: the copies' count");
    let cleared = bytes_of(&cleared);
    exact(
        &format!("{what}: the clear"),
        &cleared,
        &cleared[..unit as usize].repeat(whole / unit as usize),
        unit,
    );
    assert_eq!(
        cleared.iter().any(|&b| b != 0),
        used != Use::Read,
        "{what}: the clear"
    );
    // A row whose copies each view the image itself is bit for bit; the twin is the device's copy.
    let mut recoded = 0;
    let mut copied = |step: &str, got: &[u8], want: &[u8]| {
        let what = format!("{what}: {step}");
        match views {
            [true, true] => exact(&what, got, want, unit),
            _ => recoded += same_values(&what, format, got, want, unit),
        }
    };
    let want = replaced(cleared, PART, (&part_in, spaced), texel);
    copied("a region in", &bytes_of(&after), &want);
    let read: Vec<u8> = (bytes_of(&samples_read).chunks((words * 4) as usize))
        .flat_map(|words| words[..unit as usize].to_vec())
        .collect();
    let twin = format!("{what}: the samples read");
    let twin = same_values(&twin, format, &read, &want, unit);
    let mut out = vec![UNWRITTEN; part_len];
    for row in 0..PART.1[1] as usize {
        let at = GAP + row * spaced.bytes_per_row as usize;
        let row = at..at + PART.1[0] as usize * texel;
        out[row.clone()].copy_from_slice(&part_in[row]);
    }
    copied("a region out", &bytes_of(&part_out), &out);
    copied("the whole", &bytes_of(&last), &whole_in);
    println!(
        "M2V-ROW {what}: its image viewed to draw and to read {views:?}; bytes of another code of \
         the same value: {recoded}, and {twin} through the device's own copy"
    );
    true
}

#[test]
fn every_device_copies_bytes_into_and_out_of_each_sample_of_a_colour_texture() {
    let library = library();
    each_device(|name, _, device| {
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 3))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let ran = (ROWS.into_iter())
            .flat_map(|row| [2, 4, 8].map(|samples| (row, samples)))
            .filter(|&(row, samples)| runs(name, &device, &library, row, samples))
            .count();
        println!("{name}: {ran} rows ran");
    });
}

/// The texture a colour's samples pass through where its own image has no view of the bytes is of
/// that image's format, each way, and lists the unsigned integers of a texel's bytes: so the copy
/// between the two is of one format. Every colour format the device makes a multisample texture of,
/// at each usage and count; nothing is submitted.
#[test]
fn every_device_passes_a_colour_s_samples_through_an_image_of_its_own_format() {
    each_device(|name, _, device| {
        let mut ran = 0;
        for format in Pf::ALL.iter().copied() {
            if is_depth_stencil(format) || second_plane(format).is_some() {
                continue;
            }
            for (samples, usage) in [2, 4, 8].into_iter().flat_map(|samples| {
                [
                    TextureUsage::RENDER_TARGET,
                    TextureUsage::SHADER_READ,
                    TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
                ]
                .map(|usage| (samples, usage))
            }) {
                let Ok(texture) = device.new_texture_for_views(&of(format, samples, usage)) else {
                    continue;
                };
                let held: metal2vulkan::vk::Format = texture.image_format().into();
                let Some(texel) = held.block().and_then(|block| TexelBytes::of(block.size)) else {
                    continue;
                };
                for into in [false, true] {
                    let what = format!("{name}: {format:?} x{samples}, {usage:?}, into {into}");
                    let between = texture
                        .samples_between(SampleAspect::Color(texel), [3, 2, 1], into)
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    let formats = [&between, &texture].map(|t| t.image_format().as_raw());
                    assert_eq!(formats[0], formats[1], "{what}");
                    let units = units_format(texel).1;
                    let listed = between.object().image_view_formats();
                    assert!(
                        between.image_format() == units || listed.contains(&units),
                        "{what}: no view of the bytes"
                    );
                    if into {
                        let draws = between.units_attachment(0, units).expect("a view");
                        assert!(draws.is_some(), "{what}: an attachment of the bytes");
                    }
                    ran += 1;
                }
            }
        }
        println!("M2V-ROW {name}: {ran} textures between of their texture's format");
        assert!(ran > 0, "{name}: no format ran");
    });
}

/// Where the driver-bug row of copies between two formats applies, by a stand-in for the driver's
/// on any device, a colour's bytes go in and out all the same: no copy of theirs is between images
/// of two formats, which the row would refuse.
#[test]
fn every_device_copies_colour_bytes_by_no_copy_between_two_formats() {
    let library = library();
    each_device(|name, _, device| {
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 3))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        crate::device::lock(&device.core().stands.driver_bugs)
            .push(crate::floor::DriverBug::MultisampleFormatCopy);
        let ran = (ROWS.into_iter())
            .filter(|(.., used, swizzled, _)| *used == Use::Both && !swizzled)
            .filter(|&row| runs(name, &device, &library, row, 4))
            .count();
        println!("{name}: {ran} rows ran");
    });
}

#[test]
fn every_device_copies_the_hosts_bytes_into_and_out_of_each_sample() {
    use crate::{HostBytes, Refusal, Region};
    each_device(|name, _, device| {
        if !device.supports_texture_sample_count(4) {
            skipped(name, "the device makes no texture of 4 samples");
            return;
        }
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        for (format, unit) in [
            (Pf::RGBA8Unorm, 4),
            (Pf::RGBA32Uint, 16),
            (Pf::Depth32Float, 4),
            (Pf::Stencil8, 1),
        ] {
            let what = &format!("{name}: {format:?}");
            let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let mut d = of(format, 4, usage);
            d.storage_mode = StorageMode::Shared;
            d.texture_type = TextureType::Type2DMultisampleArray;
            d.array_length = 2;
            let texture = (device.new_texture(&d, Some(4096)))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let of_units = |units: usize, seed: usize| -> Vec<u8> {
                match format {
                    // Depths within `[0, 1]`, each its own.
                    Pf::Depth32Float => (0..units)
                        .flat_map(|i| (((i + seed) % 1000) as f32 / 1000.0).to_le_bytes())
                        .collect(),
                    _ => values(format, units, unit, seed),
                }
            };
            let texel = (unit * 4) as usize;
            let row = SIZE[0] as usize * texel;
            let whole = of_units(TEXELS as usize * 4, 5);
            let all = Region {
                origin: [0; 3],
                size: [SIZE[0], SIZE[1], 1],
            };
            let replace = |region, slice, bytes: &[u8], bytes_per_row| {
                let bytes = HostBytes::from(bytes);
                texture.replace_region(region, 0, slice, bytes, bytes_per_row, 0)
            };
            for slice in [0, 1] {
                (replace(all, slice, &whole, row as u64))
                    .unwrap_or_else(|error| panic!("{what}: the whole in: {error}"));
            }
            // A part of slice 1, its rows apart by more than they hold.
            let ([x, y], [w, h]) = PART;
            let part = Region {
                origin: [x, y, 0],
                size: [w, h, 1],
            };
            let spaced = layout(PART.1, 4, unit, GAP);
            let laid = BufferLayout {
                offset: 0,
                ..spaced
            };
            let len = ((h - 1) as usize) * spaced.bytes_per_row as usize + w as usize * texel;
            let input = of_units(len.div_ceil(unit as usize), 611);
            (replace(part, 1, &input[..len], spaced.bytes_per_row))
                .unwrap_or_else(|error| panic!("{what}: a part in: {error}"));
            let want = replaced(whole.clone(), PART, (&input, laid), texel);
            for (slice, want) in [(0, &whole), (1, &want)] {
                let mut got = vec![UNWRITTEN; whole.len()];
                (texture.get_bytes(&mut got, row as u64, 0, all, 0, slice))
                    .unwrap_or_else(|error| panic!("{what}: slice {slice} out: {error}"));
                exact(&format!("{what}: slice {slice}"), &got, want, unit);
            }
            let mut got = vec![UNWRITTEN; len];
            (texture.get_bytes(&mut got, spaced.bytes_per_row, 0, part, 0, 1))
                .unwrap_or_else(|error| panic!("{what}: a part out: {error}"));
            let mut out = vec![UNWRITTEN; len];
            for start in (0..h as usize).map(|at| at * spaced.bytes_per_row as usize) {
                let row = start..start + w as usize * texel;
                out[row.clone()].copy_from_slice(&input[row]);
            }
            exact(&format!("{what}: a part"), &got, &out, unit);
            assert!(
                matches!(
                    replace(all, 0, &whole, row as u64 - 1),
                    Err(Error::Refused(Refusal::TextureBytesLayout { .. }))
                ),
                "{what}: rows too close"
            );
        }
    });
}

#[test]
fn every_device_copies_a_slice_s_colours_through_a_view_of_it() {
    each_device(|name, _, device| {
        if !device.supports_texture_sample_count(4) {
            skipped(name, "the device makes no texture of 4 samples");
            return;
        }
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 2))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        for (format, unit) in [(Pf::R8Uint, 1), (Pf::BGRA8Unorm, 4)] {
            for viewed in [false, true] {
                let what = &format!("{name}: {format:?}, viewed {viewed}");
                let mut usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                if viewed {
                    usage |= TextureUsage::PIXEL_FORMAT_VIEW;
                }
                let mut d = of(format, 4, usage);
                d.texture_type = TextureType::Type2DMultisampleArray;
                d.array_length = 3;
                let array = (device.new_texture(&d, Some(4096)))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                // The view's slice 1 is the array's 2.
                let view = array
                    .new_texture_view(format, d.texture_type, 0..1, 1..3, Some(4097))
                    .unwrap_or_else(|error| panic!("{what}: the view: {error}"));
                let len = (TEXELS * 4 * unit) as usize;
                let tight = layout(WHOLE.1, 4, unit, 0);
                let mut buffers = Buffers::sized(&device, 65536);
                let inputs =
                    [3, 101, 202].map(|seed| values(format, len / unit as usize, unit, seed));
                let sources = inputs.each_ref().map(|bytes| buffers.of(&device, bytes));
                let mut blank = || buffers.of(&device, &vec![UNWRITTEN; len]);
                let (outs, through) = ([(); 3].map(|()| blank()), blank());
                let queue = device.new_command_queue(4).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = command_buffer.blit_command_encoder().expect("a blit");
                let ok = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{what}: {error}"))
                };
                for (on, source) in [(&array, 0), (&array, 1), (&view, 1)].iter().zip(&sources) {
                    ok(copy(&mut blit, *on, WHOLE, (source, tight), true));
                }
                for (slice, out) in (0..).zip(&outs) {
                    ok(copy(&mut blit, (&array, slice), WHOLE, (out, tight), false));
                }
                ok(copy(&mut blit, (&view, 0), WHOLE, (&through, tight), false));
                blit.end_encoding();
                ran(what, &command_buffer);
                for (slice, out) in outs.iter().enumerate() {
                    let what = format!("{what}: slice {slice}");
                    exact(&what, &bytes_of(out), &inputs[slice], unit);
                }
                let what = format!("{what}: slice 1 through the view");
                exact(&what, &bytes_of(&through), &inputs[1], unit);
            }
        }
    });
}

/// Plain Metal ignores a plane option of a colour format, each way (the conformance rows
/// `buffer-colour-samples-r8u-depth-option-2` and `-stencil-option-2`), of one sample too
/// (`buffer-colour-texels-r8u-depth-option` and `-stencil-option`).
#[test]
fn every_device_copies_a_colour_under_a_plane_option_as_under_none() {
    use crate::BlitOption::{
        DepthFromDepthStencil as Depth, None, StencilFromDepthStencil as Stencil,
    };
    let ways = [
        (Depth, None),
        (None, Depth),
        (Stencil, None),
        (None, Stencil),
    ];
    each_device(|name, _, device| {
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        for (at, samples) in [1, 2, 4].into_iter().enumerate() {
            if !device.supports_texture_sample_count(samples) {
                skipped(name, format_args!("no texture of {samples} samples"));
                continue;
            }
            let mut d = of(Pf::R8Uint, samples, usage);
            if samples == 1 {
                d.texture_type = TextureType::Type2D;
            }
            let texture = (device.new_texture(&d, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let len = (TEXELS * samples) as usize;
            let mut buffers = Buffers::new(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("a blit");
            let (tight, place) = (layout(WHOLE.1, samples, 1, 0), TexturePlace::default());
            let size = [SIZE[0], SIZE[1], 1];
            let copied = ways.map(|(into, out)| {
                let input = values(
                    Pf::R8Uint,
                    len,
                    1,
                    3 + 50 * at + out as usize + into as usize * 7,
                );
                let source = buffers.of(&device, &input);
                let back = buffers.of(&device, &vec![UNWRITTEN; len]);
                let ok = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {into:?}, {out:?}: {error}"))
                };
                ok(blit.copy_from_buffer_with_options(&source, tight, size, &texture, place, into));
                ok(blit.copy_from_texture_to_buffer_with_options(
                    &texture, place, size, &back, tight, out,
                ));
                (input, back)
            });
            blit.end_encoding();
            ran(name, &command_buffer);
            for ((into, out), (input, back)) in ways.iter().zip(&copied) {
                let what = format!("{name}: {samples} samples, in {into:?}, out {out:?}");
                exact(&what, &bytes_of(back), input, 1);
            }
        }
    });
}

/// Two render encoders draw the examples' top half in green through one state, with a copy of
/// colours into 4 samples and out of them in between, in one command buffer: both targets are green
/// above and black below. The copy in binds the runtime's own graphics pipeline, so the second
/// encoder's draw binds its state's again.
#[test]
fn every_device_draws_through_its_state_after_a_colour_sample_copy() {
    let library = examples();
    let d = descriptor(&library, "colored_fragment", Pf::RGBA8Unorm);
    each_device(|name, _, device| {
        if !device.supports_texture_sample_count(4) {
            skipped(name, "the device makes no texture of 4 samples");
            return;
        }
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let state = state(name, &device, &d);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let format = Pf::RGBA8Unorm;
        let input = values(format, (TEXELS * 4) as usize, 4, 7);
        let source = buffers.of(&device, &input);
        let back = buffers.of(&device, &vec![UNWRITTEN; input.len()]);
        let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        let samples = (device.new_texture(&of(format, 4, usage), Some(4096)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let targets = [(); 2].map(|()| target(&device, format, TextureUsage::RENDER_TARGET));
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let ok = |result: Result<(), Error>, step: &str| {
            result.unwrap_or_else(|error| panic!("{name}: {step}: {error}"))
        };
        let drawn = |color: &Texture| {
            let mut e = (command_buffer.render_command_encoder(&pass(color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(e.set_render_pipeline_state(&state), "the state");
            ok(e.set_vertex_buffer(Some(&positions), 0, 0), "the positions");
            ok(e.set_vertex_buffer(Some(&colors), 0, 1), "the colours");
            let triangle = PrimitiveType::Triangle;
            ok(e.draw_primitives(triangle, 0, 3, 1, 0), "the draw");
            e.end_encoding();
        };
        drawn(&targets[0]);
        let mut blit = command_buffer.blit_command_encoder().expect("a blit");
        let tight = layout(WHOLE.1, 4, 4, 0);
        for (buffer, into) in [(&source, true), (&back, false)] {
            let done = copy(&mut blit, (&samples, 0), WHOLE, (buffer, tight), into);
            ok(done, "the copy");
        }
        blit.end_encoding();
        drawn(&targets[1]);
        ran(name, &command_buffer);
        same_values(name, format, &bytes_of(&back), &input, 4);
        let want = texels(|_, y| if y < 4 { GREEN } else { BLACK });
        for (at, color) in targets.iter().enumerate() {
            assert_eq!(texels_of(color, 4), want, "{name}: target {at}'s texels");
        }
    });
}

#[test]
fn a_device_with_no_fetch_tail_reads_a_colour_through_its_own_element_alone() {
    let options = || DeviceOptions {
        fetch_elements_cap: Some(0),
        ..Default::default()
    };
    each_device_with(options, |name, _, device| {
        if !device.supports_texture_sample_count(4) {
            skipped(name, "the device makes no texture of 4 samples");
            return;
        }
        let _textures = (device.grant_indices(IndexClass::Texture, 4096, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        for (pixel_format, unit) in [(Pf::R8Uint, 1), (Pf::RGBA8Unorm, 4)] {
            let texture = (device.new_texture(&of(pixel_format, 4, usage), Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: {pixel_format:?}: {error}"));
            let input = values(pixel_format, (TEXELS * 4) as usize, unit, 9);
            let mut buffers = Buffers::new(&device);
            let source = buffers.of(&device, &input);
            let back = buffers.of(&device, &vec![UNWRITTEN; input.len()]);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("a blit");
            let tight = layout(WHOLE.1, 4, unit, 0);
            let on = (&texture, 0);
            copy(&mut blit, on, WHOLE, (&source, tight), true).expect("the copy in");
            let out = copy(&mut blit, on, WHOLE, (&back, tight), false);
            blit.end_encoding();
            ran(name, &command_buffer);
            if unit == 1 {
                out.expect("the copy out");
                exact(name, &bytes_of(&back), &input, unit);
                continue;
            }
            let cause = TextureBytesCause::MultisampleUnread;
            assert!(
                matches!(out, Err(Error::Unsupported(Gap::TextureBytes { pixel_format: of, cause: why }))
                    if of == pixel_format && why == cause),
                "{name}: {out:?}"
            );
        }
    });
}
