//! Copies between a buffer and a texture whose bytes lie in the buffer where no copy command
//! reaches them (`crate::blit::Asides`): a 16-bit depth at an offset 2 past a multiple of 4, a
//! stencil at any byte, compressed blocks at an offset or with rows of no whole number of them, and
//! an image of a 3D region at an offset of no whole number of texels. On every device each region
//! lands in the texture and in the buffer byte for byte, every texel and byte around it kept, and
//! only the first columns of a depth or a stencil go through the runtime's memory, counted.

use crate::tests::command::on_device::{each_device, ran};
use crate::tests::draw::on_device::{bytes_of, Buffers};
use crate::{
    BlitOption, BufferLayout, Error, Gap, PixelFormat, StorageMode, TextureDescriptor,
    TexturePlace, TextureType, TextureUsage,
};

/// The texture's size in texel blocks, and the region's origin in it.
const WHOLE: [usize; 2] = [16, 12];
const AT: [usize; 2] = [3, 2];

/// A copy of `size` blocks of `format`, whose texel block is `block` texels a side and `bytes` long,
/// at an offset, a row stride and an image stride in a buffer, of which `asides` bytes go aside.
struct Case {
    format: PixelFormat,
    option: BlitOption,
    bytes: usize,
    block: u32,
    size: [usize; 3],
    layout: [u64; 3],
    asides: u64,
}

const fn case(
    (format, option, bytes, block): (PixelFormat, BlitOption, usize, u32),
    size: [usize; 3],
    layout: [u64; 3],
    asides: u64,
) -> Case {
    Case {
        format,
        option,
        bytes,
        block,
        size,
        layout,
        asides,
    }
}

const D16: (PixelFormat, BlitOption, usize, u32) =
    (PixelFormat::Depth16Unorm, BlitOption::None, 2, 1);
const S8: (PixelFormat, BlitOption, usize, u32) = (PixelFormat::Stencil8, BlitOption::None, 1, 1);
const BESIDE: (PixelFormat, BlitOption, usize, u32) = (
    PixelFormat::Depth32FloatStencil8,
    BlitOption::StencilFromDepthStencil,
    1,
    1,
);
const BC1: (PixelFormat, BlitOption, usize, u32) = (PixelFormat::BC1RGBA, BlitOption::None, 8, 4);
const RGBA8: (PixelFormat, BlitOption, usize, u32) =
    (PixelFormat::RGBA8Unorm, BlitOption::None, 4, 1);

const CASES: &[Case] = &[
    // The first column alone, however far apart the rows lie, one texel wide too.
    case(D16, [5, 4, 1], [2, 10, 0], 2 * 4),
    case(D16, [5, 4, 1], [6, 16, 0], 2 * 4),
    case(D16, [5, 4, 1], [202, 14, 0], 2 * 4),
    case(D16, [1, 4, 1], [2, 2, 0], 2 * 4),
    case(D16, [5, 1, 1], [2, 0, 0], 2),
    // At a multiple of 4 nothing, though every other row lies elsewhere.
    case(D16, [5, 4, 1], [4, 10, 0], 0),
    // Up to three columns of a stencil, alone and beside a depth.
    case(S8, [5, 4, 1], [1, 5, 0], 3 * 4),
    case(S8, [5, 4, 1], [2, 8, 0], 2 * 4),
    case(S8, [5, 4, 1], [7, 9, 0], 4),
    case(S8, [2, 4, 1], [1, 3, 0], 2 * 4),
    case(S8, [5, 4, 1], [8, 7, 0], 0),
    case(BESIDE, [5, 4, 1], [1, 6, 0], 3 * 4),
    case(BESIDE, [5, 4, 1], [3, 8, 0], 4),
    // Whole blocks at half a block, and rows half a block further apart.
    case(BC1, [5, 4, 1], [4, 40, 0], 8 * 5 * 4),
    case(BC1, [5, 4, 1], [8, 44, 0], 8 * 5 * 4),
    case(BC1, [5, 4, 1], [12, 60, 0], 8 * 5 * 4),
    // The second image at 2 past a whole texel, the third at one again.
    case(RGBA8, [5, 4, 3], [4, 24, 98], 4 * 5 * 4),
];

/// `len` bytes that differ from one another and by `seed`.
fn pattern(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i * 31 + i / 256 * 7 + seed * 53 + 11) as u8)
        .collect()
}

#[test]
fn every_device_copies_between_a_texture_and_a_buffer_at_any_offset_metal_takes() {
    each_device(|name, _, device| {
        let queue = device.new_command_queue(4).expect("a queue");
        let counters = device.counters();
        let mut copied = 0;
        for (n, case) in CASES.iter().enumerate() {
            let what = format!(
                "{name}: {:?} {:?} at {:?}",
                case.format, case.size, case.layout
            );
            let [width, height, images] = case.size;
            let texture_type = match images {
                1 => TextureType::Type2D,
                _ => TextureType::Type3D,
            };
            let [across, down] = WHOLE;
            let mut d = TextureDescriptor::new(
                texture_type,
                case.format,
                across as u32 * case.block,
                down as u32 * case.block,
            );
            d.depth = images as u32;
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            let texture = match device.new_texture_for_views(&d) {
                Ok(texture) => texture,
                Err(Error::Unsupported(Gap::TextureFormat { .. })) if case.block > 1 => {
                    println!("{what}: no such texture on this device");
                    continue;
                }
                Err(error) => panic!("{what}: {error}"),
            };
            let ok = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{what}: {error}"))
            };
            let bytes = case.bytes;
            let mut buffers = Buffers::new(&device);
            let whole = pattern(across * down * images * bytes, n);
            let [offset, row, image] = case.layout.map(|bytes| bytes as usize);
            // Past the region's last byte, which nothing writes.
            let len = offset + image * (images - 1) + row * (height - 1) + width * bytes + 16;
            let source = pattern(len, n + 100);
            let into = buffers.of(&device, &whole);
            let part = buffers.of(&device, &source);
            let all = buffers.of(&device, &vec![0xee; whole.len()]);
            let out = buffers.of(&device, &vec![0xee; len]);
            let place = |[x, y]: [usize; 2]| TexturePlace {
                slice: 0,
                level: 0,
                origin: [x as u32 * case.block, y as u32 * case.block, 0],
            };
            let tight = BufferLayout {
                offset: 0,
                bytes_per_row: (across * bytes) as u64,
                bytes_per_image: (across * down * bytes) as u64,
            };
            let layout = BufferLayout {
                offset: case.layout[0],
                bytes_per_row: case.layout[1],
                bytes_per_image: case.layout[2],
            };
            let texels = |[width, height]: [usize; 2]| {
                [
                    width as u32 * case.block,
                    height as u32 * case.block,
                    images as u32,
                ]
            };
            let (region, option) = (texels([width, height]), case.option);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer
                .blit_command_encoder()
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            ok(blit.copy_from_buffer_with_options(
                &into,
                tight,
                texels(WHOLE),
                &texture,
                place([0; 2]),
                option,
            ));
            ok(blit.copy_from_buffer_with_options(
                &part,
                layout,
                region,
                &texture,
                place(AT),
                option,
            ));
            ok(blit.copy_from_texture_to_buffer_with_options(
                &texture,
                place([0; 2]),
                texels(WHOLE),
                &all,
                tight,
                option,
            ));
            ok(blit.copy_from_texture_to_buffer_with_options(
                &texture,
                place(AT),
                region,
                &out,
                layout,
                option,
            ));
            blit.end_encoding();
            ran(name, &command_buffer);
            // Each row of the region: its first byte in the texture's tight bytes and in the
            // buffer.
            let rows = || {
                (0..images).flat_map(move |z| {
                    (0..height).map(move |y| {
                        let texel = (z * down + AT[1] + y) * across + AT[0];
                        (texel * bytes, offset + z * image + y * row)
                    })
                })
            };
            let len = width * bytes;
            let (mut texture_after, mut buffer_after) = (whole, vec![0xee; source.len()]);
            for (at, from) in rows() {
                texture_after[at..at + len].copy_from_slice(&source[from..from + len]);
                buffer_after[from..from + len].copy_from_slice(&source[from..from + len]);
            }
            assert_eq!(bytes_of(&all), texture_after, "{what}: into the texture");
            assert_eq!(bytes_of(&out), buffer_after, "{what}: into the buffer");
            let after = counters.metrics();
            assert_eq!(
                (
                    after.aside_copies - before.aside_copies,
                    after.aside_copy_bytes - before.aside_copy_bytes,
                ),
                (2 * u64::from(case.asides > 0), 2 * case.asides),
                "{what}: the copies with a part aside, and its bytes"
            );
            copied += 1;
        }
        println!("{name}: {copied} regions copied both ways at offsets of no copy command's");
    });
}
