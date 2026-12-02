//! Streams of our own, written by code (`docs/REPLAY-STREAM.md`): the replay matrix's synthetic
//! snippets, which hold nothing of any program's, and the device tests' streams of them.
//!
//! - [`video_surfaces`]: one exported surface of a 4:2:0 picture's two planes, the consumer's
//!   video route's (section 7, "Exported surfaces"), made, its planes taken, exported once, then
//!   [`VIDEO_PICTURES`] pictures of our own bytes ([`video_picture`]) landed in it, one a frame.
//!   Each frame reads the picture back through two submission parts that use the planes and
//!   checks it, and commits one command buffer that uses none of the surface: so each frame's
//!   hand-overs (`external_acquires`, `external_releases`) are those of one picture.

use super::new_runtime::VideoHandle;
use super::stream::StreamWriter;
use super::value::Value;
use sha2::{Digest, Sha256};
use std::io::{self, Write};

/// The pictures [`video_surfaces`] lands, each in a frame of its own.
pub const VIDEO_PICTURES: u64 = 3;

/// The luma plane's width and height: a picture whose height is no multiple of 16, so each plane
/// has rows of room below its own, as a coded picture's planes do.
const WIDTH: u32 = 64;
const HEIGHT: u32 = 36;

/// `MTLPixelFormatR8Unorm` and `MTLPixelFormatRG8Unorm`: the planes of an 8-bit 4:2:0 picture.
const R8_UNORM: u64 = 10;
const RG8_UNORM: u64 = 30;

/// The planes' usage, the consumer's for a video cache's planes: `MTLTextureUsageShaderRead |
/// MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView`.
const PLANE_USAGE: u64 = 0x1 | 0x4 | 0x10;

/// The consumer's pitch and start multiple for its video planes, as VA-API's imports and CUDA's
/// copies take them.
const MULTIPLE: u64 = 256;

/// `MTLResourceStorageModeShared`.
const SHARED: u64 = 0;

/// Each plane's width, height and bytes a texel, luma's then chroma's (half the luma's size each
/// way, two bytes a texel).
const PLANES: [(u32, u32, u32); 2] = [
    (WIDTH, HEIGHT, 1),
    (WIDTH.div_ceil(2), HEIGHT.div_ceil(2), 2),
];

/// The rows of room below each plane: the consumer's, up to a multiple of 64 luma rows and 32
/// chroma rows.
fn rows_below(plane: usize) -> u32 {
    let (_, height, _) = PLANES[plane];
    let coded = [64, 32][plane];
    height.next_multiple_of(coded) - height
}

/// Picture `n`'s planes, luma's then chroma's, each its texels row after row with no padding
/// (width times bytes a texel a row): our own bytes, a different pattern for each picture.
pub fn video_picture(n: u64) -> [Vec<u8>; 2] {
    std::array::from_fn(|plane| {
        let (width, height, texel) = PLANES[plane];
        let mut bytes = Vec::with_capacity((width * height * texel) as usize);
        for y in 0..height {
            for x in 0..width {
                for byte in 0..texel {
                    let (x, y, byte, at) = (x as u64, y as u64, byte as u64, plane as u64);
                    let value = x * 7 + y * 13 + n * 29 + byte * 101 + at * 53;
                    bytes.push(value as u8);
                }
            }
        }
        bytes
    })
}

/// The stream's objects.
const DEVICE: u64 = 1;
const QUEUE: u64 = 2;
const SURFACE: u64 = 3;
const LUMA: u64 = 4;
const CHROMA: u64 = 5;
/// A view of the luma plane in its own format, as the guest's textures over a plane are views.
const LUMA_VIEW: u64 = 6;
/// The Shared buffers the planes are read back into, and one no command of the surface uses.
const LUMA_READ: u64 = 7;
const CHROMA_READ: u64 = 8;
const APART: u64 = 9;

fn uints(fields: &[(&str, u64)]) -> Value {
    Value::Map(
        (fields.iter())
            .map(|&(key, value)| (key.into(), Value::Uint(value)))
            .collect(),
    )
}

/// A blit of plane `plane`'s whole extent from `texture` into `buffer`, rows packed.
fn read_back<W: Write>(
    w: &mut StreamWriter<W>,
    encoder: u64,
    texture: u64,
    plane: usize,
    buffer: u64,
) -> io::Result<()> {
    let (width, height, texel) = PLANES[plane];
    let row = u64::from(width * texel);
    let copy = [
        Value::Object(texture),
        Value::Uint(0),
        Value::Uint(0),
        uints(&[("x", 0), ("y", 0), ("z", 0)]),
        uints(&[
            ("width", u64::from(width)),
            ("height", u64::from(height)),
            ("depth", 1),
        ]),
        Value::Object(buffer),
        Value::Uint(0),
        Value::Uint(row),
        Value::Uint(row * u64::from(height)),
    ];
    let selector = "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:\
                    destinationOffset:destinationBytesPerRow:destinationBytesPerImage:";
    w.call(selector, encoder, 0, &copy, &[])
}

/// The exported-surface snippet (the module's docs), its surface of `handle`. Each frame `n`
/// (from 0) lands picture `n + 1` ([`video_picture`]), then commits command buffer `100 (n + 1)
/// + 1`, whose blit reads the luma plane through its view into a Shared buffer, cut by
/// `m2v.split` into a second part, whose blit reads the chroma plane into another; then a command
/// buffer whose blit fills a third Shared buffer, which uses none of the surface; then checks the
/// two buffers against the picture's bytes, and presents.
pub fn video_surfaces<W: Write>(w: &mut StreamWriter<W>, handle: VideoHandle) -> io::Result<()> {
    w.call("MTLCreateSystemDefaultDevice", 0, DEVICE, &[], &[])?;
    w.call("newCommandQueue", DEVICE, QUEUE, &[], &[])?;
    let planes = (0..2).map(|plane| {
        let (width, height, _) = PLANES[plane];
        let format = [R8_UNORM, RG8_UNORM][plane];
        uints(&[
            ("pixelFormat", format),
            ("width", u64::from(width)),
            ("height", u64::from(height)),
            ("usage", PLANE_USAGE),
            ("rowsBelow", u64::from(rows_below(plane))),
        ])
    });
    let spec = [
        Value::Str(handle.record_name().into()),
        Value::Uint(MULTIPLE),
        Value::Uint(MULTIPLE),
        Value::List(planes.collect()),
    ];
    w.call("m2v.newExportedSurface", DEVICE, SURFACE, &spec, &[])?;
    w.call("m2v.surfacePlane", SURFACE, LUMA, &[Value::Uint(0)], &[])?;
    w.call("m2v.surfacePlane", SURFACE, CHROMA, &[Value::Uint(1)], &[])?;
    let view = [Value::Uint(R8_UNORM)];
    w.call(
        "newTextureViewWithPixelFormat:",
        LUMA,
        LUMA_VIEW,
        &view,
        &[],
    )?;
    for (buffer, plane) in [(LUMA_READ, 0), (CHROMA_READ, 1)] {
        let (width, height, texel) = PLANES[plane];
        let length = u64::from(width * height * texel);
        let made = [Value::Uint(length), Value::Uint(SHARED)];
        w.call("newBufferWithLength:options:", DEVICE, buffer, &made, &[])?;
    }
    let made = [Value::Uint(256), Value::Uint(SHARED)];
    w.call("newBufferWithLength:options:", DEVICE, APART, &made, &[])?;
    w.call("m2v.exportSurface", SURFACE, 0, &[], &[])?;
    for n in 1..=VIDEO_PICTURES {
        let picture = video_picture(n);
        let mut data = Vec::with_capacity(2);
        for plane in &picture {
            data.push(Value::Blob(w.blob(plane)?));
        }
        w.call(
            "m2v.surfaceWritesDone",
            SURFACE,
            0,
            &[Value::List(data)],
            &[],
        )?;
        let base = 100 * n;
        let (first, part, apart) = (base + 1, base + 3, base + 5);
        w.call("commandBuffer", QUEUE, first, &[], &[])?;
        w.call("blitCommandEncoder", first, base + 2, &[], &[])?;
        read_back(w, base + 2, LUMA_VIEW, 0, LUMA_READ)?;
        w.call("endEncoding", base + 2, 0, &[], &[])?;
        w.call("m2v.split", first, part, &[], &[])?;
        w.call("blitCommandEncoder", part, base + 4, &[], &[])?;
        read_back(w, base + 4, CHROMA, 1, CHROMA_READ)?;
        w.call("endEncoding", base + 4, 0, &[], &[])?;
        w.call("commit", part, 0, &[], &[])?;
        w.call("commandBuffer", QUEUE, apart, &[], &[])?;
        w.call("blitCommandEncoder", apart, base + 6, &[], &[])?;
        let range = uints(&[("location", 0), ("length", 256)]);
        let fill = [Value::Object(APART), range, Value::Uint(n)];
        w.call("fillBuffer:range:value:", base + 6, 0, &fill, &[])?;
        w.call("endEncoding", base + 6, 0, &[], &[])?;
        w.call("commit", apart, 0, &[], &[])?;
        let sums = (picture.iter())
            .map(|plane| Value::Bytes(Sha256::digest(plane).to_vec()))
            .collect();
        let checked = [Value::Object(LUMA_READ), Value::Object(CHROMA_READ)];
        w.call(
            "m2v.check",
            0,
            0,
            &checked,
            &[("sha256", Value::List(sums))],
        )?;
        w.call("m2v.present", DEVICE, 0, &[Value::Nil], &[])?;
    }
    for object in [LUMA_VIEW, LUMA, CHROMA, SURFACE] {
        w.call("release", object, 0, &[], &[])?;
    }
    Ok(())
}
