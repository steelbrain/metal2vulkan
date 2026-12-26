//! `bicubic-samples-of-*`: Metal's bicubic filter by the format of the texture it samples.
//!
//! What Metal does with the sum of the footprint's sixteen texels depends on the texture's format:
//! some channels clamp it, some take it as it is, and a 32-bit float format takes a bilinear sum
//! instead. `bicubic-texel-classes` compares the filter's arithmetic over one format of each class;
//! here every format is a row, of texels so far apart that the sum passes the format's range, so a
//! row of the wrong class differs by far more than arithmetic does.
//!
//! - `bicubic-samples-of-each-format`: the ordinary, packed, compressed, 8-bit sRGB, half-float and
//!   extended-range formats, each a 16 by 16 texture sampled at 64 points in and past it, held at
//!   the edge, repeated, and with a white border.
//! - `bicubic-samples-of-surfaces`: a texture over both planes of a video surface, of formats whose
//!   texels Metal converts and of formats that read as codes, and `RGB10A8_2P_XR10`, under each
//!   address mode.
//! - `bicubic-samples-of-depths`: the depth formats, one of them beside a stencil, clamped to the
//!   edge, repeated, and with a white and a black border.
//!
//! The kernels are the owned fixtures `xr_bicubic`'s and `bicubic_depths`', whose samplers are
//! constexpr. Each dispatch reads one texture and writes one buffer, with no loop.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{Abort, Case, Handle, PlaneTexture};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::format::{block_extent, YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    const FORMATS: &[Degradation] = &[
        Degradation::BicubicFilterArithmetic,
        Degradation::CompressedTexelDecode,
    ];
    const SURFACES: &[Degradation] = &[
        Degradation::BicubicFilterArithmetic,
        Degradation::PlaneSampleConversion,
    ];
    const DEPTHS: &[Degradation] = &[
        Degradation::BicubicFilterArithmetic,
        Degradation::SwizzledOpaqueBlackBorder,
    ];
    vec![
        Box::new(
            Scene::new("bicubic-samples-of-each-format", formats)
                .announcing(FORMATS)
                .or(each_bound),
        ),
        Box::new(
            Scene::new("bicubic-samples-of-surfaces", surfaces)
                .announcing(SURFACES)
                .or(surface_bounds),
        ),
        Box::new(
            Scene::new("bicubic-samples-of-depths", depths)
                .announcing(DEPTHS)
                .or(depth_bounds),
        ),
    ]
}

/// The fixture whose kernels sample.
const FIXTURE: &str = "xr_bicubic";

/// The points a dispatch samples.
const POINTS: u32 = 64;

/// [`POINTS`] normalized coordinates on a texture of `size`: sixteenths of a texel, from a texel
/// before it to a texel past it on either axis.
fn points(size: [u32; 2]) -> Vec<f32> {
    let at = |step: u32, side: u32| {
        let sixteenths = step % (16 * (side + 2));
        (sixteenths as f32 / 16.0 - 1.0) / side as f32
    };
    (0..POINTS)
        .flat_map(|n| [at(37 * n + 5, size[0]), at(53 * n + 9, size[1])])
        .collect()
}

/// The samples kernel `entry` of [`FIXTURE`] takes of `texture`, of `size`, emitted at `name`.
fn sampled(
    b: &mut Bench<'_>,
    (name, entry): (&str, &str),
    of: (Handle, [u32; 2]),
) -> Result<(), Abort> {
    sampled_by(b, (name, FIXTURE, entry), of)
}

/// The samples kernel `entry` of `fixture` takes of `texture`, of `size`, emitted at `name`.
fn sampled_by(
    b: &mut Bench<'_>,
    (name, fixture, entry): (&str, &'static str, &str),
    (texture, size): (Handle, [u32; 2]),
) -> Result<(), Abort> {
    let length = 16 * POINTS as usize;
    let points = b.floats(&points(size))?;
    let into = b.zeroed(length)?;
    let buffer = |buffer, index| ComputeStep::Buffer {
        buffer,
        offset: 0,
        index,
    };
    let steps = [
        ComputeStep::Pipeline(b.kernel(fixture, entry)?),
        ComputeStep::Texture { texture, index: 0 },
        buffer(points, 0),
        buffer(into, 1),
        ComputeStep::DispatchThreads {
            grid: [POINTS, 1, 1],
            threads: [1, 1, 1],
        },
    ];
    b.compute(&steps)?;
    let bytes = b.read(into, length)?;
    b.shows(name, bytes, Element::F32, 4);
    Ok(())
}

// ---- The bounds -----------------------------------------------------------------------------------

/// What `bicubic-filter-arithmetic` lets a sample differ by, whose texels are at most 1 in size,
/// beside the rounding of a sum in `f32`.
const FILTER: f64 = 2.5e-4;

/// The same of a format's signed codes, whose step is twice an unsigned one's.
const SIGNED: f64 = 2.0 * FILTER;

/// The same of texels below 2 whose sums Metal rounds to a `half`.
const HALVES: f64 = 1.0 / 1024.0;

/// How far one texel of an sRGB format may decode from another device's: half a code, as Metal
/// lets a decoded value lie, at the top of the scale, where a code is widest.
const DECODED: f64 = 2.4 / 1.055 / 255.0 / 2.0;

/// The same of a 5-bit or a 6-bit code, which a device may decode to the nearest of 8 bits.
const WIDENED: f64 = 1.0 / 255.0 / 2.0;

/// The bicubic filter's sixteen weights add to at most this in size, half a texel along each axis.
const WEIGHTS: f64 = 1.5625;

/// The site at `row` and `sample` may differ by `bound`, as `note` says.
fn within(row: &str, sample: &str, (bound, note): (f64, Degradation)) -> Allowance {
    Allowance::new(
        format!("case/{row}/{sample}"),
        Loosening::Absolute(bound),
        Justification::notice(note),
    )
}

/// What the note of a filter's arithmetic lets a site differ by.
const fn filtered(bound: f64) -> (f64, Degradation) {
    (bound, Degradation::BicubicFilterArithmetic)
}

// ---- Formats of one image -------------------------------------------------------------------------

/// The textures' width and height.
const SIDE: u32 = 16;

/// What a texture's bytes are.
#[derive(Clone, Copy)]
enum Texels {
    /// Noise whose every byte is 0, 255 or a value between, cut to the bits of this mask in each
    /// little-endian word: a float format's drops the bit that would make a number of 2 or more, an
    /// infinity or a NaN.
    Words(u32),
    /// Blocks of one colour each, of unsigned normalized channels.
    Voids,
    /// Blocks of one colour each, of `half` channels up to 2.
    HalfVoids,
    /// Blocks of 16 bytes of noise with the bits of `clear` clear and those of `set` set, as a
    /// block of a valid mode has them.
    Blocks { clear: u128, set: u128 },
}

/// BC7 blocks of mode 6, one subset of four 7-bit channels.
const BC7: Texels = Texels::Blocks {
    clear: 0x7f,
    set: 0x40,
};

/// The bits of a BC6H block's mode, and those of the mode of two 10-bit endpoints and no partition.
const BC6_MODE: (u128, u128) = (0x1f, 0x03);

/// Bit `bit` of the 10-bit number of `channel` (red, green, blue) at both endpoints of such a block.
const fn endpoint_bit(channel: u32, bit: u32) -> u128 {
    let first = 1 << (5 + 10 * channel + bit);
    first | first << 30
}

/// BC6H blocks of unsigned halves below 2: every endpoint's top bit is clear.
const BC6_UNSIGNED: Texels = Texels::Blocks {
    clear: BC6_MODE.0 | endpoint_bit(0, 9) | endpoint_bit(1, 9) | endpoint_bit(2, 9),
    set: BC6_MODE.1,
};

/// BC6H blocks of signed halves between -2 and 2: red and blue 0 or more, green below 0.
const BC6_SIGNED: Texels = Texels::Blocks {
    clear: BC6_MODE.0
        | endpoint_bit(0, 9)
        | endpoint_bit(0, 8)
        | endpoint_bit(2, 9)
        | endpoint_bit(2, 8),
    set: BC6_MODE.1 | endpoint_bit(1, 9) | endpoint_bit(1, 8),
};

/// The bytes a texel or a 4 by 4 block takes, and what they are.
type Layout = (u32, Texels);

const ANY: Texels = Texels::Words(u32::MAX);

/// Each format, in the order of its rows.
const FORMATS: [(PixelFormat, Layout); 51] = {
    use PixelFormat as P;
    [
        // The formats of 8 and 16 bits that `bicubic-texel-classes` takes by another of their class.
        (P::RG8Unorm, (2, ANY)),
        (P::RG8Snorm, (2, ANY)),
        (P::RG16Unorm, (4, ANY)),
        (P::BGRA8Unorm, (4, ANY)),
        (P::A8Unorm, (1, ANY)),
        (P::ARGB8Unorm, (4, ANY)),
        (P::R16Snorm, (2, ANY)),
        (P::R16Float, (2, Texels::Words(!0x4000_4000))),
        (P::RG32Float, (8, Texels::Words(!0x4000_0000))),
        // Formats of 8-bit sRGB codes.
        (P::R8UnormSRGB, (1, ANY)),
        (P::RG8UnormSRGB, (2, ANY)),
        (P::RGBA8UnormSRGB, (4, ANY)),
        (P::BGRA8UnormSRGB, (4, ANY)),
        // Packed formats.
        (P::B5G6R5Unorm, (2, ANY)),
        (P::A1BGR5Unorm, (2, ANY)),
        (P::ABGR4Unorm, (2, ANY)),
        (P::BGR5A1Unorm, (2, ANY)),
        (P::RGB10A2Unorm, (4, ANY)),
        (P::BGR10A2Unorm, (4, ANY)),
        (P::RG11B10Float, (4, Texels::Words(!0x8020_0400))),
        (P::RGB9E5Float, (4, Texels::Words(!0x8000_0000))),
        (P::R16Bfloat, (2, Texels::Words(!0x4000_4000))),
        // Extended-range formats.
        (P::BGR10XR, (4, ANY)),
        (P::BGR10XRSRGB, (4, ANY)),
        (P::BGRA10XR, (8, ANY)),
        (P::R10UnormX6, (2, ANY)),
        (P::RG10UnormX12, (4, ANY)),
        // Compressed formats.
        (P::BC1RGBA, (8, ANY)),
        (P::BC1RGBASRGB, (8, ANY)),
        (P::BC2RGBA, (16, ANY)),
        (P::BC3RGBA, (16, ANY)),
        (P::BC3RGBASRGB, (16, ANY)),
        (P::BC4RUnorm, (8, ANY)),
        (P::BC4RSnorm, (8, ANY)),
        (P::BC5RGUnorm, (16, ANY)),
        (P::BC5RGSnorm, (16, ANY)),
        (P::BC6HRGBFloat, (16, BC6_SIGNED)),
        (P::BC6HRGBUfloat, (16, BC6_UNSIGNED)),
        (P::BC7RGBAUnorm, (16, BC7)),
        (P::BC7RGBAUnormSRGB, (16, BC7)),
        (P::EACR11Unorm, (8, ANY)),
        (P::EACR11Snorm, (8, ANY)),
        (P::EACRG11Unorm, (16, ANY)),
        (P::EACRGBA8, (16, ANY)),
        (P::ETC2RGB8, (8, ANY)),
        (P::ETC2RGB8SRGB, (8, ANY)),
        (P::ETC2RGB8A1, (8, ANY)),
        (P::ASTC4x4LDR, (16, Texels::Voids)),
        (P::ASTC4x4SRGB, (16, Texels::Voids)),
        (P::ASTC4x4HDR, (16, Texels::HalfVoids)),
        (P::BGRA10XRSRGB, (8, ANY)),
    ]
};

/// `length` bytes of noise, from a generator of `seed`.
fn noise(length: usize, seed: u32) -> impl Iterator<Item = u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
    (0..length).map(move |_| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        match state >> 29 {
            0..=2 => 0,
            3..=5 => 0xff,
            _ => (state >> 16) as u8,
        }
    })
}

/// The bytes of a texture of `count` texels or blocks of `layout`.
fn bytes(count: u32, (size, texels): Layout, seed: u32) -> Vec<u8> {
    let mut bytes: Vec<u8> = noise((count * size) as usize, seed).collect();
    match texels {
        Texels::Words(mask) => {
            for (byte, kept) in bytes.iter_mut().zip(mask.to_le_bytes().into_iter().cycle()) {
                *byte &= kept;
            }
        }
        Texels::Blocks { clear, set } => {
            for block in bytes.as_chunks_mut::<16>().0 {
                for (at, byte) in block.iter_mut().enumerate() {
                    *byte = *byte & !clear.to_le_bytes()[at] | set.to_le_bytes()[at];
                }
            }
        }
        // A void extent of no bounds, then its colour: the block's second half as it is, or cut to
        // halves below 2.
        Texels::Voids | Texels::HalfVoids => {
            let half = matches!(texels, Texels::HalfVoids);
            for block in bytes.as_chunks_mut::<16>().0 {
                block[..8].fill(0xff);
                block[0] = 0xfc;
                block[1] = if half { 0xff } else { 0xfd };
                if half {
                    block[8..]
                        .iter_mut()
                        .skip(1)
                        .step_by(2)
                        .for_each(|b| *b &= 0x3f);
                }
            }
        }
    }
    bytes
}

/// The kernels each format is sampled by.
const HELD: [(&str, &str); 3] = [
    ("edge", "xrb_edge"),
    ("repeat", "xrb_repeat"),
    ("white", "xrb_white"),
];

/// How far a sample of `format` may lie from Metal's, and by which note.
fn bound(format: PixelFormat) -> (f64, Degradation) {
    use PixelFormat as P;
    // The largest difference of a decoded texel that `compressed-texel-decode` states of the
    // format's family: 4/255 of a colour, or its sRGB step.
    let decoded = match format {
        P::BC1RGBA | P::BC2RGBA => 4.0 / 255.0,
        P::BC3RGBA => 6.0 / 255.0,
        P::BC1RGBASRGB | P::BC3RGBASRGB => {
            1.0 - ((1.0 - 4.0 / 255.0 + 0.055) / 1.055_f64).powf(2.4)
        }
        P::BC4RUnorm | P::BC5RGUnorm => 7.4 / 255.0,
        P::BC4RSnorm | P::BC5RGSnorm => 0.065,
        P::ASTC4x4LDR => 1.0 / 2048.0,
        _ => 0.0,
    };
    if decoded > 0.0 {
        return (
            FILTER + WEIGHTS * decoded,
            Degradation::CompressedTexelDecode,
        );
    }
    filtered(match format {
        // Bilinear, as Metal's is.
        P::RG32Float => f64::from(f32::EPSILON),
        P::RG8Snorm | P::R16Snorm | P::EACR11Snorm => SIGNED,
        P::R16Float
        | P::RG11B10Float
        | P::RGB9E5Float
        | P::R16Bfloat
        | P::BC6HRGBFloat
        | P::BC6HRGBUfloat
        | P::ASTC4x4HDR => HALVES,
        P::R8UnormSRGB
        | P::RG8UnormSRGB
        | P::RGBA8UnormSRGB
        | P::BGRA8UnormSRGB
        | P::BC7RGBAUnormSRGB
        | P::ETC2RGB8SRGB
        | P::ASTC4x4SRGB => FILTER + WEIGHTS * DECODED,
        P::B5G6R5Unorm | P::A1BGR5Unorm | P::BGR5A1Unorm => FILTER + WEIGHTS * WIDENED,
        _ => FILTER,
    })
}

fn each_bound() -> Vec<Allowance> {
    (FORMATS.iter())
        .flat_map(|(format, _)| {
            HELD.map(|(name, _)| within(&format!("{format:?}"), name, bound(*format)))
        })
        .collect()
}

fn formats(b: &mut Bench<'_>) {
    for (seed, (format, layout)) in (1..).zip(FORMATS) {
        b.row(&format!("{format:?}"), |b| {
            let [across, down] = block_extent(format).unwrap_or([1, 1]);
            let [columns, rows] = [SIDE / across, SIDE / down];
            let bytes = bytes(columns * rows, layout, seed);
            let row_pitch = columns * layout.0;
            let uploads = [Upload::level_0([SIDE; 2], row_pitch, rows, &bytes)];
            let texture = b.texture(&TextureRequest {
                uploads: &uploads,
                ..TextureRequest::read_2d(format.as_raw(), SIDE, SIDE)
            })?;
            for kernel in HELD {
                sampled(b, kernel, (texture, [SIDE; 2]))?;
            }
            Ok(())
        });
    }
}

// ---- Textures of two planes -----------------------------------------------------------------------

/// The surfaces' width and height: both even, as a plane of half the size needs.
const PICTURE: [u32; 2] = [12, 6];

/// The bytes between rows of either plane.
const ROW: u32 = 64;

/// The kernels a texture of two planes is sampled by: each address mode, the two opaque borders, a
/// texel offset, and coordinates in texels.
const MODES: [(&str, &str); 7] = [
    ("edge", "xrb_edge"),
    ("repeat", "xrb_repeat"),
    ("mirror", "xrb_mirror"),
    ("zero", "xrb_zero"),
    ("white", "xrb_white"),
    ("offset", "xrb_edge_offset"),
    ("pixel", "xrb_pixel"),
];

/// Each video surface's OSType, the format of the texture over it, and its range, of BT.601.
const VIDEO: [([u8; 4], PixelFormat, YCbCrRange); 7] = {
    use PixelFormat as P;
    use YCbCrRange::{Full, Video};
    [
        (*b"420v", P::YCBCR84202P, Video),
        (*b"420f", P::YCBCR84202P, Full),
        (*b"444f", P::YCBCR84442P, Full),
        (*b"xf20", P::YCBCR104202P, Full),
        (*b"420f", P::RGB84202P, Full),
        (*b"444f", P::RGB84442P, Full),
        (*b"xf20", P::RGB104202P, Full),
    ]
};

/// The row of a video surface of `ostype` read as `format`.
fn video_row(ostype: [u8; 4], format: PixelFormat) -> String {
    let name: String = ostype.map(char::from).iter().collect();
    format!("{format:?}-{name}")
}

fn surface_bounds() -> Vec<Allowance> {
    let rows = VIDEO.map(|(ostype, format, _)| video_row(ostype, format));
    (rows.iter().map(String::as_str))
        .chain(["RGB10A82PXR10"])
        .flat_map(|row| MODES.map(|(name, _)| within(row, name, filtered(FILTER))))
        .collect()
}

fn surfaces(b: &mut Bench<'_>) {
    for (seed, (ostype, format, range)) in (100..).zip(VIDEO) {
        b.row(&video_row(ostype, format), |b| {
            let chroma = ROW * PICTURE[1];
            // A 10-bit code is the high bits of its word: the low six are clear.
            let ten = matches!(&ostype, b"xf20");
            let mask = if ten { 0xffc0_ffc0 } else { u32::MAX };
            let bytes = bytes(chroma * 2, (1, Texels::Words(mask)), seed);
            let buffer = b.buffer(&bytes)?;
            let texture = b.plane_texture(
                buffer,
                &PlaneTexture {
                    ostype: Some(ostype),
                    format: format.as_raw(),
                    size: PICTURE,
                    plane: 0,
                    planes: [(0, ROW.into()), (chroma.into(), ROW.into())],
                    conversion: Some((range, YCbCrMatrix::Bt601)),
                },
            )?;
            for kernel in MODES {
                sampled(b, kernel, (texture, PICTURE))?;
            }
            Ok(())
        });
    }
    // Its alpha plane has no bytes a host's copy reaches: a draw a texel writes both planes, each a
    // code of the colours and of the alpha.
    b.row("RGB10A82PXR10", |b| {
        let format = PixelFormat::RGB10A82PXR10;
        let codes: Vec<u8> = noise((SIDE * SIDE * 4) as usize, 99).collect();
        let mut colors = vec![0.0_f32; (SIDE * SIDE * COLOR / 4) as usize];
        for (color, code) in colors
            .as_chunks_mut::<{ COLOR as usize / 4 }>()
            .0
            .iter_mut()
            .zip(codes.as_chunks::<4>().0)
        {
            let ten = |at: usize| (f32::from(code[at]) * 4.0 - 384.0) / 510.0;
            color[..4].copy_from_slice(&[ten(0), ten(1), ten(2), f32::from(code[3]) / 255.0]);
        }
        let colors = b.floats(&colors)?;
        let pipeline = b.pipeline(
            DRAWN,
            &RenderPipelineSpec::new("qt_covers", "qt_one", &[Some(ColorState::new(format))]),
        )?;
        let texture = b.target(&TargetSpec::read(format, [SIDE; 2]))?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        for texel in 0..SIDE * SIDE {
            let [x, y] = [texel % SIDE, texel / SIDE].map(u64::from);
            steps.extend([
                RenderStep::Scissor(ScissorBox::new(x, y, 1, 1)),
                RenderStep::FragmentBuffer {
                    buffer: colors,
                    offset: u64::from(texel * COLOR),
                    index: 0,
                },
                draw(PrimitiveType::Triangle, 3),
            ]);
        }
        let color = PassColor::cleared(texture, [0.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )])?;
        for kernel in MODES {
            sampled(b, kernel, (texture, [SIDE; 2]))?;
        }
        Ok(())
    });
}

/// The fixture whose fragment function writes the first colour of a buffer.
const DRAWN: &str = "shader_programs/quiet_texels";

/// The bytes between two draws' colours: any device's offset of a constant buffer is a multiple.
const COLOR: u32 = 256;

// ---- Depth formats --------------------------------------------------------------------------------

fn depth_bounds() -> Vec<Allowance> {
    // The bilinear sums of the 32-bit formats are Metal's but for a rounding.
    [
        ("Depth16Unorm", FILTER),
        ("Depth32Float", f64::from(f32::EPSILON)),
        ("Depth32FloatStencil8", f64::from(f32::EPSILON)),
    ]
    .map(|(row, bound)| within(row, "samples", filtered(bound)))
    .into()
}

fn depths(b: &mut Bench<'_>) {
    use PixelFormat as P;
    for (seed, (format, size, plane)) in (200..).zip([
        (P::Depth16Unorm, 2, Plane::Whole),
        (P::Depth32Float, 4, Plane::Whole),
        (P::Depth32FloatStencil8, 4, Plane::Depth),
    ]) {
        b.row(&format!("{format:?}"), |b| {
            let units = noise((SIDE * SIDE) as usize, seed).map(|byte| f32::from(byte) / 255.0);
            let bytes: Vec<u8> = match size {
                2 => units
                    .flat_map(|unit| ((unit * 65535.0) as u16).to_le_bytes())
                    .collect(),
                _ => units.flat_map(f32::to_le_bytes).collect(),
            };
            let from = b.buffer(&bytes)?;
            let texture = b.texture(&TextureRequest {
                private: true,
                ..TextureRequest::read_2d(format.as_raw(), SIDE, SIDE)
            })?;
            b.render(&[RenderWork::WriteTexturePlane {
                from,
                offset: 0,
                row_pitch: size * SIDE,
                size: [SIDE; 2],
                texture,
                plane,
                at: ReadAt::BASE,
            }])?;
            sampled_by(
                b,
                ("samples", "shader_programs/bicubic_depths", "bd_points"),
                (texture, [SIDE; 2]),
            )
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal2vulkan::metal::format::ycbcr_format;

    /// Each format has a row of its own, and every video surface's chroma plane fits the rows its
    /// bytes hold.
    #[test]
    fn each_format_is_asked_once() {
        let mut formats: Vec<u32> = FORMATS.iter().map(|(f, _)| f.as_raw()).collect();
        formats.sort_unstable();
        formats.dedup();
        assert_eq!(formats.len(), FORMATS.len());
        for (_, format, _) in VIDEO {
            assert!(ycbcr_format(format).is_some(), "{format:?}");
        }
        // The widest row of codes: twelve pairs of a 4:4:4 plane, or twelve 10-bit words.
        const { assert!(24 <= ROW) };
    }
}
