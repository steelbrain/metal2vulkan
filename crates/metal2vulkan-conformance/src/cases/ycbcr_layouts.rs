//! `ycbcr-layouts-*`: the two-plane YCbCr formats with a chroma pair for every row of texels, read
//! in a kernel and in a draw: the 4:2:2 ones, `YCBCR10_422_2P` over `x422` and `xf22` surfaces and
//! `YCBCR8_422_2P` over `422v` and `422f` ones, whose chroma plane is halved across and not down,
//! and `YCBCR10_444_2P` over `x444` and `xf44` ones; and their `_sRGB` twins. And
//! `ycbcr-odd-sizes-*`: the 4:2:0 and 4:2:2 formats over surfaces of an odd width or height or
//! both, whose chroma planes reach one texel past the texture.
//!
//! Each row is a surface of noise codes of its own (each code of a plane, with what lies between
//! the codes of a word and past them noise too), of an even or an odd size, under a range, which
//! its OSType names, and a matrix. The runtime takes a buffer standing for the surface; the Metal
//! side lays out a real IOSurface as that buffer is ([`super::ycbcr_plane_samples`]).
//!
//! - `ycbcr-layouts-reads`: every texel, by a kernel's `read()` and by a draw's, over every
//!   surface: the 10-bit formats under every range and matrix. Metal's texel is a step of
//!   `1 / 2048`, or of `1 / 8192` through the sRGB curve, which the runtime answers exactly.
//! - `ycbcr-layouts-nearest`, `ycbcr-layouts-linear` and `ycbcr-layouts-gathers`: a kernel's
//!   samples or gathers clamped to the edge, at positions a third of a texel apart from a texel
//!   before the texture to a texel past it, and a draw's samples at the texels' centres and a texel
//!   past. A nearest sample and a gather are Metal's texels exactly; a linear sample is the
//!   device's filter of each plane, or the shader's mix of a twin's four texels, within the bound
//!   that [`Degradation::PlaneSampleConversion`] states.
//! - `ycbcr-layouts-past-*`: a kernel's samples from two texels before the texture to two past it,
//!   on both axes, under every other address mode, nearest and linear. A 4:2:0 texture clamps to
//!   its edge under the repeating and the mirroring modes and a 4:4:4 one repeats and mirrors
//!   (`ycbcr-plane-samples-*`); these ask what a 4:2:2 one does along the axis its chroma plane
//!   halves and along the axis it does not.
//!
//! - `ycbcr-odd-sizes-*`: a kernel's nearest and linear samples and gathers at those positions over
//!   each surface of an odd size, a case for each address mode. Each texel's chroma is its own to
//!   the last column and row, so a linear sample's difference is the filter's alone, no larger at
//!   the far edge than at the near one.
//!
//! # Why it cannot fault a GPU
//!
//! Surfaces of at most 1 KiB, three samplers, dispatches of at most 1,683 threads and draws of two
//! triangles, with no loop.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{Abort, Case, Handle, PlaneTexture, SamplerSpec};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::format::{ycbcr_format, YCbCrMatrix, YCbCrRange, YCbCrReads};
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, SamplerAddressMode, SamplerBorderColor, SamplerMinMagFilter,
};

use std::ops::Range;

use super::ycbcr_plane_samples::Random;

/// The kernels, which read, sample and gather a texture at positions a buffer holds, and the draws,
/// which read or sample one at their pixels.
const KERNELS: &str = "fpv_swizzled_reads";
const DRAWS: &str = "tob_renders";

/// The bytes between rows of either plane, and the chroma plane's first byte.
const ROW: u64 = 64;
const CHROMA_AT: u64 = 8 * ROW;

/// A surface: its OSType, its texture's format, its size and its matrix.
type Surface = ([u8; 4], PixelFormat, [u32; 2], YCbCrMatrix);

/// The surfaces. The first [`READ`] are read, the first [`SAMPLED`] sampled and gathered too, and
/// the first [`PAST`] past their edges; those from [`READ`] on are the odd sizes' cases'.
const SURFACES: [Surface; 30] = {
    use PixelFormat as P;
    use YCbCrMatrix::{Bt2020, Bt601, Bt709};
    [
        (*b"x422", P::YCBCR104222P, [12, 6], Bt709),
        (*b"xf44", P::YCBCR104442P, [12, 6], Bt601),
        (*b"422v", P::YCBCR84222P, [12, 6], Bt601),
        (*b"x422", P::YCBCR104222PSRGB, [12, 6], Bt601),
        (*b"xf22", P::YCBCR104222P, [13, 5], Bt2020),
        (*b"x444", P::YCBCR104442P, [7, 5], Bt2020),
        (*b"x422", P::YCBCR104222P, [7, 6], Bt601),
        (*b"xf44", P::YCBCR104442PSRGB, [13, 5], Bt709),
        (*b"x422", P::YCBCR104222P, [12, 5], Bt2020),
        (*b"xf22", P::YCBCR104222P, [12, 6], Bt601),
        (*b"xf22", P::YCBCR104222P, [3, 1], Bt709),
        (*b"x444", P::YCBCR104442P, [12, 6], Bt601),
        (*b"x444", P::YCBCR104442P, [13, 6], Bt709),
        (*b"xf44", P::YCBCR104442P, [12, 5], Bt709),
        (*b"xf44", P::YCBCR104442P, [3, 3], Bt2020),
        (*b"422f", P::YCBCR84222P, [13, 5], Bt709),
        (*b"422f", P::YCBCR84222P, [2, 6], Bt2020),
        (*b"422f", P::YCBCR84222PSRGB, [7, 5], Bt2020),
        (*b"x444", P::YCBCR104442PSRGB, [12, 6], Bt601),
        (*b"420v", P::YCBCR84202P, [13, 5], Bt601),
        (*b"420f", P::YCBCR84202P, [7, 6], Bt709),
        (*b"x420", P::YCBCR104202P, [6, 7], Bt2020),
        (*b"xf20", P::YCBCR104202P, [5, 5], Bt601),
        (*b"420f", P::RGB84202P, [7, 5], Bt601),
        (*b"x420", P::RGB104202P, [13, 7], Bt2020),
        (*b"420v", P::YCBCR84202PSRGB, [7, 5], Bt709),
        (*b"422v", P::YCBCR84222P, [13, 5], Bt709),
        (*b"422f", P::YCBCR84222P, [5, 6], Bt601),
        (*b"x422", P::YCBCR104222P, [7, 7], Bt709),
        (*b"xf22", P::YCBCR104222P, [3, 5], Bt2020),
    ]
};
const READ: usize = 19;
const SAMPLED: usize = 8;
const PAST: usize = 4;

/// How far a linear sample of a surface read converted may lie from Metal's, over noise codes, and
/// one of an `_sRGB` twin, whose texels the shader mixes by the fractions Metal takes to 256ths.
/// The first two are measured (docs/PRECISION-NOTES.md, `plane-sample-conversion`: 0.3511 the most
/// on any device, and 0.3741 over the odd sizes' surfaces, whose noise is their own).
const LINEAR_BOUND: f64 = 0.36;
const ODD_BOUND: f64 = 0.38;
const TWIN_BOUND: f64 = 1.0 / 256.0 + 1.0 / 16384.0;

/// The range `ostype` names: full of `xf..` and `...f`.
fn range_of(ostype: [u8; 4]) -> YCbCrRange {
    match ostype {
        [b'x', b'f', ..] | [.., b'f'] => YCbCrRange::Full,
        _ => YCbCrRange::Video,
    }
}

/// The name of the row of `surface`: its place, OSType, format, matrix and size.
fn named(at: usize, (ostype, format, [width, height], matrix): Surface) -> String {
    let ostype = String::from_utf8_lossy(&ostype).into_owned();
    format!("{at:02}-{ostype}-{format:?}-{matrix:?}-{width}x{height}")
}

/// The bytes of the surface at `at`: every byte noise of a generator of its own, the codes, a
/// 10-bit word's low six bits, which Metal does not read, and what lies past the planes' texels.
fn bytes(at: usize) -> Vec<u8> {
    let mut random = Random(101 + at as u64);
    (0..2 * CHROMA_AT).map(|_| random.next()).collect()
}

/// The texture over the surface at `at`.
fn texture(b: &mut Bench<'_>, at: usize) -> Result<Handle, Abort> {
    let (ostype, format, size, matrix) = SURFACES[at];
    let surface = b.buffer(&bytes(at))?;
    b.plane_texture(
        surface,
        &PlaneTexture {
            ostype: Some(ostype),
            format: format.as_raw(),
            size,
            plane: 0,
            planes: [(0, ROW), (CHROMA_AT, ROW)],
            conversion: Some((range_of(ostype), matrix)),
        },
    )
}

/// Emit at `name` what [`KERNELS`]' `entry` answers of `texture` at each of `positions`, 8 bytes
/// each and `across` a row.
fn kernel(
    b: &mut Bench<'_>,
    (name, entry): (&str, &str),
    (texture, sampler): (Handle, Option<Handle>),
    (positions, across): (Vec<u8>, u32),
) -> Result<(), Abort> {
    let threads = positions.len() as u32 / 8;
    let length = 16 * threads as usize;
    let pipeline = b.kernel(KERNELS, entry)?;
    let positions = b.buffer(&positions)?;
    let into = b.zeroed(length)?;
    let mut steps = vec![
        ComputeStep::Pipeline(pipeline),
        ComputeStep::Texture { texture, index: 0 },
    ];
    steps.extend(sampler.map(|sampler| ComputeStep::Sampler { sampler, index: 0 }));
    steps.extend(
        [into, positions]
            .into_iter()
            .zip(0..)
            .map(|(buffer, index)| ComputeStep::Buffer {
                buffer,
                offset: 0,
                index,
            }),
    );
    steps.push(ComputeStep::DispatchThreads {
        grid: [threads, 1, 1],
        threads: [64, 1, 1],
    });
    b.compute(&steps)?;
    let answered = b.read(into, length)?;
    b.shows(name, answered, Element::F32, 4 * across);
    Ok(())
}

/// Emit at `draw` what [`DRAWS`]' `entry` answers of `texture` at each pixel of a target of `size`.
fn drawn(
    b: &mut Bench<'_>,
    entry: &str,
    (texture, sampler): (Handle, Option<Handle>),
    size: [u32; 2],
) -> Result<(), Abort> {
    const FORMAT: PixelFormat = PixelFormat::RGBA32Float;
    let colors = [Some(ColorState::new(FORMAT))];
    let pipeline = b.pipeline(DRAWS, &RenderPipelineSpec::new("tob_rect", entry, &colors))?;
    let corners = b.floats(&[-1.0, -1.0, 1.0, 1.0])?;
    let target = b.target(&TargetSpec::read(FORMAT, size))?;
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(corners, 0),
        RenderStep::FragmentTexture { texture, index: 0 },
    ];
    steps.extend(sampler.map(|sampler| RenderStep::FragmentSampler { sampler, index: 0 }));
    steps.push(draw(PrimitiveType::Triangle, 6));
    let cleared = PassColor::cleared(target, [0.0; 4]);
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![cleared]).drawing(steps),
    )])?;
    b.shows_texels("draw", target, size, Element::F32, 4)
}

/// The positions a third of a texel apart from `margin` texels before a texture of `size` to
/// `margin` past it, row by row, and how many lie in a row: normalized, at texel coordinates
/// `-margin + (k + 1/2) / 3` on each axis, every third one a texel's centre.
fn positions([width, height]: [u32; 2], margin: u32) -> (Vec<u8>, u32) {
    let at =
        |k: u32, n: u32| ((-f64::from(margin) + (f64::from(k) + 0.5) / 3.0) / f64::from(n)) as f32;
    let [columns, rows] = [width, height].map(|n| 3 * (n + 2 * margin));
    let bytes = (0..rows)
        .flat_map(|j| (0..columns).map(move |i| (i, j)))
        .flat_map(|(i, j)| [at(i, width), at(j, height)])
        .flat_map(f32::to_le_bytes)
        .collect();
    (bytes, columns)
}

fn reads(b: &mut Bench<'_>) {
    for (at, surface) in SURFACES.into_iter().enumerate().take(READ) {
        b.row(&named(at, surface), |b| {
            let [width, height] = surface.2;
            let texture = texture(b, at)?;
            let texels = (0..height)
                .flat_map(|y| (0..width).flat_map(move |x| [x, y]))
                .flat_map(u32::to_le_bytes)
                .collect();
            let of = ("kernel", "fpv_swz_read");
            kernel(b, of, (texture, None), (texels, width))?;
            drawn(b, "tob_read", (texture, None), [width, height])
        });
    }
}

/// Clamped samples by `filter` of each of the surfaces sampled, in a kernel and in a draw.
fn clamped(b: &mut Bench<'_>, filter: SamplerMinMagFilter) {
    for (at, surface) in SURFACES.into_iter().enumerate().take(SAMPLED) {
        b.row(&named(at, surface), |b| {
            let [width, height] = surface.2;
            let texture = texture(b, at)?;
            let spec = SamplerSpec::filtered(filter).addressed(SamplerAddressMode::ClampToEdge);
            let through = (texture, Some(b.sampler(&spec)?));
            let of = ("kernel", "fpv_swz_sample");
            kernel(b, of, through, positions([width, height], 1))?;
            drawn(b, "tob_sample", through, [width + 1, height + 1])
        });
    }
}

fn nearest(b: &mut Bench<'_>) {
    clamped(b, SamplerMinMagFilter::Nearest);
}

fn linear(b: &mut Bench<'_>) {
    clamped(b, SamplerMinMagFilter::Linear);
}

fn gathers(b: &mut Bench<'_>) {
    for (at, surface) in SURFACES.into_iter().enumerate().take(SAMPLED) {
        b.row(&named(at, surface), |b| {
            let texture = texture(b, at)?;
            let spec = SamplerSpec::filtered(SamplerMinMagFilter::Linear)
                .addressed(SamplerAddressMode::ClampToEdge);
            let through = (texture, Some(b.sampler(&spec)?));
            // One component a surface, each of the three in turn.
            let of = [
                ("red", "fpv_swz_gather_x"),
                ("green", "fpv_swz_gather_y"),
                ("blue", "fpv_swz_gather_z"),
            ][at % 3];
            kernel(b, of, through, positions(surface.2, 1))
        });
    }
}

/// Samples past the edges under `mode` of the surfaces `of`, nearest and linear, and gathers of one
/// component a surface, each of the three in turn, where `gathers`.
fn samples_past(b: &mut Bench<'_>, of: Range<usize>, mode: SamplerAddressMode, gathers: bool) {
    let (nearest, linear) = (SamplerMinMagFilter::Nearest, SamplerMinMagFilter::Linear);
    for (at, surface) in SURFACES.into_iter().enumerate().take(of.end).skip(of.start) {
        b.row(&named(at, surface), |b| {
            let texture = texture(b, at)?;
            let gather = ["fpv_swz_gather_x", "fpv_swz_gather_y", "fpv_swz_gather_z"][at % 3];
            let kernels = [
                ("nearest", "fpv_swz_sample", nearest),
                ("linear", "fpv_swz_sample", linear),
                ("gather", gather, linear),
            ];
            for (name, entry, filter) in kernels.into_iter().take(2 + usize::from(gathers)) {
                let spec = SamplerSpec::filtered(filter)
                    .addressed(mode)
                    .bordered(SamplerBorderColor::OpaqueWhite);
                let through = (texture, Some(b.sampler(&spec)?));
                kernel(b, (name, entry), through, positions(surface.2, 2))?;
            }
            Ok(())
        });
    }
}

/// The linear samples' bounds: at the leaves `of` the row of each of `surfaces`.
fn bounds(of: &[&str], surfaces: Range<usize>) -> Vec<Allowance> {
    (SURFACES
        .into_iter()
        .enumerate()
        .take(surfaces.end)
        .skip(surfaces.start))
    .flat_map(|(at, surface)| of.iter().map(move |leaf| (at, surface, leaf)))
    .map(|(at, surface, leaf)| {
        let twin = ycbcr_format(surface.1).is_some_and(|f| f.reads == YCbCrReads::Srgb);
        Allowance::new(
            format!("case/{}/{leaf}", named(at, surface)),
            Loosening::Absolute(match (twin, at < READ) {
                (true, _) => TWIN_BOUND,
                (false, true) => LINEAR_BOUND,
                (false, false) => ODD_BOUND,
            }),
            Justification::notice(Degradation::PlaneSampleConversion),
        )
    })
    .collect()
}

/// The notes of a sample of a texture held as its planes through a sampler of the case's.
const SAMPLES: &[Degradation] = &[
    Degradation::PlaneSampleConversion,
    Degradation::PixelSamplerScaling,
];

/// The case `name` of samples past the edges.
fn past(name: &'static str, build: fn(&mut Bench<'_>)) -> Scene {
    (Scene::new(name, build).announcing(SAMPLES)).or(|| bounds(&["linear"], 0..PAST))
}

/// The case `name` of the surfaces of an odd size.
fn odd(name: &'static str, build: fn(&mut Bench<'_>)) -> Scene {
    (Scene::new(name, build).announcing(SAMPLES)).or(|| bounds(&["linear"], READ..SURFACES.len()))
}

/// The odd sizes' case under `mode`.
fn odd_sizes(b: &mut Bench<'_>, mode: SamplerAddressMode) {
    samples_past(b, READ..SURFACES.len(), mode, true);
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    /// A texture held as its planes states the note wherever it is made.
    const MADE: &[Degradation] = &[Degradation::PlaneSampleConversion];
    [
        Scene::new("ycbcr-layouts-reads", reads).announcing(MADE),
        Scene::new("ycbcr-layouts-nearest", nearest).announcing(SAMPLES),
        Scene::new("ycbcr-layouts-linear", linear)
            .announcing(SAMPLES)
            .or(|| bounds(&["kernel", "draw"], 0..SAMPLED)),
        Scene::new("ycbcr-layouts-gathers", gathers).announcing(SAMPLES),
        past("ycbcr-layouts-past-repeat", |b| {
            samples_past(b, 0..PAST, SamplerAddressMode::Repeat, false);
        }),
        past("ycbcr-layouts-past-mirror", |b| {
            samples_past(b, 0..PAST, SamplerAddressMode::MirrorRepeat, false);
        }),
        past("ycbcr-layouts-past-mirror-edge", |b| {
            samples_past(b, 0..PAST, SamplerAddressMode::MirrorClampToEdge, false);
        }),
        past("ycbcr-layouts-past-zero", |b| {
            samples_past(b, 0..PAST, SamplerAddressMode::ClampToZero, false);
        }),
        past("ycbcr-layouts-past-white", |b| {
            samples_past(b, 0..PAST, SamplerAddressMode::ClampToBorderColor, false);
        }),
        odd("ycbcr-odd-sizes-edge", |b| {
            odd_sizes(b, SamplerAddressMode::ClampToEdge);
        }),
        odd("ycbcr-odd-sizes-repeat", |b| {
            odd_sizes(b, SamplerAddressMode::Repeat);
        }),
        odd("ycbcr-odd-sizes-mirror", |b| {
            odd_sizes(b, SamplerAddressMode::MirrorRepeat);
        }),
        odd("ycbcr-odd-sizes-mirror-edge", |b| {
            odd_sizes(b, SamplerAddressMode::MirrorClampToEdge);
        }),
        odd("ycbcr-odd-sizes-zero", |b| {
            odd_sizes(b, SamplerAddressMode::ClampToZero);
        }),
        odd("ycbcr-odd-sizes-white", |b| {
            odd_sizes(b, SamplerAddressMode::ClampToBorderColor);
        }),
    ]
    .into_iter()
    .map(|scene| Box::new(scene) as Box<dyn Case>)
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal2vulkan::metal::format::plane_formats;
    use std::collections::BTreeSet;

    /// Each 10-bit format read converted is read under every range and matrix, each surface has
    /// codes of its own, its planes' rows and its chroma plane's hold what the texture reads, and
    /// the runtime holds each as its planes; odd widths and heights are among the sampled ones.
    #[test]
    fn the_surfaces_cover_the_conversions_and_hold_their_codes() {
        let mut held = BTreeSet::new();
        let mut conversions = BTreeSet::new();
        for (at, (ostype, format, [width, height], matrix)) in SURFACES.into_iter().enumerate() {
            assert!(held.insert(bytes(at)), "surface {at}");
            assert!(plane_formats(format).is_some(), "{format:?}");
            let f = ycbcr_format(format).expect("a two-plane format");
            let pairs = width.div_ceil(1 + u32::from(f.subsampling.halved()[0]));
            let unit = if f.bits == 8 { 1 } else { 2 };
            assert!(u64::from(unit * width) <= ROW && u64::from(2 * unit * pairs) <= ROW);
            assert!(u64::from(height) * ROW <= CHROMA_AT, "{format:?}");
            conversions.insert(format!("{format:?} {:?} {matrix:?}", range_of(ostype)));
        }
        for format in ["YCBCR104222P", "YCBCR104442P"] {
            let of = |c: &&String| c.starts_with(&format!("{format} "));
            assert_eq!(conversions.iter().filter(of).count(), 6, "{format}");
        }
        let odd = |axis: usize| SURFACES[..SAMPLED].iter().any(|s| s.2[axis] % 2 == 1);
        assert!(odd(0) && odd(1));
        for (_, format, size, _) in &SURFACES[READ..] {
            let halved = ycbcr_format(*format)
                .expect("a two-plane format")
                .subsampling
                .halved();
            let past = (halved.into_iter().zip(size)).any(|(halved, n)| halved && n % 2 == 1);
            assert!(
                past,
                "{format:?} {size:?}: no chroma plane past the texture"
            );
        }
    }
}
