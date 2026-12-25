//! Two-plane YCbCr textures made with a usage beside or in place of a read: what Metal makes, the
//! usage the texture answers, and what a kernel's write and a render pass through it do.
//!
//! The formats are the byte formats the runtime holds as their planes, over a full-range surface
//! of 4 by 2 texels whose rows lie 64 bytes apart: `RGB8_420_2P` and `RGB8_444_2P`, whose `read()`
//! answers the codes, and `YCBCR8_420_2P` and `YCBCR8_444_2P`, whose `read()` converts them
//! (BT.601, the surface's with no matrix attachment), over `420f` and `444f`. Each is made with
//! four usages: `ShaderRead | ShaderWrite | RenderTarget`, `ShaderWrite | RenderTarget`,
//! `RenderTarget` alone and `ShaderWrite` alone. The ten-bit `RGB10_420_2P` and `YCBCR10_420_2P`,
//! over `xf20`, are made for `ShaderRead | ShaderWrite` alone.
//!
//! A case records the make, then the texture's `usage`, then each step its usage declares, in one
//! order: a `read()` of every texel where it declares `ShaderRead`; a kernel's `write()` of every
//! texel where it declares `ShaderWrite`, read again after; and where it declares `RenderTarget`,
//! a pass that clears the texture and draws one full-screen triangle over it, read again after.
//! A step that does not answer is recorded at its site and the case carries on, so a refused write
//! leaves the pass's answer readable.
//!
//! The reads and the write are `xr_two_planes`' `float4` kernels, which name no format; the draw
//! is `rt6_samples`' `half4` fill.
//!
//! # Why it cannot fault a GPU
//!
//! One surface of at most 256 bytes, dispatches of 8 threads, one full-screen triangle into a 4 by 2
//! target, and no loop.

use crate::allowance::Allowance;
use crate::case::{
    made, probe, Abort, Bindings, Case, Handle, Input, MetalSource, PlaneTexture, Side,
};
use crate::degradation::Degradation;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
};
use crate::transcript::{Node, Observed, Sites, Value};
use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{PixelFormat, TextureUsage};

use super::extended_range_targets::{
    fixture, fixture_inputs, half_bits, not_read, program, read_layout, shader_refs, shape, FILLS,
    FILL_HALF, PLANES, READ_FLOAT, VERTEX,
};

/// The kernel that writes a `float4` to each texel.
const WRITE_FLOAT: &str = "xr2p_write_float";

/// The texture's extent in texels: even, so the chroma plane holds whole pairs.
const W: u32 = 4;
const H: u32 = 2;

/// The bytes between rows of either plane, and the chroma plane's first byte.
const ROW: u64 = 64;
const CHROMA_AT: u64 = ROW * H as u64;

/// The byte every surface byte outside a texel holds, so a write that reached past its texel
/// shows.
const PAD: u8 = 0x5a;

/// The bytes a `float4` read-back of the texture takes.
const READS: usize = (W * H * 16) as usize;

/// The range and matrix a consumer states beside a full-range surface with no matrix attachment.
const CONVERSION: (YCbCrRange, YCbCrMatrix) = (YCbCrRange::Full, YCbCrMatrix::Bt601);

/// The pass's clear colour.
const CLEAR: [f64; 4] = [0.5, 0.25, 0.75, 1.0];

/// The luma codes the surface starts with, row by row.
const LUMA: [u8; 8] = [16, 83, 150, 235, 40, 100, 200, 255];

/// The chroma pairs a 4:2:0 one starts with, `(Cb, Cr)` of the left and the right 2 by 2 block.
const CHROMA: [[u8; 2]; 2] = [[96, 160], [200, 50]];

/// The chroma pairs a 4:4:4 one starts with, one a texel, row by row.
const WHOLE_CHROMA: [[u8; 2]; 8] = [
    [96, 160],
    [200, 50],
    [30, 220],
    [128, 128],
    [70, 180],
    [250, 10],
    [110, 140],
    [60, 91],
];

/// The usages a case makes the texture with, and their names.
const USAGES: [(&str, TextureUsage); 4] = [
    (
        "read-write-target",
        TextureUsage::SHADER_READ
            .union(TextureUsage::SHADER_WRITE)
            .union(TextureUsage::RENDER_TARGET),
    ),
    (
        "write-target",
        TextureUsage::SHADER_WRITE.union(TextureUsage::RENDER_TARGET),
    ),
    ("target", TextureUsage::RENDER_TARGET),
    ("write", TextureUsage::SHADER_WRITE),
];

/// The usage the ten-bit formats are made with, and its name.
const TEN_BIT_USAGES: [(&str, TextureUsage); 1] = [(
    "read-write",
    TextureUsage::SHADER_READ.union(TextureUsage::SHADER_WRITE),
)];

/// A format, the OSType of the surface it is made over, and how that surface's planes lie.
struct Format {
    format: PixelFormat,
    ostype: [u8; 4],
    /// Whether the chroma plane is half as wide and as high as the luma plane.
    halved: bool,
    /// Whether a code is the high ten bits of a 16-bit word, else a byte.
    ten: bool,
}

/// The formats.
const FORMATS: [Format; 6] = [
    Format {
        format: PixelFormat::RGB84202P,
        ostype: *b"420f",
        halved: true,
        ten: false,
    },
    Format {
        format: PixelFormat::YCBCR84202P,
        ostype: *b"420f",
        halved: true,
        ten: false,
    },
    Format {
        format: PixelFormat::RGB84442P,
        ostype: *b"444f",
        halved: false,
        ten: false,
    },
    Format {
        format: PixelFormat::YCBCR84442P,
        ostype: *b"444f",
        halved: false,
        ten: false,
    },
    Format {
        format: PixelFormat::RGB104202P,
        ostype: *b"xf20",
        halved: true,
        ten: true,
    },
    Format {
        format: PixelFormat::YCBCR104202P,
        ostype: *b"xf20",
        halved: true,
        ten: true,
    },
];

/// One case: a format made with one usage.
pub struct TwoPlaneUsage {
    name: &'static str,
    format: &'static Format,
    usage: TextureUsage,
}

/// Every case, in a fixed order.
pub fn all() -> Vec<TwoPlaneUsage> {
    // Written out, so a case's recording file is named by something a reader can grep for.
    const NAMES: [&str; 18] = [
        "two-plane-usage-rgb8-420-read-write-target",
        "two-plane-usage-rgb8-420-write-target",
        "two-plane-usage-rgb8-420-target",
        "two-plane-usage-rgb8-420-write",
        "two-plane-usage-ycbcr8-420-read-write-target",
        "two-plane-usage-ycbcr8-420-write-target",
        "two-plane-usage-ycbcr8-420-target",
        "two-plane-usage-ycbcr8-420-write",
        "two-plane-usage-rgb8-444-read-write-target",
        "two-plane-usage-rgb8-444-write-target",
        "two-plane-usage-rgb8-444-target",
        "two-plane-usage-rgb8-444-write",
        "two-plane-usage-ycbcr8-444-read-write-target",
        "two-plane-usage-ycbcr8-444-write-target",
        "two-plane-usage-ycbcr8-444-target",
        "two-plane-usage-ycbcr8-444-write",
        "two-plane-usage-rgb10-420-read-write",
        "two-plane-usage-ycbcr10-420-read-write",
    ];
    let made = FORMATS.iter().flat_map(|format| {
        // A pass into a ten-bit format is another family's (`ycbcr_converted_targets`).
        let usages: &[_] = match format.ten {
            true => &TEN_BIT_USAGES,
            false => &USAGES,
        };
        usages.iter().map(move |(_, usage)| (format, *usage))
    });
    (NAMES.into_iter().zip(made))
        .map(|(name, (format, usage))| TwoPlaneUsage {
            name,
            format,
            usage,
        })
        .collect()
}

impl Format {
    /// The bytes one code takes.
    fn code(&self) -> usize {
        1 + usize::from(self.ten)
    }

    /// The surface's length: two luma rows, then the chroma plane's.
    fn len(&self) -> usize {
        (CHROMA_AT + ROW * if self.halved { 1 } else { u64::from(H) }) as usize
    }

    /// The surface's bytes: the luma plane's two rows, then the chroma plane's one or two, every
    /// other byte [`PAD`]. A ten-bit code is the 8-bit one four times over, in the high ten bits of
    /// its word.
    fn surface_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![PAD; self.len()];
        let mut place = |at: u64, codes: &[u8]| {
            for (code, held) in (codes.iter()).zip(bytes[at as usize..].chunks_mut(self.code())) {
                held.fill(0);
                held[self.code() - 1] = *code;
            }
        };
        for (row, codes) in (0u64..).zip(LUMA.chunks(W as usize)) {
            place(row * ROW, codes);
        }
        match self.halved {
            true => place(CHROMA_AT, CHROMA.as_flattened()),
            false => {
                for (row, codes) in (0u64..).zip(WHOLE_CHROMA.chunks(W as usize)) {
                    place(CHROMA_AT + row * ROW, codes.as_flattened());
                }
            }
        }
        bytes
    }
}

/// A texel's `(r, g, b, a)` as `RGB8_420_2P`'s channels hold a texel's codes: `Cr`, `Y`, `Cb` and
/// one, each a code over 255; each 2 by 2 block shares its chroma.
fn texel_values(luma: impl Fn(u32) -> u32, chroma: [[u32; 2]; 2]) -> Vec<[f32; 4]> {
    (0..W * H)
        .map(|texel| {
            let [cb, cr] = chroma[((texel % W) / 2) as usize];
            [cr, luma(texel), cb, 255].map(|code| code as f32 / 255.0)
        })
        .collect()
}

/// What the kernel writes to each texel.
fn written() -> Vec<u8> {
    texel_values(|texel| 20 + 30 * texel, [[70, 180], [120, 30]])
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect()
}

/// What the draw outputs at each texel, as `half`s.
fn drawn() -> Vec<u8> {
    texel_values(|texel| 50 + 25 * texel, [[30, 220], [210, 100]])
        .iter()
        .flatten()
        .map(|&x| half_bits(x))
        .flat_map(u16::to_le_bytes)
        .collect()
}

impl TwoPlaneUsage {
    /// The texture the case makes over the surface.
    fn texture(&self) -> PlaneTexture {
        PlaneTexture {
            ostype: Some(self.format.ostype),
            format: self.format.format.as_raw(),
            size: [W, H],
            plane: 0,
            planes: [(0, ROW), (CHROMA_AT, ROW)],
            conversion: Some(CONVERSION),
        }
    }

    /// The draw's pipeline: the `half4` fill into one attachment of the texture's format.
    fn pipeline<'a>(&self, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::new(VERTEX, FILL_HALF, colors)
    }

    fn reads(&self) -> bool {
        self.usage.contains(TextureUsage::SHADER_READ)
    }
    fn writes(&self) -> bool {
        self.usage.contains(TextureUsage::SHADER_WRITE)
    }
    fn renders(&self) -> bool {
        self.usage.contains(TextureUsage::RENDER_TARGET)
    }
}

/// What a read takes: the reading kernel's state, the texture, the buffer it reads into and the
/// buffer of the texture's width.
type Reading = (Handle, Handle, Handle, Handle);

/// A `read()` of every texel of the texture into the buffer, recorded at `at`, where the read
/// answers.
fn read(side: &mut dyn Side, sites: &mut Sites, at: &str, reading: Reading) {
    let (pipeline, texture, out, extent) = reading;
    let dispatched = side.dispatch_threads(
        pipeline,
        &Bindings::new(&[texture], &[out, extent]),
        &[],
        [W, H, 1],
        [W, H, 1],
    );
    let Some(command_buffer) = probe(sites, &format!("{at}/dispatch"), dispatched, |_| {
        Value::Absent
    }) else {
        return;
    };
    if probe(
        sites,
        &format!("{at}/status"),
        side.wait(command_buffer),
        Clone::clone,
    )
    .is_none()
    {
        return;
    }
    let Some(bytes) = probe(
        sites,
        &format!("{at}/read-back"),
        side.read_buffer(out, 0, READS),
        |_| Value::Absent,
    ) else {
        return;
    };
    sites.push(Node::leaf(at, Observed::bytes(bytes, read_layout(W, H))));
}

impl Case for TwoPlaneUsage {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // Metal announces nothing. A texture held as its planes states `plane-sample-conversion`
        // (`Texture::precision_note`), which the rt side announces for every texture it makes: a
        // declaration at the notices site alone, every value still compared exactly.
        let mut allowances = vec![crate::replay::notice_allowance(
            Degradation::PlaneSampleConversion.code(),
        )];
        // `rt6_samples` is a fast-math module: a pipeline that stores its `half4` fill into a
        // color attachment announces that the half output's rounding may not be Metal's, at the
        // draw. Only the notice set is loosened; every value still compares exactly.
        if self.renders() {
            allowances.push(crate::replay::notice_allowance(
                Degradation::HalfOutputFastMathBlend.code(),
            ));
        }
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = shader_refs(PLANES, &[READ_FLOAT, WRITE_FLOAT])?;
        if self.renders() {
            shaders.extend(shader_refs(FILLS, &[VERTEX, FILL_HALF])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("planes", PLANES)?;
        if self.renders() {
            inputs.extend(fixture_inputs("fills", FILLS)?);
        }
        inputs.extend([
            Input::bytes("format", &self.format.format.as_raw().to_le_bytes()),
            Input::bytes("usage", &self.usage.as_raw().to_le_bytes()),
            Input::bytes("surface:ostype", &self.format.ostype),
            Input::bytes("surface:bytes", &self.format.surface_bytes()),
            Input::bytes("buffer:written", &written()),
            Input::bytes("buffer:drawn", &drawn()),
            Input::bytes(
                "clear",
                &CLEAR
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            Input::bytes("buffer:shape", &shape(W, 1)),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let planes = fixture(PLANES, READ_FLOAT)
            .loaded()
            .map_err(|why| not_read("library/planes", why))?;
        let planes = made(sites, "library/planes", side.library(&planes.source()))?;
        let reader = made(
            sites,
            "pipeline/read",
            side.compute_pipeline(planes, READ_FLOAT),
        )?;
        let writer = made(
            sites,
            "pipeline/write",
            side.compute_pipeline(planes, WRITE_FLOAT),
        )?;
        let surface = made(sites, "surface", side.buffer(&self.format.surface_bytes()))?;
        let extent = made(sites, "buffer/shape", side.buffer(&shape(W, 1)))?;
        let out = made(sites, "buffer/reads", side.zeroed_buffer(READS))?;
        let Some(texture) = probe(
            sites,
            "texture",
            side.plane_texture_of_usage(surface, &self.texture(), self.usage),
            |_| Value::Absent,
        ) else {
            return Ok(());
        };
        probe(sites, "usage", side.texture_usage(texture), |usage| {
            Value::Uint(*usage)
        });
        let reading = (reader, texture, out, extent);
        if self.reads() {
            read(side, sites, "reads/made", reading);
        }

        if self.writes() {
            let values = made(sites, "buffer/written", side.buffer(&written()))?;
            let dispatched = side.dispatch_threads(
                writer,
                &Bindings::new(&[texture], &[values, extent]),
                &[],
                [W, H, 1],
                [W, H, 1],
            );
            let written = probe(sites, "write", dispatched, |_| Value::Absent);
            if let Some(command_buffer) = written {
                probe(
                    sites,
                    "write/status",
                    side.wait(command_buffer),
                    Clone::clone,
                );
                if self.reads() {
                    read(side, sites, "reads/written", reading);
                }
            }
        }

        if self.renders() {
            let fills = fixture(FILLS, VERTEX)
                .loaded()
                .map_err(|why| not_read("library/fills", why))?;
            let fills = made(sites, "library/fills", side.library(&fills.source()))?;
            let colors = [Some(ColorState::new(self.format.format))];
            let Some(pipeline) = probe(
                sites,
                "pipeline/render",
                side.render_pipeline(fills, &self.pipeline(&colors)),
                |_| Value::Absent,
            ) else {
                return Ok(());
            };
            let values = made(sites, "buffer/drawn", side.buffer(&drawn()))?;
            let work = vec![RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(texture, CLEAR)]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::FragmentBuffer {
                        buffer: values,
                        offset: 0,
                        index: 0,
                    },
                    RenderStep::FragmentBuffer {
                        buffer: extent,
                        offset: 0,
                        index: 1,
                    },
                    RenderStep::triangle(),
                ]),
            )];
            if let Some(outcome) = probe(sites, "render", side.render(&work), |_| Value::Absent) {
                program(sites, "program", &outcome, &work);
                if self.reads() {
                    read(side, sites, "reads/rendered", reading);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The word a case names its format by.
    fn name(format: &Format) -> &'static str {
        match format.format {
            PixelFormat::RGB84202P => "rgb8-420",
            PixelFormat::YCBCR84202P => "ycbcr8-420",
            PixelFormat::RGB84442P => "rgb8-444",
            PixelFormat::YCBCR84442P => "ycbcr8-444",
            PixelFormat::RGB104202P => "rgb10-420",
            PixelFormat::YCBCR104202P => "ycbcr10-420",
            other => unreachable!("no case of {other:?}"),
        }
    }

    /// **Metal's write reaches the texels of the 4:4:4 formats and of no other**: in each recording
    /// that reads after its write, a 4:2:0 format's texels are the ones read before it, and every
    /// texel of a 4:4:4 one is another.
    #[test]
    fn metal_wrote_the_whole_chroma_formats_alone() {
        let mut checked = 0;
        for case in all().iter().filter(|case| case.reads() && case.writes()) {
            let recorded = crate::recording::only_outcome(case.name);
            let texels = |at: &str| -> Vec<u8> {
                let node = recorded.root.child(at);
                let Some(Value::Bytes(bytes)) = node.map(|node| &node.observed.value) else {
                    panic!("{}: no texels at {at}", case.name);
                };
                bytes.clone()
            };
            let (made, written) = (texels("reads/made"), texels("reads/written"));
            let kept = (made.chunks(16).zip(written.chunks(16))).filter(|(a, b)| a == b);
            let want = if case.format.halved { W * H } else { 0 };
            assert_eq!(kept.count(), want as usize, "{}", case.name);
            checked += 1;
        }
        assert_eq!(checked, 6);
    }

    /// Each case has a name of its own, and the names say the format and the usage.
    #[test]
    fn the_cases_name_their_format_and_usage() {
        let cases = all();
        assert_eq!(cases.len(), 4 * USAGES.len() + 2 * TEN_BIT_USAGES.len());
        let names: BTreeSet<_> = cases.iter().map(|case| case.name).collect();
        assert_eq!(names.len(), cases.len());
        for case in &cases {
            let format = name(case.format);
            let (usage, _) = (USAGES.iter())
                .chain(&TEN_BIT_USAGES)
                .find(|(_, u)| *u == case.usage)
                .expect("a usage");
            assert_eq!(case.name, format!("two-plane-usage-{format}-{usage}"));
        }
    }

    /// The surface holds each texel's luma code and each pair's chroma at its place, and every
    /// other byte is the pad.
    #[test]
    fn the_surface_holds_its_codes() {
        for format in &FORMATS {
            let bytes = format.surface_bytes();
            let (code, name) = (format.code(), name(format));
            assert_eq!(bytes.len(), if format.halved { 192 } else { 256 }, "{name}");
            let held = |at: usize, codes: usize| -> Vec<u8> {
                (0..codes).map(|n| bytes[at + code * (n + 1) - 1]).collect()
            };
            assert_eq!(held(0, 4), LUMA[0..4], "{name}");
            assert_eq!(held(64, 4), LUMA[4..8], "{name}");
            let codes = match format.halved {
                true => {
                    assert_eq!(held(128, 4), CHROMA.as_flattened(), "{name}");
                    12
                }
                false => {
                    assert_eq!(held(128, 8), WHOLE_CHROMA[..4].as_flattened(), "{name}");
                    assert_eq!(held(192, 8), WHOLE_CHROMA[4..].as_flattened(), "{name}");
                    24
                }
            };
            let pads = bytes.iter().filter(|&&byte| byte == PAD).count();
            assert_eq!(pads, bytes.len() - codes * code, "{name}");
        }
    }

    /// The write and the draw give each 2 by 2 block one chroma pair, so the four texels of a
    /// block agree on what the chroma plane holds.
    #[test]
    fn a_block_shares_its_chroma() {
        for values in [
            texel_values(|texel| 20 + 30 * texel, [[70, 180], [120, 30]]),
            texel_values(|texel| 50 + 25 * texel, [[30, 220], [210, 100]]),
        ] {
            for texel in 0..(W * H) as usize {
                let first = (texel % W as usize) / 2 * 2;
                assert_eq!(values[texel][0], values[first][0]);
                assert_eq!(values[texel][2], values[first][2]);
            }
        }
    }
}
