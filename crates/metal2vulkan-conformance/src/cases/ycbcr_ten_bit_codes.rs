//! `RGB10_420_2P` over an `x420` and an `xf20` surface: every 10-bit luma code, read, sampled
//! nearest and gathered.
//!
//! The texels of this format are the surface's codes, red Cr, green Y and blue Cb, each over 1023.
//! The surface is 64 by 16 texels, so its luma plane holds each of the 1024 codes once, and its
//! chroma plane's pairs are noise. A code is the high ten bits of its little-endian 16-bit word, as
//! CoreVideo's 10-bit biplanar formats hold it, and here each word's low six bits are noise too, so
//! the answers say whether Metal reads them.
//!
//! The `x420` surface is of video range and carries BT.2020 as its `IOSurfaceYCbCrMatrix`; the
//! `xf20` one is of full range and carries no matrix. Both hold the same words.
//!
//! Each case runs five dispatches over its surface's texture, each a site of its own: `read`, a
//! `read()` of every texel; `nearest`, a nearest sample at every texel's centre; and `gather-x`,
//! `gather-y` and `gather-z`, a gather of the component at every texel's lower right corner, whose
//! footprint is the texel and its three neighbours to the right and below, clamped to the edge.
//! Every answer compares bit for bit.
//!
//! # Why it cannot fault a GPU
//!
//! One surface of 3,072 bytes, one sampler state and five dispatches of 1,024 threads, with no
//! loop.

use super::ycbcr_plane_samples::{
    layout, Random, BLANK, FIXTURE, GATHER_ENTRIES, GROUP, READ_ENTRY, SAMPLE_ENTRY,
};
use crate::allowance::Allowance;
use crate::case::{
    made, Abort, Bindings, Case, Failure, Input, MetalSource, PlaneTexture, SamplerSpec, Side,
};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::transcript::{Digest, Node, Observed, Sites, Value};
use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{PixelFormat, SamplerAddressMode, SamplerMinMagFilter};

/// The texture's format.
const FORMAT: PixelFormat = PixelFormat::RGB104202P;

/// The texture's extent in texels: 1024 of them.
const W: u64 = 64;
const H: u64 = 16;

/// The bytes between rows of either plane: a row's words.
const ROW: u64 = 2 * W;

/// The chroma plane's first byte.
const CHROMA_AT: u64 = ROW * H;

/// The surface buffer's length: the chroma plane's rows end it.
const LENGTH: usize = (CHROMA_AT + ROW * H / 2) as usize;

/// The seed of the chroma words and the luma words' low bits.
const SEED: u64 = 16;

/// The dispatches: each one's site, its entry, and where in its texel it samples (none for the
/// reads).
const STEPS: [(&str, &str, Option<f64>); 5] = [
    ("read", READ_ENTRY, None),
    ("nearest", SAMPLE_ENTRY, Some(0.5)),
    ("gather-x", GATHER_ENTRIES[0], Some(1.0)),
    ("gather-y", GATHER_ENTRIES[1], Some(1.0)),
    ("gather-z", GATHER_ENTRIES[2], Some(1.0)),
];

/// One case: every code over one surface.
pub struct TenBitCodes {
    name: &'static str,
    ostype: [u8; 4],
    conversion: (YCbCrRange, YCbCrMatrix),
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(TenBitCodes {
            name: "ycbcr-ten-bit-codes-x420",
            ostype: *b"x420",
            conversion: (YCbCrRange::Video, YCbCrMatrix::Bt2020),
        }),
        Box::new(TenBitCodes {
            name: "ycbcr-ten-bit-codes-xf20",
            ostype: *b"xf20",
            conversion: (YCbCrRange::Full, YCbCrMatrix::Bt601),
        }),
    ]
}

/// The luma code of texel `(x, y)`: each of the 1024 once, 389 having no factor in common with
/// 1024, so neighbours lie far apart.
fn luma(x: u64, y: u64) -> u16 {
    ((y * W + x) * 389 % 1024) as u16
}

/// The surface's bytes, both planes' words.
fn surface() -> Vec<u8> {
    let mut random = Random(SEED);
    let mut bytes = Vec::with_capacity(LENGTH);
    for y in 0..H {
        for x in 0..W {
            let word = luma(x, y) << 6 | u16::from(random.next() & 0x3f);
            bytes.extend(word.to_le_bytes());
        }
    }
    while bytes.len() < LENGTH {
        bytes.push(random.next());
    }
    bytes
}

/// What a dispatch's threads read, row by row: each texel as a `uint2`, or the point `within` of
/// the way across it on both axes as a normalized `float2`.
fn places(within: Option<f64>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((W * H * 8) as usize);
    for y in 0..H {
        for x in 0..W {
            for (at, n) in [(x, W), (y, H)] {
                match within {
                    None => bytes.extend((at as u32).to_le_bytes()),
                    Some(within) => {
                        let at = ((at as f64 + within) / n as f64) as f32;
                        bytes.extend(at.to_le_bytes());
                    }
                }
            }
        }
    }
    bytes
}

/// The sampler state: nearest, clamped to the edge.
fn sampler() -> SamplerSpec {
    SamplerSpec::filtered(SamplerMinMagFilter::Nearest).addressed(SamplerAddressMode::ClampToEdge)
}

impl Case for TenBitCodes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The texture's static note and the fixture's runtime sampler slot's
        // (`ycbcr_plane_samples`): declarations at the notices site alone.
        vec![
            crate::replay::notice_allowance(Degradation::PlaneSampleConversion.code()),
            crate::replay::pixel_sampler_scaling_notice(),
        ]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for (_, entry, _) in STEPS {
            let fixture = Fixture {
                name: FIXTURE,
                entry,
            };
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{FIXTURE}{extension}"),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture {
            name: FIXTURE,
            entry: READ_ENTRY,
        };
        let range = u8::from(self.conversion.0 == YCbCrRange::Full);
        let matrix = u8::from(self.conversion.1 == YCbCrMatrix::Bt2020);
        let mut inputs = vec![
            Input {
                name: "air:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed:kernel".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("ostype", &self.ostype),
            Input::bytes("format", &FORMAT.as_raw().to_le_bytes()),
            Input::bytes("conversion:full-range,bt2020", &[range, matrix]),
            Input::bytes("surface", &surface()),
            Input::bytes("sampler", &sampler().words()),
            Input::bytes("buffer:blank", &[BLANK]),
        ];
        for (site, _, within) in STEPS {
            inputs.push(Input::bytes(format!("places:{site}"), &places(within)));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let fixture = Fixture {
            name: FIXTURE,
            entry: READ_ENTRY,
        };
        let source = fixture.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&source.source()))?;
        let sampler = made(sites, "sampler", side.sampler(&sampler()))?;
        let surface = made(sites, "surface", side.buffer(&surface()))?;
        let texture = made(
            sites,
            "texture",
            side.plane_texture(
                surface,
                &PlaneTexture {
                    ostype: Some(self.ostype),
                    format: FORMAT.as_raw(),
                    size: [W as u32, H as u32],
                    plane: 0,
                    planes: [(0, ROW), (CHROMA_AT, ROW)],
                    conversion: Some(self.conversion),
                },
            ),
        )?;
        let length = (W * H * 16) as usize;
        for (site, entry, within) in STEPS {
            let pipeline = made(
                sites,
                &format!("pipeline/{site}"),
                side.compute_pipeline(library, entry),
            )?;
            let at = made(
                sites,
                &format!("places/{site}"),
                side.buffer(&places(within)),
            )?;
            let output = made(
                sites,
                &format!("output/{site}"),
                side.buffer(&vec![BLANK; length]),
            )?;
            let textures = [texture];
            let buffers = [output, at];
            let samplers = [sampler];
            let samplers = match within {
                None => &samplers[..0],
                Some(_) => &samplers[..],
            };
            let command_buffer = made(
                sites,
                &format!("dispatch/{site}"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::new(&textures, &buffers).sampled(samplers),
                    &[],
                    [(W * H) as u32, 1, 1],
                    [GROUP, 1, 1],
                ),
            )?;
            let status = made(sites, &format!("status/{site}"), side.wait(command_buffer))?;
            if status != Value::unit_variant("Completed") {
                return Err(Abort {
                    at: format!("status/{site}"),
                    failure: Failure::named("CommandBufferStatus", crate::diff::print(&status)),
                });
            }
            let bytes = made(
                sites,
                &format!("read-back/{site}"),
                side.read_buffer(output, 0, length),
            )?;
            sites.push(Node::leaf(
                format!("texels/{site}"),
                Observed::bytes(bytes, layout(W, H)),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The luma plane holds each of the 1024 codes once, in its words' high ten bits, and every
    /// one of the 64 values of the bits below them.
    #[test]
    fn the_luma_plane_holds_every_code_and_every_low_bit_pattern() {
        let bytes = surface();
        assert_eq!(bytes.len(), LENGTH);
        let (words, _) = bytes[..CHROMA_AT as usize].as_chunks::<2>();
        let words: Vec<u16> = words.iter().map(|&w| u16::from_le_bytes(w)).collect();
        let codes: std::collections::BTreeSet<_> = words.iter().map(|w| w >> 6).collect();
        let low: std::collections::BTreeSet<_> = words.iter().map(|w| w & 0x3f).collect();
        assert_eq!((codes.len(), low.len()), (1024, 64));
    }
}
