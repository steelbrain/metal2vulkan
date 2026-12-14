//! A block-compressed texture made with `MTLTextureUsageRenderTarget`: what a shader reads and
//! samples of it.
//!
//! Metal makes such a texture: `texture-pairs-usage-crossings` holds its answer for `BC1_RGBA` and
//! `ASTC_4x4_LDR` at usage `RenderTarget` alone. The runtime makes it too, and gives its image no
//! attachment usage (`metal::format::texture_usages`), so a device samples its blocks as it
//! samples any other texture of the format.
//!
//! [`TEXELS`] is an `ASTC_4x4_LDR` texture of 16 x 16 texels, loaded with `astc-4x4-ldr`'s seeded
//! blocks, made three times: for `ShaderRead` alone (the control), for `ShaderRead |
//! RenderTarget`, and for `Unknown` usage, which Metal answers as every usage, `RenderTarget` among
//! them. Each round records the usage the texture answers, a kernel's `read()` of every texel
//! (`format_scout`'s `scout_read_f`), and a nearest `sample()` at every texel's centre
//! (`fpv_swizzled_reads`' `fpv_swz_sample`). A venue whose device holds no ASTC block makes no
//! texture of it, and the case reads as that venue lacking it. Metal's answer (Apple M3 Max,
//! macOS 27.0.1, record job m3-max-99681): every texture is made, the usages answer 0x1, 0x5 and
//! 0x17, and the three rounds read and sample the same bytes, the control's.
//!
//! # What no case here compares: the texture as a colour attachment
//!
//! A pass that names such a texture as a colour attachment is outside Metal's contract: the
//! format's capabilities hold no colour rendering. The probe `probes/compressed_render_targets.m`
//! measured it on an Apple M3 Max (macOS 27.0.1, job m3-max-99665): plain Metal makes the render
//! encoder for a `BC1_RGBA` or an `ASTC_4x4_LDR` colour attachment, and Metal's API validation
//! says of the same pass `PixelFormat MTLPixelFormatBC1_RGBA at color attachment 0 is not color
//! renderable` (and the same of ASTC) and lets the call run in its reporting mode. What the GPU
//! then does with the texture is not defined, so no case runs that pass on Metal and none compares
//! it; the runtime refuses it (`Refusal::AttachmentFormat`).
//!
//! # Why it cannot fault a GPU
//!
//! Six dispatches of at most 256 threads over a 16 x 16 texture, with no loop.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{
    call, made, Abort, Bindings, Case, Failure, Input, MetalSource, SamplerSpec, Side,
};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::texture::{TextureRequest, Upload};
use crate::texture_query::{HeapTextureQuery, Storage};
use crate::transcript::{
    Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value,
};
use metal2vulkan::bind::AstcDecode;
use metal2vulkan::metal::{PixelFormat, SamplerMinMagFilter, TextureUsage};

/// The texels case's name.
pub const TEXELS: &str = "compressed-render-target-astc-4x4-ldr";

/// Each texture's side.
const SIDE: u32 = 16;

/// The texels of one texture.
const TEXELS_COUNT: usize = (SIDE * SIDE) as usize;

/// The bytes one `float4` texel reads back as.
const TEXEL_BYTES: usize = 16;

/// The fixture whose kernel reads a 16 x 16 texture whole, one thread a texel, and its entry.
const READ_FIXTURE: &str = "format_scout";
const READ_ENTRY: &str = "scout_read_f";

/// The fixture whose kernel samples a texture at the positions a buffer holds, and its entry.
const SAMPLE_FIXTURE: &str = "fpv_swizzled_reads";
const SAMPLE_ENTRY: &str = "fpv_swz_sample";

/// The threads in a threadgroup of the sampling dispatch.
const GROUP: u32 = 64;

/// The byte the read-back buffers hold before a dispatch.
const BLANK: u8 = 0xab;

/// The rounds of [`TEXELS`]: the name each round's sites take, and the texture's usage.
const ROUNDS: [(&str, TextureUsage); 3] = [
    ("shader-read", TextureUsage::SHADER_READ),
    (
        "shader-read-render-target",
        TextureUsage::SHADER_READ.union(TextureUsage::RENDER_TARGET),
    ),
    ("unknown", TextureUsage::UNKNOWN),
];

/// The most a linear channel of the device's own decode of an ASTC LDR block may be off Metal's
/// value, as the `compressed-texel-decode` catalogue entry states it (docs/API.md): 1/2048, plus
/// the `float` rounding of both values. `astc_textures` holds the same bound.
const DEVICE_DECODE_BOUND: f64 = 1.0 / 2048.0 + f32::EPSILON as f64 / 2.0;

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![Box::new(RenderTargetTexels)]
}

/// The blocks [`TEXELS`] loads: `astc-4x4-ldr`'s seeded round, so the control round's texels are
/// that case's.
fn astc_blocks() -> Vec<u8> {
    super::astc_textures::blocks(0, 1, [4, 4])
}

/// The upload of `bytes` into a 16 x 16 texture of 4 x 4 blocks of `block_bytes` each.
fn upload(bytes: &[u8], block_bytes: u32) -> Upload<'_> {
    Upload::level_0([SIDE, SIDE], SIDE / 4 * block_bytes, SIDE / 4, bytes)
}

/// The texture of one round of [`TEXELS`]: `ASTC_4x4_LDR`, 16 x 16 texels, shared, of `usage`,
/// loaded with the blocks.
fn texel_request<'a>(usage: TextureUsage, uploads: &'a [Upload<'a>]) -> TextureRequest<'a> {
    TextureRequest::read_2d(PixelFormat::ASTC4x4LDR.as_raw(), SIDE, SIDE)
        .used(usage)
        .loaded(uploads)
}

/// The descriptor whose texture's answered usage a round reads: the round's own, unloaded.
fn usage_query(usage: TextureUsage) -> HeapTextureQuery {
    HeapTextureQuery::texture_2d(PixelFormat::ASTC4x4LDR, [SIDE, SIDE], Storage::Shared)
        .with_usage(usage)
}

/// The positions the sampling kernel reads, row by row: each texel's centre, normalized.
fn centres() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(TEXELS_COUNT * 8);
    for y in 0..SIDE {
        for x in 0..SIDE {
            bytes.extend(((x as f32 + 0.5) / SIDE as f32).to_le_bytes());
            bytes.extend(((y as f32 + 0.5) / SIDE as f32).to_le_bytes());
        }
    }
    bytes
}

/// The nearest sampler state the sampling kernel samples through.
fn nearest() -> SamplerSpec {
    SamplerSpec::filtered(SamplerMinMagFilter::Nearest)
}

/// The layout a round's texels read back under: one row of the layout per row of texels, four
/// `float` channels a texel, so a diff names the texel and the channel.
fn layout() -> ByteLayout {
    let pitch = SIDE * 4 * 4;
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIDE, SIDE, 1],
        },
        element: Element::F32,
        row_offset: 0,
        row_elements: SIDE * 4,
        row_pitch: pitch,
        rows: SIDE,
        image_pitch: pitch * SIDE,
        images: 1,
        gaps: Gaps::Ignored,
    }
}

/// A fixture's text digests, for a case's shaders and inputs.
fn fixture_inputs(name: &'static str, entry: &'static str) -> Result<Vec<Input>, String> {
    let fixture = Fixture { name, entry };
    Ok(vec![
        Input {
            name: format!("air:{entry}"),
            digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
        },
        Input {
            name: format!("air-typed:{entry}"),
            digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
        },
    ])
}

/// [`TEXELS`].
pub struct RenderTargetTexels;

impl RenderTargetTexels {
    /// A compute pipeline of `entry` in `name`'s fixture, its library made first.
    fn pipeline(
        side: &mut dyn Side,
        sites: &mut Sites,
        name: &'static str,
        entry: &'static str,
    ) -> Result<crate::case::Handle, Abort> {
        let loaded = (Fixture { name, entry }).loaded().map_err(|why| Abort {
            at: format!("library:{name}"),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(
            sites,
            &format!("library:{name}"),
            side.library(&loaded.source()),
        )?;
        made(
            sites,
            &format!("pipeline:{entry}"),
            side.compute_pipeline(library, entry),
        )
    }
}

impl Case for RenderTargetTexels {
    fn name(&self) -> &'static str {
        TEXELS
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The device's own decode of the blocks (`compressed-texel-decode`, the texture's static
        // note) moves a linear ASTC channel by up to the catalogue's 1/2048: each round's reads and
        // samples are loosened by that and no further. A sample through the sampling fixture's
        // runtime sampler slot announces `pixel-sampler-scaling` (`crate::replay` holds why).
        let mut all = vec![
            crate::replay::notice_allowance(Degradation::CompressedTexelDecode.code()),
            crate::replay::pixel_sampler_scaling_notice(),
        ];
        for (round, _) in ROUNDS {
            for read in ["read", "sample"] {
                all.push(Allowance::new(
                    format!("case/{round}/{read}"),
                    Loosening::Absolute(DEVICE_DECODE_BOUND),
                    Justification::notice(Degradation::CompressedTexelDecode),
                ));
            }
        }
        all
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for (name, entry) in [(READ_FIXTURE, READ_ENTRY), (SAMPLE_FIXTURE, SAMPLE_ENTRY)] {
            let fixture = Fixture { name, entry };
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{name}{extension}"),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs(READ_FIXTURE, READ_ENTRY)?;
        inputs.extend(fixture_inputs(SAMPLE_FIXTURE, SAMPLE_ENTRY)?);
        let blocks = astc_blocks();
        let uploads = [upload(&blocks, AstcDecode::BLOCK_BYTES)];
        for (round, usage) in ROUNDS {
            inputs.push(Input::bytes(
                format!("texture:{round}"),
                &texel_request(usage, &uploads).words(),
            ));
            inputs.push(Input::bytes(
                format!("usage-query:{round}"),
                &usage.as_raw().to_le_bytes(),
            ));
        }
        inputs.push(Input::bytes("sampler", &nearest().words()));
        inputs.push(Input::bytes("positions", &centres()));
        inputs.push(Input::bytes("buffer:blank", &[BLANK]));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let read = Self::pipeline(side, sites, READ_FIXTURE, READ_ENTRY)?;
        let sample = Self::pipeline(side, sites, SAMPLE_FIXTURE, SAMPLE_ENTRY)?;
        let sampler = made(sites, "sampler", side.sampler(&nearest()))?;
        let positions = made(sites, "positions", side.buffer(&centres()))?;
        let blocks = astc_blocks();
        let uploads = [upload(&blocks, AstcDecode::BLOCK_BYTES)];
        let length = TEXELS_COUNT * TEXEL_BYTES;
        for (round, usage) in ROUNDS {
            let at = |site: &str| format!("{round}/{site}");
            let texture = made(
                sites,
                &at("texture"),
                side.texture(&texel_request(usage, &uploads)),
            )?;
            // The usage a texture of the round's descriptor answers. The descriptor's other
            // getters are not this case's question, and the runtime leaves three of them to its
            // consumer, so only `usage` is a site.
            let facts = call(
                sites,
                &at("usage-query"),
                side.queried_texture_facts(&usage_query(usage)),
                |facts| Value::Bool(facts.is_some()),
            )?;
            if let Some(facts) = facts {
                sites.push(Node::leaf(
                    at("usage"),
                    Observed::value(Value::Uint(facts.usage)),
                ));
            }
            let read_out = made(sites, &at("read-buffer"), side.buffer(&vec![BLANK; length]))?;
            let command_buffer = made(
                sites,
                &at("read-dispatch"),
                side.dispatch_threads(
                    read,
                    &Bindings::new(&[texture], &[read_out]),
                    &[],
                    [SIDE, SIDE, 1],
                    [SIDE, SIDE, 1],
                ),
            )?;
            call(
                sites,
                &at("read-status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let bytes = call(
                sites,
                &at("read-back"),
                side.read_buffer(read_out, 0, length),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(at("read"), Observed::bytes(bytes, layout())));
            let sample_out = made(
                sites,
                &at("sample-buffer"),
                side.buffer(&vec![BLANK; length]),
            )?;
            let samplers = [sampler];
            let command_buffer = made(
                sites,
                &at("sample-dispatch"),
                side.dispatch_threads(
                    sample,
                    &Bindings::new(&[texture], &[sample_out, positions]).sampled(&samplers),
                    &[],
                    [TEXELS_COUNT as u32, 1, 1],
                    [GROUP, 1, 1],
                ),
            )?;
            call(
                sites,
                &at("sample-status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let bytes = call(
                sites,
                &at("sample-back"),
                side.read_buffer(sample_out, 0, length),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(at("sample"), Observed::bytes(bytes, layout())));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texels case's three rounds ask the control's usage, `RenderTarget` beside it, and
    /// `Unknown`, each a distinct texture request.
    #[test]
    fn the_rounds_ask_the_control_render_target_and_unknown_usages() {
        let usages: Vec<TextureUsage> = ROUNDS.iter().map(|&(_, usage)| usage).collect();
        assert_eq!(
            usages,
            [
                TextureUsage::SHADER_READ,
                TextureUsage::SHADER_READ.union(TextureUsage::RENDER_TARGET),
                TextureUsage::UNKNOWN,
            ]
        );
        let ins = RenderTargetTexels.inputs().expect("inputs");
        let textures: std::collections::BTreeSet<String> = ins
            .iter()
            .filter(|i| i.name.starts_with("texture:"))
            .map(|i| format!("{:?}", i.digest))
            .collect();
        assert_eq!(textures.len(), ROUNDS.len());
        assert_eq!(astc_blocks().len(), 16 * AstcDecode::BLOCK_BYTES as usize);
        assert_eq!(centres().len(), TEXELS_COUNT * 8);
    }

    /// Metal's texels of every round are its decode of the blocks (`astc_textures`' decoder, the
    /// translator's model of Metal's ASTC decode), so a texture made with `RenderTarget` or
    /// `Unknown` usage reads and samples what the control does, on the recording's every run.
    #[test]
    fn every_recorded_round_reads_the_controls_texels() {
        let Ok(recording) = crate::recording::read(TEXELS) else {
            return;
        };
        let decode = AstcDecode::of(PixelFormat::ASTC4x4LDR).expect("an ASTC format");
        let want = super::super::astc_textures::decoders_texels(decode, &astc_blocks());
        let mut checked = 0usize;
        for answer in &recording.answers {
            for outcome in &answer.outcomes {
                for (round, _) in ROUNDS {
                    for read in ["read", "sample"] {
                        let node = outcome.transcript.root.child(&format!("{round}/{read}"));
                        let node = node.unwrap_or_else(|| panic!("{round}/{read}: no site"));
                        let Value::Bytes(bytes) = &node.observed.value else {
                            panic!("{round}/{read}: no bytes");
                        };
                        for (texel, want) in want.iter().enumerate() {
                            for (channel, wanted) in want.iter().enumerate() {
                                let at = texel * TEXEL_BYTES + channel * 4;
                                let word = u32::from_le_bytes(
                                    bytes[at..at + 4].try_into().expect("four bytes"),
                                );
                                assert_eq!(
                                    word,
                                    wanted.to_bits(),
                                    "{round}/{read} texel {texel} channel {channel}"
                                );
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 0);
    }
}
