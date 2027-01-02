//! How ASTC texels decode.
//!
//! Few desktop GPUs hold an ASTC texture in its own format, and lavapipe does not. Where a device
//! holds a format's block, the runtime keeps the blocks in an image of it and a guest's read is the
//! device's decode. Where it holds none, the runtime unpacks the blocks of an LDR or sRGB format into
//! an image of eight bits a channel by a kernel of its own, and a guest's read is that image's texel.
//! Either way the texture's static note is `PrecisionNote::CompressedTexelDecode`
//! (`compressed-texel-decode`). Of an `_HDR` format such a device's runtime makes no texture
//! (`Gap::TextureFormat`), and the case reads as the device lacking it.
//!
//! **The recordings hold Metal's own texels**, recorded on this M3 Max.
//! `metal2vulkan::bind::AstcDecode`, the translator's model of Metal's decode, is a cross-check
//! against them (the test `every_recorded_texel_is_the_decoders`): a difference says either that
//! Apple's ASTC decode is not what the model implements, or that it moved.
//!
//! # The three profiles, and what each one compares
//!
//! Forty-two cases: the fourteen 2D footprints in each of ASTC's three profiles. On a device whose
//! format query holds the format's block (for the `_HDR` ones `ASTC_*_SFLOAT_BLOCK`,
//! `textureCompressionASTC_HDR`, Vulkan 1.3 core or `VK_EXT_texture_compression_astc_hdr`) each
//! compares Apple's decode against the device's, and on every other the LDR and sRGB ones compare it
//! against the unpacking kernel's.
//!
//! Four more: Apple's own footprints 4 x 2 and 8 x 4, linear and sRGB, whose textures Metal makes
//! (`format-footprints-astc-4x2-and-8x4`) though its headers list no such format. No Vulkan format
//! has them, so every device compares the kernel's.
//!
//! ## Which footprints the sweep can tell apart, measured
//!
//! Of the two rounds, **`seeded-blocks` distinguishes all fourteen footprints**: the fourteen HDR
//! recordings hold fourteen distinct texel images, because the footprint decides how many blocks a
//! 16 x 16 level takes and therefore which of the seeded stream's bytes land where.
//!
//! **`zero-blocks` distinguishes none of them**, and that is by construction rather than by
//! oversight: a zero block is an error block in every profile and at every footprint, so every
//! texel of every one of the fourteen reads the same error colour and the fourteen recordings are
//! byte-identical. The round still compares something — Metal's error-block colour against the
//! device's, which is the one value a device answers for a malformed block — but it is not what
//! tells one footprint from another, and a sweep that had only this round would be comparing one
//! answer fourteen times.
//!
//! **One case per format**, so a venue that holds no texture of one answers its typed refusal there
//! and the suite counts that format as [`LacksFeature`](crate::verdict::Verdict::LacksFeature).
//!
//! The footprint itself comes from [`metal2vulkan::metal::format::block_extent`], the translator's
//! public query: the footprint is a fact about the `MTLPixelFormat` that every profile shares.
//!
//! Each case is two 16 x 16 textures, read whole by the owned fixture `format_scout`'s
//! `scout_read_f`, one thread a texel: one of **zero blocks**, which are error blocks and read
//! magenta (stated as an upload so the bytes are the case's own rather than whatever a fresh
//! texture holds), and one of seeded xorshift blocks — mostly error blocks, the rest decoding
//! through every mode, and every fourth an LDR **void-extent** block of a random colour. Both are
//! loaded by `replaceRegion:` as the texture is made. A 16-texel side over the fourteen footprints
//! gives sixteen blocks of a 4 x 4 format down to four of a 12 x 12 one, each level's blocks
//! covering texels past its edge.
//!
//! **Tolerances.** A linear (`_LDR`) channel may lie **1/510** from Metal's, the bound the
//! `compressed-texel-decode` catalogue entry (docs/PRECISION-NOTES.md) states: half a step of the
//! eight bits an unpacked texel keeps, where a device's own decode is within 1/2048. An sRGB form's
//! colour is a code the device decodes, and the code has to be Metal's. Its alpha is linear:
//! Metal's is the top eight of the sixteen bits a channel decodes to, all of which a device may
//! keep, so it may lie up to 255/65535 from Metal's, on either side, which is less than one step of
//! eight bits. The `_HDR` forms name none, and a value a device's decode moves there is a
//! `known-gaps-rt.tsv` row of its venue.
//!
//! Nothing here can fault a GPU: one compute pass a read, one read-only texture, one buffer, one
//! thread a texel inside the texture, no loop and no sampling.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{call, made, Abort, Bindings, Case, Failure, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::bind::AstcDecode;
use metal2vulkan::metal::{format::block_extent, PixelFormat};

/// The fixture whose kernel reads a texture's texels as floats.
const FIXTURE: &str = "format_scout";

/// The entry point that reads a 16 x 16 texture whole, one thread a texel.
const ENTRY: &str = "scout_read_f";

/// Each texture's side, which the kernel's indexing is written for.
const SIDE: u32 = 16;

/// The texels of one texture.
const TEXELS: usize = (SIDE * SIDE) as usize;

/// The bytes one `float4` texel reads back as.
const TEXEL_BYTES: usize = 16;

/// What each round's texture is loaded with, and the name its site takes. A round is a whole
/// texture of its own, so a diff names which blocks moved.
const ROUNDS: [&str; 2] = ["zero-blocks", "seeded-blocks"];

/// The most a linear channel of an ASTC LDR block may be off Metal's value, as the
/// `compressed-texel-decode` catalogue entry states it (docs/PRECISION-NOTES.md): 1/510, half a
/// step of the eight bits an unpacked texel keeps, plus the `float` rounding of both values. It is
/// the entry's number, so a run past it is the note's claim failing.
pub(super) const LINEAR_BOUND: f64 = 1.0 / 510.0 + f32::EPSILON as f64 / 2.0;

/// The same of an sRGB format's alpha, 255/65535: Metal keeps the top eight of the sixteen bits a
/// channel decodes to, so of `256 t + low` its value is `257 t`, and a device that keeps them all
/// is `low - t` off, to either side. A step of the eight bits, 1/255, is past it.
const SRGB_ALPHA_BOUND: f64 = 255.0 / 65535.0 + f32::EPSILON as f64 / 2.0;

/// An LDR void-extent block of red, green, blue and alpha `0x4000`, `0x8000`, `0xc000` and
/// `0xffff`: every texel of the block that colour. The seeded stream puts its first eight bytes in
/// every fourth block.
const VOID_EXTENT: [u8; 16] = [
    0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x40, 0x00, 0x80, 0x00, 0xc0, 0xff, 0xff,
];

/// One format the case reads: its name and the `MTLPixelFormat`. Its footprint follows
/// from the format ([`metal2vulkan::metal::format::block_extent`]) and its profile from whether
/// the decoder has an answer for it ([`AstcDecode::of`]), so there is no second spelling of either
/// to keep in step.
struct Format {
    name: &'static str,
    format: PixelFormat,
}

/// Every ASTC format, in a fixed order, because the seed of a round is the format's place in that
/// order and the bytes must stay the bytes the recordings hold: the fourteen linear footprints,
/// then the fourteen sRGB ones, then the fourteen HDR ones, then 4 x 2 and 8 x 4, linear and sRGB.
///
/// The HDR fourteen are appended rather than interleaved for exactly that reason — a place in this
/// list is a seed, so inserting a format anywhere but the end would change the blocks of every
/// format after it and invalidate twenty-eight committed recordings for no change in subject.
const FORMATS: [Format; 46] = [
    Format {
        name: "astc-4x4-ldr",
        format: PixelFormat::ASTC4x4LDR,
    },
    Format {
        name: "astc-5x4-ldr",
        format: PixelFormat::ASTC5x4LDR,
    },
    Format {
        name: "astc-5x5-ldr",
        format: PixelFormat::ASTC5x5LDR,
    },
    Format {
        name: "astc-6x5-ldr",
        format: PixelFormat::ASTC6x5LDR,
    },
    Format {
        name: "astc-6x6-ldr",
        format: PixelFormat::ASTC6x6LDR,
    },
    Format {
        name: "astc-8x5-ldr",
        format: PixelFormat::ASTC8x5LDR,
    },
    Format {
        name: "astc-8x6-ldr",
        format: PixelFormat::ASTC8x6LDR,
    },
    Format {
        name: "astc-8x8-ldr",
        format: PixelFormat::ASTC8x8LDR,
    },
    Format {
        name: "astc-10x5-ldr",
        format: PixelFormat::ASTC10x5LDR,
    },
    Format {
        name: "astc-10x6-ldr",
        format: PixelFormat::ASTC10x6LDR,
    },
    Format {
        name: "astc-10x8-ldr",
        format: PixelFormat::ASTC10x8LDR,
    },
    Format {
        name: "astc-10x10-ldr",
        format: PixelFormat::ASTC10x10LDR,
    },
    Format {
        name: "astc-12x10-ldr",
        format: PixelFormat::ASTC12x10LDR,
    },
    Format {
        name: "astc-12x12-ldr",
        format: PixelFormat::ASTC12x12LDR,
    },
    Format {
        name: "astc-4x4-srgb",
        format: PixelFormat::ASTC4x4SRGB,
    },
    Format {
        name: "astc-5x4-srgb",
        format: PixelFormat::ASTC5x4SRGB,
    },
    Format {
        name: "astc-5x5-srgb",
        format: PixelFormat::ASTC5x5SRGB,
    },
    Format {
        name: "astc-6x5-srgb",
        format: PixelFormat::ASTC6x5SRGB,
    },
    Format {
        name: "astc-6x6-srgb",
        format: PixelFormat::ASTC6x6SRGB,
    },
    Format {
        name: "astc-8x5-srgb",
        format: PixelFormat::ASTC8x5SRGB,
    },
    Format {
        name: "astc-8x6-srgb",
        format: PixelFormat::ASTC8x6SRGB,
    },
    Format {
        name: "astc-8x8-srgb",
        format: PixelFormat::ASTC8x8SRGB,
    },
    Format {
        name: "astc-10x5-srgb",
        format: PixelFormat::ASTC10x5SRGB,
    },
    Format {
        name: "astc-10x6-srgb",
        format: PixelFormat::ASTC10x6SRGB,
    },
    Format {
        name: "astc-10x8-srgb",
        format: PixelFormat::ASTC10x8SRGB,
    },
    Format {
        name: "astc-10x10-srgb",
        format: PixelFormat::ASTC10x10SRGB,
    },
    Format {
        name: "astc-12x10-srgb",
        format: PixelFormat::ASTC12x10SRGB,
    },
    Format {
        name: "astc-12x12-srgb",
        format: PixelFormat::ASTC12x12SRGB,
    },
    Format {
        name: "astc-4x4-hdr",
        format: PixelFormat::ASTC4x4HDR,
    },
    Format {
        name: "astc-5x4-hdr",
        format: PixelFormat::ASTC5x4HDR,
    },
    Format {
        name: "astc-5x5-hdr",
        format: PixelFormat::ASTC5x5HDR,
    },
    Format {
        name: "astc-6x5-hdr",
        format: PixelFormat::ASTC6x5HDR,
    },
    Format {
        name: "astc-6x6-hdr",
        format: PixelFormat::ASTC6x6HDR,
    },
    Format {
        name: "astc-8x5-hdr",
        format: PixelFormat::ASTC8x5HDR,
    },
    Format {
        name: "astc-8x6-hdr",
        format: PixelFormat::ASTC8x6HDR,
    },
    Format {
        name: "astc-8x8-hdr",
        format: PixelFormat::ASTC8x8HDR,
    },
    Format {
        name: "astc-10x5-hdr",
        format: PixelFormat::ASTC10x5HDR,
    },
    Format {
        name: "astc-10x6-hdr",
        format: PixelFormat::ASTC10x6HDR,
    },
    Format {
        name: "astc-10x8-hdr",
        format: PixelFormat::ASTC10x8HDR,
    },
    Format {
        name: "astc-10x10-hdr",
        format: PixelFormat::ASTC10x10HDR,
    },
    Format {
        name: "astc-12x10-hdr",
        format: PixelFormat::ASTC12x10HDR,
    },
    Format {
        name: "astc-12x12-hdr",
        format: PixelFormat::ASTC12x12HDR,
    },
    Format {
        // Row: ASTC pixel formats, from Apple2
        name: "astc-4x2-ldr",
        format: PixelFormat::ASTC4x2LDR,
    },
    Format {
        // Row: ASTC pixel formats, from Apple2
        name: "astc-8x4-ldr",
        format: PixelFormat::ASTC8x4LDR,
    },
    Format {
        // Row: ASTC pixel formats, from Apple2
        name: "astc-4x2-srgb",
        format: PixelFormat::ASTC4x2SRGB,
    },
    Format {
        // Row: ASTC pixel formats, from Apple2
        name: "astc-8x4-srgb",
        format: PixelFormat::ASTC8x4SRGB,
    },
];

/// `count` 16-byte blocks of a seeded xorshift, so a round's blocks are the same on every run:
/// random bits, of which most are error blocks and the rest decode through every mode,
/// every fourth an LDR void-extent block of a random colour.
fn seeded_blocks(seed: u64, count: usize) -> Vec<u8> {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut blocks = Vec::with_capacity(16 * count);
    for index in 0..count {
        let mut block = [0; 16];
        block[..8].copy_from_slice(&next().to_le_bytes());
        block[8..].copy_from_slice(&next().to_le_bytes());
        if index % 4 == 3 {
            block[..8].copy_from_slice(&VOID_EXTENT[..8]);
        }
        blocks.extend_from_slice(&block);
    }
    blocks
}

/// The blocks across and down a 16 x 16 level of the footprint `extent`: a block covering texels
/// past the level's edge counts, as Metal counts it.
fn blocks_across_and_down(extent: [u32; 2]) -> [u32; 2] {
    extent.map(|side| SIDE.div_ceil(side))
}

/// The blocks of round `round` of the format at place `at`: zeros, which are error blocks, then
/// the seeded stream at the seed for that format's place.
pub(super) fn blocks(at: usize, round: usize, extent: [u32; 2]) -> Vec<u8> {
    let [across, down] = blocks_across_and_down(extent);
    let count = (across * down) as usize;
    match round {
        0 => vec![0; count * AstcDecode::BLOCK_BYTES as usize],
        _ => seeded_blocks(0xa57c_0000 + 0x10 * at as u64, count),
    }
}

/// The `float4` Metal reads of each texel of a `SIDE` x `SIDE` level of `decode`'s `blocks`, as
/// the decoder under test computes it.
///
/// This is `metal_texels`, kept as a **cross-check against the recording** rather
/// than as any case's expectation: the recordings hold Metal's answer, and the test
/// `every_recorded_texel_is_the_decoders` holds the two against each other.
pub fn decoders_texels(decode: AstcDecode, blocks: &[u8]) -> Vec<[f32; 4]> {
    decode
        .decode(blocks, [SIDE, SIDE, 1])
        .as_chunks::<16>()
        .0
        .iter()
        .map(|texel| {
            std::array::from_fn(|c| {
                f32::from_le_bytes(texel[4 * c..4 * c + 4].try_into().expect("four bytes"))
            })
        })
        .collect()
}

/// The case for one format.
pub struct AstcTextures {
    at: usize,
}

/// Every format's case, in `FORMATS` order.
pub fn all() -> Vec<AstcTextures> {
    (0..FORMATS.len()).map(|at| AstcTextures { at }).collect()
}

impl AstcTextures {
    /// The format the case reads.
    fn format(&self) -> &'static Format {
        &FORMATS[self.at]
    }

    /// The format's footprint, which every ASTC format of every profile answers.
    fn footprint(&self) -> [u32; 2] {
        block_extent(self.format().format).expect("an ASTC format")
    }

    /// How the format's blocks decode on a device with no ASTC block: every case's format has an
    /// answer, LDR, sRGB or HDR.
    fn decode(&self) -> AstcDecode {
        AstcDecode::of(self.format().format).expect("an ASTC format")
    }

    /// The fixture the case runs.
    fn fixture() -> Fixture {
        Fixture {
            name: FIXTURE,
            entry: ENTRY,
        }
    }

    /// The bytes a row of blocks takes: the blocks across a 16-texel row, 16 bytes each.
    fn row_pitch(&self) -> u32 {
        blocks_across_and_down(self.footprint())[0] * AstcDecode::BLOCK_BYTES
    }

    /// The block rows a 16-texel level holds, which is what an upload hands rather than its texel
    /// rows: the difference the compressed families are about.
    fn block_rows(&self) -> u32 {
        blocks_across_and_down(self.footprint())[1]
    }

    /// The texture of one round: the format, 16 x 16 texels, read-only and shared, loaded with the
    /// round's blocks at the footprint's own pitch.
    fn request<'a>(&self, uploads: &'a [Upload<'a>]) -> TextureRequest<'a> {
        TextureRequest::read_2d(self.format().format.as_raw(), SIDE, SIDE).loaded(uploads)
    }

    /// How far a texel of the format may lie from Metal's, by the elements of the texels each bound
    /// speaks of: an sRGB form's three colours name Metal's codes and its alpha lies within
    /// [`SRGB_ALPHA_BOUND`], a linear form's channels within [`LINEAR_BOUND`], and an HDR form's
    /// compare exactly.
    fn bounds(&self) -> Vec<(&'static str, Loosening)> {
        let decode = self.decode();
        match (decode.srgb, decode.hdr) {
            (true, _) => vec![
                ("/0+16", Loosening::SameSrgbCode),
                ("/4+16", Loosening::SameSrgbCode),
                ("/8+16", Loosening::SameSrgbCode),
                ("/12+16", Loosening::Absolute(SRGB_ALPHA_BOUND)),
            ],
            (_, true) => Vec::new(),
            _ => vec![("", Loosening::Absolute(LINEAR_BOUND))],
        }
    }

    /// The layout a round's texels read back under: one row of the layout per row of texels, four
    /// `float` channels a texel, so a diff names the texel and the channel rather than an offset.
    fn layout() -> ByteLayout {
        let pitch = SIDE * 4 * 4;
        ByteLayout::image(
            Aspect::Color,
            [SIDE, SIDE],
            Element::F32,
            SIDE * 4,
            pitch,
            Gaps::Ignored,
        )
    }
}

impl Case for AstcTextures {
    fn name(&self) -> &'static str {
        FORMATS[self.at].name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The static note `compressed-texel-decode` of every block-compressed texture, whose blocks
        // the device decodes itself or the runtime unpacked. Here it is a declaration; an LDR or
        // sRGB form's texels also take a bound (below), and an HDR form's compare exactly.
        let mut all = vec![crate::replay::notice_allowance(
            Degradation::CompressedTexelDecode.code(),
        )];
        for round in ROUNDS {
            for (elements, bound) in self.bounds() {
                all.push(Allowance::new(
                    format!("case/{round}/texels{elements}"),
                    bound,
                    Justification::notice(Degradation::CompressedTexelDecode),
                ));
            }
        }
        all
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Self::fixture();
        fixture.shaders(&[ENTRY])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Self::fixture();
        let mut inputs = fixture.inputs()?;
        // Each round's whole texture request: the descriptor and the blocks it is loaded with, so
        // a round whose format, extent, pitch or blocks move is `Unrecorded` rather than compared
        // against Metal's answer over other bytes.
        for (round, name) in ROUNDS.iter().enumerate() {
            let bytes = blocks(self.at, round, self.footprint());
            let uploads = [Upload::level_0(
                [SIDE, SIDE],
                self.row_pitch(),
                self.block_rows(),
                &bytes,
            )];
            inputs.push(Input::bytes(
                format!("texture:{name}"),
                &self.request(&uploads).words(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let stop = |at: &str, why: String| Abort {
            at: at.to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        };
        let loaded = Self::fixture()
            .loaded()
            .map_err(|why| stop("library", why))?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, loaded.entry),
        )?;
        for (round, name) in ROUNDS.iter().enumerate() {
            let at = |site: &str| format!("{name}/{site}");
            let bytes = blocks(self.at, round, self.footprint());
            let uploads = [Upload::level_0(
                [SIDE, SIDE],
                self.row_pitch(),
                self.block_rows(),
                &bytes,
            )];
            let texture = made(sites, &at("texture"), side.texture(&self.request(&uploads)))?;
            let out = made(
                sites,
                &at("buffer"),
                side.zeroed_buffer(TEXELS * TEXEL_BYTES),
            )?;
            let command_buffer = made(
                sites,
                &at("dispatch"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::new(&[texture], &[out]),
                    &[],
                    [SIDE, SIDE, 1],
                    [SIDE, SIDE, 1],
                ),
            )?;
            call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let read = call(
                sites,
                &at("read-back"),
                side.read_buffer(out, 0, TEXELS * TEXEL_BYTES),
                |_| Value::Absent,
            )?;
            sites.push(
                Node::branch((*name).to_owned(), Vec::new())
                    .with(Node::leaf("texels", Observed::bytes(read, Self::layout()))),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The profile a case's format decodes with, from the decoder's own answer.
    fn profile(decode: AstcDecode) -> &'static str {
        match (decode.srgb, decode.hdr) {
            (true, _) => "srgb",
            (_, true) => "hdr",
            _ => "ldr",
        }
    }

    /// The cases name distinct recordings, since a case's name is its recording's file name.
    #[test]
    fn the_formats_name_distinct_cases() {
        let named: BTreeSet<&str> = FORMATS.iter().map(|format| format.name).collect();
        assert_eq!(named.len(), FORMATS.len());
    }

    /// Every case names a format with a footprint, no two cases the same footprint in the same
    /// profile, and they are the fourteen footprints in all three profiles and the other two, 4x2
    /// and 8x4, in the linear and the sRGB one.
    ///
    /// The profile comes from the decoder's `srgb` and `hdr` flags.
    #[test]
    fn the_cases_are_every_footprint_in_every_profile_it_is_read_in() {
        let mut seen = BTreeSet::new();
        for (at, format) in FORMATS.iter().enumerate() {
            let case = AstcTextures { at };
            assert!(
                seen.insert((case.footprint(), profile(case.decode()))),
                "{}: a second case of its footprint and profile",
                format.name
            );
        }
        let footprints = |of: &str| -> BTreeSet<[u32; 2]> {
            (seen.iter())
                .filter(|(_, profile)| *profile == of)
                .map(|(extent, _)| *extent)
                .collect()
        };
        let (all, hdr) = (footprints("ldr"), footprints("hdr"));
        assert_eq!((all.len(), hdr.len()), (16, 14));
        assert_eq!(all, footprints("srgb"));
        let own: Vec<_> = all.difference(&hdr).copied().collect();
        assert_eq!(own, [[4, 2], [8, 4]]);
    }

    /// A case's name states the footprint and the profile its format decodes with, so a reader of
    /// a failure is not trusting the table's spelling.
    #[test]
    fn every_cases_name_states_its_own_footprint() {
        for (at, format) in FORMATS.iter().enumerate() {
            let case = AstcTextures { at };
            let [width, height] = case.footprint();
            let space = profile(case.decode());
            assert_eq!(format.name, format!("astc-{width}x{height}-{space}"));
        }
    }

    /// A round's blocks fill the level's blocks exactly, at the pitch the upload states.
    #[test]
    fn every_rounds_blocks_fill_its_texture() {
        for (at, format) in FORMATS.iter().enumerate() {
            let case = AstcTextures { at };
            let [across, down] = blocks_across_and_down(case.footprint());
            for round in 0..ROUNDS.len() {
                let bytes = blocks(at, round, case.footprint());
                assert_eq!(
                    bytes.len() as u32,
                    across * down * AstcDecode::BLOCK_BYTES,
                    "{}",
                    format.name
                );
                assert_eq!(
                    bytes.len() as u32,
                    case.row_pitch() * case.block_rows(),
                    "{}",
                    format.name
                );
            }
        }
    }

    /// The two rounds hand different blocks, so neither is the other's measurement under another
    /// name.
    #[test]
    fn the_rounds_hand_different_blocks() {
        for (at, format) in FORMATS.iter().enumerate() {
            let extent = AstcTextures { at }.footprint();
            assert_ne!(
                blocks(at, 0, extent),
                blocks(at, 1, extent),
                "{}",
                format.name
            );
        }
    }

    /// The seeded stream puts the void-extent block's first eight bytes in every fourth
    /// block, so a round's blocks are not error blocks throughout and the cross-check reads
    /// decoded colour as well as magenta.
    #[test]
    fn every_fourth_seeded_block_is_a_void_extent() {
        for (at, format) in FORMATS.iter().enumerate() {
            let extent = AstcTextures { at }.footprint();
            let bytes = blocks(at, 1, extent);
            let mut extents = 0;
            for (index, block) in bytes.as_chunks::<16>().0.iter().enumerate() {
                if index % 4 == 3 {
                    assert_eq!(block[..8], VOID_EXTENT[..8], "{}", format.name);
                    extents += 1;
                }
            }
            let [across, down] = blocks_across_and_down(extent);
            assert_eq!(extents, (across * down) as usize / 4, "{}", format.name);
        }
    }

    /// Each channel of an LDR or sRGB format's texel has the one tolerance the
    /// `compressed-texel-decode` entry states of it, and an HDR one's none.
    ///
    /// This is the ruling that a notice declaration is not a tolerance, held as a test: the
    /// `compressed-texel-decode` declaration is on every case and loosens no value, while the one
    /// allowance that loosens a texel is named only where the entry says a texel moves.
    #[test]
    fn only_the_eight_bit_formats_loosen_a_texel() {
        let mut loosened = 0;
        for (at, format) in FORMATS.iter().enumerate() {
            let case = AstcTextures { at };
            let allowances = case.allowances();
            let linear = Loosening::Absolute(LINEAR_BOUND);
            let alpha = Loosening::Absolute(SRGB_ALPHA_BOUND);
            let of = profile(case.decode());
            for round in ROUNDS {
                for channel in 0..TEXELS * 4 {
                    let (site, at) = (format!("case/{round}/texels"), channel * 4);
                    let element = format!("{site}/{at}");
                    let bounds: Vec<&Loosening> = allowances
                        .iter()
                        .filter(|held| held.covers(&site) || held.covers(&element))
                        .map(|held| &held.loosening)
                        .collect();
                    let wanted = match (of, channel % 4) {
                        ("srgb", 0..3) => vec![&Loosening::SameSrgbCode],
                        ("srgb", _) => vec![&alpha],
                        ("ldr", _) => vec![&linear],
                        _ => Vec::new(),
                    };
                    assert_eq!(bounds, wanted, "{} {element}", format.name);
                }
            }
            loosened += usize::from(of != "hdr");
        }
        assert_eq!(loosened, 32);
    }

    /// An sRGB form's bounds let a decode of Metal's own code pass, wherever it lies in the code, and
    /// an alpha with all of its sixteen bits; one code of a colour or one step of eight bits of an
    /// alpha is past them, at every value.
    #[test]
    fn a_code_or_a_step_of_alpha_is_past_the_srgb_bounds() {
        let named = |format: &Format| format.name == "astc-4x4-srgb";
        let at = FORMATS.iter().position(named).unwrap();
        let allowances = AstcTextures { at }.allowances();
        let passes = |channel: usize, metal: f64, ours: f64| {
            let value = |v: f64| Element::F32.read(&(v as f32).to_le_bytes()).unwrap();
            let element = format!("case/seeded-blocks/texels/{}", 16 + channel * 4);
            (allowances.iter().filter(|held| held.covers(&element)))
                .any(|held| held.within(&value(metal), &value(ours)))
        };
        let decoded = |code: f64| match code / 255.0 {
            low if low <= 0.04045 => low / 12.92,
            high => ((high + 0.055) / 1.055).powf(2.4),
        };
        for code in 0..255 {
            let (code, next) = (f64::from(code), f64::from(code + 1));
            for colour in 0..3 {
                assert!(!passes(colour, decoded(code), decoded(next)), "{code}");
                assert!(!passes(colour, decoded(code + 0.49), decoded(code + 0.51)));
                // No device reads past 1, the last code's own value.
                let most = decoded(next + 0.49).min(1.0);
                assert!(passes(colour, decoded(code + 0.51), most), "{next}");
            }
            assert!(!passes(3, code / 255.0, next / 255.0), "alpha {code}");
            assert!(!passes(3, next / 255.0, code / 255.0), "alpha {next}");
            // The least and the greatest sixteen bits of Metal's eight, either side of its value.
            for low in [0.0, 255.0] {
                let sixteen = (code * 256.0 + low) / 65535.0;
                assert!(passes(3, code / 255.0, sixteen), "alpha {code}, {low}");
            }
        }
    }

    /// The layout covers the whole read-back and no more, so the comparison reads every texel.
    #[test]
    fn the_layout_covers_the_read_back() {
        assert_eq!(AstcTextures::layout().extent(), TEXELS * TEXEL_BYTES);
    }

    /// Every texel of every committed recording is `metal2vulkan::bind::AstcDecode`'s.
    ///
    /// The recordings hold what Metal answered on an Apple M3 Max; the decoder is what every guest
    /// shader on a device without the ASTC block actually reads. A difference is a finding rather
    /// than something to edit away:
    /// either Apple's decode is not what we implement, or it moved.
    ///
    /// A case with no recording yet is named, so a missing recording is record mode's work rather
    /// than a silent pass.
    #[test]
    fn every_recorded_texel_is_the_decoders() {
        let mut unrecorded = Vec::new();
        let mut differ = Vec::new();
        let mut checked = 0usize;
        for (at, format) in FORMATS.iter().enumerate() {
            let recording = match crate::recording::read(format.name) {
                Ok(recording) => recording,
                Err(_) => {
                    unrecorded.push(format.name);
                    continue;
                }
            };
            let decode = (AstcTextures { at }).decode();
            for answer in &recording.answers {
                for outcome in &answer.outcomes {
                    for (round, name) in ROUNDS.iter().enumerate() {
                        let blocks = blocks(at, round, decode.block_extent());
                        let node = outcome
                            .transcript
                            .root
                            .child(name)
                            .and_then(|node| node.child("texels"));
                        let Some(node) = node else {
                            differ.push(format!("{}: {name} has no texels", format.name));
                            continue;
                        };
                        let Value::Bytes(bytes) = &node.observed.value else {
                            differ.push(format!("{}: {name}'s texels are no bytes", format.name));
                            continue;
                        };
                        let want = decoders_texels(decode, &blocks);
                        for (texel, want) in want.iter().enumerate() {
                            for (channel, wanted) in want.iter().enumerate() {
                                let at_byte = texel * TEXEL_BYTES + channel * 4;
                                let word = u32::from_le_bytes(
                                    bytes[at_byte..at_byte + 4].try_into().expect("four bytes"),
                                );
                                checked += 1;
                                if word != wanted.to_bits() && differ.len() < 24 {
                                    differ.push(format!(
                                        "{} {name} texel {texel} channel {channel}: Metal {} \
                                         against AstcDecode's {wanted}",
                                        format.name,
                                        f32::from_bits(word),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            differ.is_empty(),
            "{checked} channels checked; Metal's recorded texels differ from \
             metal2vulkan::bind::AstcDecode:\n{}",
            differ.join("\n")
        );
        assert!(
            unrecorded.is_empty(),
            "no recording yet for {unrecorded:?}: run `conformance record` on a Mac"
        );
    }
}
