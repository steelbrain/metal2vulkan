//! How ETC2 and EAC texels decode.
//!
//! Few desktop GPUs hold an ETC2 or EAC texture in its own format, and lavapipe does not. Where a
//! device's format query holds the format, the runtime keeps the blocks in an image of it and a
//! guest's read is the device's decode. Where it holds none, the runtime unpacks the blocks into an
//! image of eight bits a channel, or of sixteen for the 11-bit formats, by a kernel of its own, and a
//! guest's read is that image's texel. Either way the texture's static note is
//! `PrecisionNote::CompressedTexelDecode` (`compressed-texel-decode`).
//!
//! **The recordings hold Metal's own texels**, recorded on this M3 Max.
//! `metal2vulkan::bind::EtcDecode`, the translator's model of Metal's decode, is a cross-check
//! against them (the test `every_recorded_texel_is_the_decoders`): a difference says either that
//! Apple's ETC decode is not what the model implements, or that it moved.
//!
//! **One case per format**, so a venue that holds no texture of one answers its typed refusal there
//! and the suite counts that format as [`LacksFeature`](crate::verdict::Verdict::LacksFeature).
//!
//! Each case is two 16 x 16 textures, read whole by the owned fixture `format_scout`'s
//! `scout_read_f`, one thread a texel: one of **zero blocks** (stated as an upload so the bytes are
//! the case's own rather than whatever a fresh texture holds), and one of seeded xorshift blocks.
//! Both are loaded by `replaceRegion:` as the texture is made.
//!
//! **Tolerances.** An 8-bit channel compares exactly. An sRGB form's colour is a code the device
//! decodes, and the code has to be Metal's. An 11-bit channel may lie **1/65535** from Metal's, a
//! signed one **1/32767**: a step of the sixteen bits a device, and an unpacked texel, keeps of it,
//! where Metal reads `c / 2047` and `c / 1023`. The `float` a function reads of an 8-bit code is the
//! **device's** conversion of that code, not Metal's `c / 255` correctly rounded
//! (`device-texel-conversion`), a native note the suite declares for every case, which loosens no
//! value: a texel the device's conversion moves is a `known-gaps-rt.tsv` row of the venue.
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
use metal2vulkan::bind::{EtcDecode, PvrtcDecode};
use metal2vulkan::metal::format::srgb_raw_twin;
use metal2vulkan::metal::PixelFormat;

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

/// The blocks a 16 x 16 level of a 4 x 4 block holds, across and down.
const BLOCKS: u32 = SIDE / 4;

/// What each round's texture is loaded with, and the name its site takes. A round is a whole
/// texture of its own, so a diff names which blocks moved.
const ROUNDS: [&str; 2] = ["zero-blocks", "seeded-blocks"];

/// One format the case reads: its name and the `MTLPixelFormat`. How its blocks decode and
/// whether its colour is sRGB follow from the format ([`EtcDecode::of`], [`srgb_raw_twin`]), so
/// there is no second spelling of either to keep in step.
pub(super) struct Format {
    pub(super) name: &'static str,
    pub(super) format: PixelFormat,
}

/// Every ETC2 and EAC format, in a fixed order, because the seed of a round is the format's place
/// in that order and the bytes must stay the bytes the recordings hold.
pub(super) const FORMATS: [Format; 10] = [
    Format {
        name: "etc2-rgb8",
        format: PixelFormat::ETC2RGB8,
    },
    Format {
        name: "etc2-rgb8-srgb",
        format: PixelFormat::ETC2RGB8SRGB,
    },
    Format {
        name: "etc2-rgb8a1",
        format: PixelFormat::ETC2RGB8A1,
    },
    Format {
        name: "etc2-rgb8a1-srgb",
        format: PixelFormat::ETC2RGB8A1SRGB,
    },
    Format {
        name: "eac-rgba8",
        format: PixelFormat::EACRGBA8,
    },
    Format {
        name: "eac-rgba8-srgb",
        format: PixelFormat::EACRGBA8SRGB,
    },
    Format {
        name: "eac-r11-unorm",
        format: PixelFormat::EACR11Unorm,
    },
    Format {
        name: "eac-r11-snorm",
        format: PixelFormat::EACR11Snorm,
    },
    Format {
        name: "eac-rg11-unorm",
        format: PixelFormat::EACRG11Unorm,
    },
    Format {
        name: "eac-rg11-snorm",
        format: PixelFormat::EACRG11Snorm,
    },
];

/// `count` blocks of `bytes` each of a seeded xorshift, so a round's blocks are the same on every
/// run: random bits, which decode through every mode.
fn seeded_blocks(seed: u64, count: usize, bytes: usize) -> Vec<u8> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(count * bytes + 8);
    while out.len() < count * bytes {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        out.extend_from_slice(&state.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes());
    }
    out.truncate(count * bytes);
    out
}

/// The blocks of round `round` of the format at place `at`: zeros, then the seeded stream at the
/// seed for that format's place.
fn blocks(at: usize, round: usize, decode: EtcDecode) -> Vec<u8> {
    let bytes = decode.block_bytes() as usize;
    let count = (BLOCKS * BLOCKS) as usize;
    match round {
        0 => vec![0; count * bytes],
        _ => seeded_blocks(0xe7c2_0000 + 0x10 * at as u64, count, bytes),
    }
}

/// The `float4` Metal reads of each texel of a `SIDE` x `SIDE` level of `pf`'s `blocks`, as the
/// decoders under test compute it: an 8-bit code over 255 and an sRGB form's colour through
/// Metal's twelve-bit table, an 11-bit value over 2047 (signed 1023), and an `R11` or `RG11`
/// format's missing channels 0, alpha 1.
///
/// This is `metal_texels`, kept as a **cross-check against the recording** rather
/// than as any case's expectation: the recordings hold Metal's answer, and the test
/// `every_recorded_texel_is_the_decoders` holds the two against each other.
pub fn decoders_texels(pf: PixelFormat, blocks: &[u8]) -> Vec<[f32; 4]> {
    let decode = EtcDecode::of(pf).expect("an ETC2 or EAC format");
    let size = [SIDE, SIDE, 1];
    let texels = decode.decode(blocks, size);
    if decode.eleven_bit() {
        let channels = decode.texel_bytes() as usize / 4;
        return texels
            .chunks_exact(4 * channels)
            .map(|texel| {
                let value = |k: usize| {
                    f32::from_le_bytes(texel[4 * k..4 * k + 4].try_into().expect("four bytes"))
                };
                let green = if channels == 2 { value(1) } else { 0.0 };
                [value(0), green, 0.0, 1.0]
            })
            .collect();
    }
    // An 8-bit format's texel is four codes; Metal's `float` of a code is the table its
    // sRGB-ness names, which is the table PVRTC's and BC's sRGB forms read through.
    let table = match srgb_raw_twin(pf).is_some() {
        true => PvrtcDecode::of(PixelFormat::PVRTCRGBA4BPPSRGB),
        false => PvrtcDecode::of(PixelFormat::PVRTCRGBA4BPP),
    }
    .expect("a PVRTC format");
    texels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|codes| std::array::from_fn(|c| table.metal_value(c, codes[c])))
        .collect()
}

/// A step of the sixteen bits a device, and an unpacked texel, keeps of an 11-bit format's channel.
pub(super) fn step_of_sixteen_bits(decode: EtcDecode) -> Option<f64> {
    match decode {
        EtcDecode::R11Unorm | EtcDecode::Rg11Unorm => Some(1.0 / 65535.0),
        EtcDecode::R11Snorm | EtcDecode::Rg11Snorm => Some(1.0 / 32767.0),
        _ => None,
    }
}

/// The case for one format.
pub struct EtcTextures {
    at: usize,
}

/// Every format's case, in `FORMATS` order.
pub fn all() -> Vec<EtcTextures> {
    (0..FORMATS.len()).map(|at| EtcTextures { at }).collect()
}

impl EtcTextures {
    /// The format the case reads.
    fn format(&self) -> &'static Format {
        &FORMATS[self.at]
    }

    /// How the format's blocks decode.
    fn decode(&self) -> EtcDecode {
        EtcDecode::of(self.format().format).expect("an ETC2 or EAC format")
    }

    /// How far a texel of the format may lie from Metal's, by the elements of the texels each bound
    /// speaks of: an sRGB form's three colours name Metal's codes, and an 11-bit format's channels lie
    /// within a step of sixteen bits.
    fn bounds(&self) -> Vec<(&'static str, Loosening)> {
        if let Some(step) = step_of_sixteen_bits(self.decode()) {
            return vec![("", Loosening::Absolute(step))];
        }
        match srgb_raw_twin(self.format().format) {
            Some(_) => ["/0+16", "/4+16", "/8+16"]
                .map(|color| (color, Loosening::SameSrgbCode))
                .to_vec(),
            None => Vec::new(),
        }
    }

    /// The fixture the case runs.
    fn fixture() -> Fixture {
        Fixture {
            name: FIXTURE,
            entry: ENTRY,
        }
    }

    /// The bytes a row of blocks takes: four blocks of a 16-texel row.
    fn row_pitch(&self) -> u32 {
        BLOCKS * self.decode().block_bytes()
    }

    /// The texture of one round: the format, 16 x 16 texels, read-only and shared, loaded with the
    /// round's blocks at four blocks a row.
    fn request<'a>(&self, uploads: &'a [Upload<'a>]) -> TextureRequest<'a> {
        TextureRequest::read_2d(self.format().format.as_raw(), SIDE, SIDE).loaded(uploads)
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

impl Case for EtcTextures {
    fn name(&self) -> &'static str {
        FORMATS[self.at].name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The static note `compressed-texel-decode` of every block-compressed texture, whose blocks
        // the device decodes itself or the runtime unpacked. Here it is a declaration; an sRGB or an
        // 11-bit format's texels also take a bound (below), and the others' compare exactly.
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
            let bytes = blocks(self.at, round, self.decode());
            let uploads = [Upload::level_0(
                [SIDE, SIDE],
                self.row_pitch(),
                BLOCKS,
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
            let bytes = blocks(self.at, round, self.decode());
            let uploads = [Upload::level_0(
                [SIDE, SIDE],
                self.row_pitch(),
                BLOCKS,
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
    use crate::transcript::Transcript;
    use std::collections::BTreeSet;

    /// The cases name distinct recordings, since a case's name is its recording's file name.
    #[test]
    fn the_formats_name_distinct_cases() {
        let named: BTreeSet<&str> = FORMATS.iter().map(|format| format.name).collect();
        assert_eq!(named.len(), FORMATS.len());
    }

    /// Every format the family walks has a decode and a case, and no case names a format whose
    /// blocks nothing here can decode.
    #[test]
    fn every_case_names_an_etc_format() {
        for format in &FORMATS {
            assert!(
                EtcDecode::of(format.format).is_some(),
                "{}: no ETC decode",
                format.name
            );
        }
    }

    /// A round's blocks fill the texture's blocks exactly, at the pitch the upload states.
    #[test]
    fn every_rounds_blocks_fill_its_texture() {
        for (at, format) in FORMATS.iter().enumerate() {
            let case = EtcTextures { at };
            let decode = case.decode();
            for round in 0..ROUNDS.len() {
                let bytes = blocks(at, round, decode);
                assert_eq!(
                    bytes.len(),
                    (BLOCKS * BLOCKS) as usize * decode.block_bytes() as usize,
                    "{}",
                    format.name
                );
                assert_eq!(
                    bytes.len() as u32,
                    case.row_pitch() * BLOCKS,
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
            let decode = EtcTextures { at }.decode();
            assert_ne!(
                blocks(at, 0, decode),
                blocks(at, 1, decode),
                "{}",
                format.name
            );
        }
    }

    /// An 8-bit linear format loosens no texel, an sRGB one its colours alone, and an 11-bit one
    /// less than its own half step: another of its values is a difference.
    #[test]
    fn a_format_loosens_what_its_bits_leave_open() {
        for (at, format) in FORMATS.iter().enumerate() {
            let case = EtcTextures { at };
            let loosened: Vec<Loosening> = case
                .allowances()
                .into_iter()
                .filter(|allowance| allowance.path.contains("/texels"))
                .map(|allowance| allowance.loosening)
                .collect();
            let srgb = srgb_raw_twin(format.format).is_some();
            if case.decode().eleven_bit() {
                let least = 0.5 / 2047.0;
                let fine = |loosening: &Loosening| matches!(loosening, Loosening::Absolute(bound) if *bound < least);
                let held = loosened.len() == ROUNDS.len() && loosened.iter().all(fine);
                assert!(held, "{}: {loosened:?}", format.name);
            } else {
                let colors = if srgb { 3 * ROUNDS.len() } else { 0 };
                let held = loosened.len() == colors
                    && (loosened.iter()).all(|of| matches!(of, Loosening::SameSrgbCode));
                assert!(held, "{}: {loosened:?}", format.name);
            }
        }
    }

    /// A round's texels as a transcript, every channel the `f32` word `word`.
    fn texels_transcript(round: &str, word: u32) -> Transcript {
        let mut bytes = Vec::with_capacity(TEXELS * TEXEL_BYTES);
        for _ in 0..TEXELS * TEXEL_BYTES / 4 {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        Transcript::new(vec![Node::branch(round.to_owned(), Vec::new()).with(
            Node::leaf("texels", Observed::bytes(bytes, EtcTextures::layout())),
        )])
    }

    /// The case at `at`, its seeded round's texels compared against Metal's `word` where our run
    /// answered `answered` and the device announced `announced`.
    fn compared(
        at: usize,
        word: u32,
        answered: u32,
        announced: &[String],
    ) -> crate::compare::Comparison {
        let round = ROUNDS[1];
        crate::compare::compare(
            &texels_transcript(round, word),
            &texels_transcript(round, answered),
            &EtcTextures { at }.allowances(),
            crate::allowance::Offered::notices(announced),
        )
    }

    /// An 8-bit format's texel one ulp from Metal's is a divergence whatever the device announced:
    /// the device's conversion of the code is a native note, which loosens no value.
    ///
    /// Metal's word here is the one this M3 Max answered at `etc2-rgb8`'s first differing channel
    /// (`0x3ee4e4e5`) and ours the word arm64 lavapipe answered there (`0x3ee4e4e6`, one ulp
    /// above). With `device-texel-conversion` announced, and with nothing announced, the one site
    /// differs and nothing reads as announced.
    #[test]
    fn an_eight_bit_texel_one_ulp_apart_is_divergent_whatever_was_announced() {
        let linear = FORMATS
            .iter()
            .position(|format| format.name == "etc2-rgb8")
            .expect("etc2-rgb8 is a case");
        let metal = 0x3ee4_e4e5;
        let announced = [Degradation::DeviceTexelConversion.code().to_owned()];
        for announced in [&announced[..], &[]] {
            let found = compared(linear, metal, metal + 1, announced);
            assert_eq!(found.divergences.len(), 1, "{found:?}");
            assert!(found.announced.is_empty(), "{found:?}");
            assert!(found.bad_allowances.is_empty(), "{found:?}");
        }
    }

    /// The layout covers the whole read-back and no more, so the comparison reads every texel.
    #[test]
    fn the_layout_covers_the_read_back() {
        assert_eq!(EtcTextures::layout().extent(), TEXELS * TEXEL_BYTES);
    }

    /// Every texel of every committed recording is `metal2vulkan::bind::EtcDecode`'s.
    ///
    /// The recordings hold what Metal answered on an Apple M3 Max; the decoder is what the kernels
    /// that unpack a texture on a device without ETC2 are held to. A difference is a finding rather than
    /// something to edit away: either Apple's
    /// decode is not what we implement, or it moved.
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
            let decode = EtcTextures { at }.decode();
            for answer in &recording.answers {
                for outcome in &answer.outcomes {
                    for (round, name) in ROUNDS.iter().enumerate() {
                        let blocks = blocks(at, round, decode);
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
                        let want = decoders_texels(format.format, &blocks);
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
                                         against EtcDecode's {wanted}",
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
             metal2vulkan::bind::EtcDecode:\n{}",
            differ.join("\n")
        );
        assert!(
            unrecorded.is_empty(),
            "no recording yet for {unrecorded:?}: run `conformance record` on a Mac"
        );
    }
}
