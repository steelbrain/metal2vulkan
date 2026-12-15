//! Textures of a buffer's tiled form, one case a row ([`crate::tiled_textures::Row`]): when the
//! texture takes the buffer's bytes (at its first use by the GPU, at the head of the stretch of its
//! command buffer after the event wait that opens it), what reaches it after (`didModifyData`; no
//! CPU or GPU write into the buffer with no call; its own GPU writes, which never reach the
//! buffer), what `getBytes:` reads (the buffer, at every level), what a texture of more levels
//! holds past the first (made from the first at each take), and over which buffers it is made.
//! [`crate::tiled_textures`] states the sequences and the sites.
//!
//! # Where Metal's answer comes from
//!
//! Carried, from the probe `linear_texture_pitches.m` in the conformance crate's `probes/`, whose
//! header states what an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 answered under macOS
//! 26.7.1 (25G241), one run of each group: `tiled` and `tiledmake` (283 and 83 cases), `tiledx`
//! (58), `tiledtake` (34), `tiledorder` (18, then 26), `tiledmanaged` (18) and `tiledlevels`
//! (18), none timed out, every command buffer completed. Every row's answer is the same on both
//! devices, in two shapes, read by a kernel's `sample()` and by a blit alike (`tiledlevels` by a
//! blit), but the over-Managed one, which is a case for each device: nil on the 5300M, which
//! keeps two copies of a Managed buffer, and a Managed texture on the UHD 630, which keeps one.
//! The oracle's buffers do not answer the selector (an Apple M3 Max under macOS 27.0.1), so record
//! mode keeps the carried answer.
//!
//! The case's sequences are the probe's, one texture shape of its two, with these liberties: the
//! [`Row::Take`] case chains the `tiledmake` row (bytes written before the first use are read)
//! with the `tiled` row (a write with no call after it is not, `didModifyData` takes it), each
//! measured on its own; a use is a blit alone; the render row's pass clears the texture and draws
//! nothing, where the probe's also drew a triangle; and each content is one texel over every byte,
//! where the probe's varied but in `tiledlevels`, which ran these contents too.
//!
//! # Where it compares
//!
//! On a device that keeps one copy of a Managed buffer the 5300M's over-Managed case reads the
//! venue's gap, and on one that keeps two the UHD 630's does, as the Managed-buffer family's
//! address row does ([`crate::cases::managed_naming`]). A level past the first is made by the
//! device's blit filter, so a run of the rows of more levels announces that static note; each
//! content is one texel, which every 2x2 mean keeps exactly.
//!
//! # Why it is safe
//!
//! Every command buffer blits, fills, dispatches or clears inside its own buffers of at most 16 KiB
//! and a 24 by 8 texture of at most three levels, and every wait is bounded: a row whose first use
//! waits on an event signals it after 200 ms. No row renders into the texture under Metal's
//! validation layer, which ends the process there ("must not be buffer-backed"); the probe's
//! render rows ran with it off.

use crate::case::{answered, made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::replay::NOTICES_SITE;
use crate::tiled_textures::{Content, Row, LENGTH, LEVELS_LENGTH, ROW};
use crate::transcript::{Sites, Transcript, Value};

/// The fixture of the kernel row's write.
const EXAMPLES: Fixture = Fixture {
    name: "examples/runtime_examples",
    entry: "invert_texels",
};

/// The carried measurement, and where it is written down.
const CARRIED_FROM: &str = "the probe linear_texture_pitches.m (groups tiled, tiledmake, tiledx, \
                            tiledtake, tiledorder and tiledmanaged), one run of each on an AMD \
                            Radeon Pro 5300M and an Intel UHD Graphics 630 under macOS 26.7.1 \
                            (25G241), its header stating what each answered";

/// The carried measurement of the rows of more levels.
const CARRIED_LEVELS_FROM: &str =
    "the probe linear_texture_pitches.m (group tiledlevels), one run \
                                   on an AMD Radeon Pro 5300M and an Intel UHD Graphics 630 under \
                                   macOS 26.7.1 (25G241), its header stating what each answered";

/// Why record mode must not replace the carried answer on the oracle.
const NEVER_RE_RECORD: &str = "the oracle's buffers do not answer \
                               newTiledTextureWithDescriptor:offset:bytesPerRow: (an Apple M3 Max \
                               under macOS 27.0.1)";

/// The runs the carried measurement stands on: one run of each group.
const CARRIED_RUNS: u32 = 1;

/// The case's name of `row`, its recording's file name.
const fn name(row: Row) -> &'static str {
    match row {
        Row::Take => "tiled-texture-take",
        Row::BlitInTheFirstUse => "tiled-texture-blit-in-the-first-use",
        Row::BlitBeforeTheFirstUse => "tiled-texture-blit-before-the-first-use",
        Row::EncodedBeforeTheCall => "tiled-texture-encoded-before-the-call",
        Row::CallBeforeTheEncoding => "tiled-texture-call-before-the-encoding",
        Row::WaitAfterABlit => "tiled-texture-wait-after-a-blit",
        Row::WaitBeforeABlit => "tiled-texture-wait-before-a-blit",
        Row::BlitWrite => "tiled-texture-blit-write",
        Row::KernelWrite => "tiled-texture-kernel-write",
        Row::RenderWrite => "tiled-texture-render-write",
        Row::GetBytesBeforeTheFirstUse => "tiled-texture-get-bytes-before-the-first-use",
        Row::GetBytesAfterTheFirstUse => "tiled-texture-get-bytes-after-the-first-use",
        Row::OverShared => "tiled-texture-over-shared",
        Row::OverPrivate => "tiled-texture-over-private",
        Row::OverManagedTwoCopies => "tiled-texture-over-managed-two-copies",
        Row::OverManagedOneCopy => "tiled-texture-over-managed-one-copy",
        Row::TwoLevels => "tiled-texture-two-levels",
        Row::ThreeLevels => "tiled-texture-three-levels",
    }
}

/// One case of the family.
pub struct TiledTexture {
    row: Row,
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    (Row::ALL.into_iter())
        .map(|row| Box::new(TiledTexture { row }) as Box<dyn Case>)
        .collect()
}

impl TiledTexture {
    /// The sites the carried answer states: those a run whose sequence answered as Metal did
    /// emits.
    fn transcript(&self) -> Result<Transcript, String> {
        let mut sites = Sites::new();
        sites.push(crate::case::inputs_node(&self.inputs()?));
        if self.row.kernel() {
            sites.leaf("examples", answered());
        }
        sites.leaf("sequence", answered());
        for (site, seen) in self.row.metal() {
            sites.value(site, Value::Lines(vec![seen.word()]));
        }
        sites.notices(NOTICES_SITE, &[] as &[&str]);
        Ok(sites.finish())
    }
}

impl Case for TiledTexture {
    fn name(&self) -> &'static str {
        name(self.row)
    }

    fn metal_source(&self) -> MetalSource {
        let from = match self.row.levels() {
            1 => CARRIED_FROM,
            _ => CARRIED_LEVELS_FROM,
        };
        let source = MetalSource::carried_only(from, NEVER_RE_RECORD);
        match self.row {
            Row::OverManagedOneCopy => source.measured_on(crate::recording::INTEL_UHD_GRAPHICS_630),
            _ => source.measured_on(crate::recording::AMD_RADEON_PRO_5300M),
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        if !self.row.kernel() {
            return Ok(Vec::new());
        }
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{}{extension}", EXAMPLES.name),
                entry: EXAMPLES.entry.to_owned(),
                source_sha256: crate::sha256_hex(EXAMPLES.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        if self.row.kernel() {
            inputs.push(Input::bytes(
                "air:examples",
                EXAMPLES.text(RUNTIME_TEXT)?.as_bytes(),
            ));
            inputs.push(Input::bytes(
                "air-typed:examples",
                EXAMPLES.text(METAL_TEXT)?.as_bytes(),
            ));
            inputs.push(Input::bytes("kernel-source", &Content::K_SOURCE));
        }
        for content in Content::ALL {
            inputs.push(Input::bytes(
                format!("content:{}", content.word()),
                &content.texel(),
            ));
        }
        let (width, height) = (crate::tiled_textures::WIDTH, crate::tiled_textures::HEIGHT);
        let shape = match self.row.levels() {
            1 => format!("BGRA8Unorm {width}x{height} at {ROW} bytes a row over {LENGTH} bytes"),
            levels => format!(
                "BGRA8Unorm {width}x{height} of {levels} levels at {ROW} bytes a row over \
                 {LEVELS_LENGTH} bytes"
            ),
        };
        inputs.push(Input::bytes("shape", shape.as_bytes()));
        if self.row == Row::RenderWrite {
            let clear: Vec<u8> = (Content::R_CLEAR.iter())
                .flat_map(|c| c.to_le_bytes())
                .collect();
            inputs.push(Input::bytes("clear-color", &clear));
        }
        Ok(inputs)
    }

    fn carried_transcript(&self) -> Result<Option<(u32, Transcript)>, String> {
        Ok(Some((CARRIED_RUNS, self.transcript()?)))
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let examples = match self.row.kernel() {
            true => {
                let loaded = EXAMPLES.loaded().map_err(|why| Abort {
                    at: "examples".to_owned(),
                    failure: Failure::named("FixtureNotRead", why),
                })?;
                Some(made(sites, "examples", side.library(&loaded.source()))?)
            }
            false => None,
        };
        let seen = made(sites, "sequence", side.tiled_texture(self.row, examples))?;
        for (site, seen) in seen {
            sites.value(site, Value::Lines(vec![seen.word()]));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A case a row, each named once, carrying the probe's answer with no allowance; the
    /// over-Managed rows each measured on its own device.
    #[test]
    fn every_row_is_a_case_carrying_the_probes_answer() {
        let cases = all();
        assert_eq!(cases.len(), Row::ALL.len());
        let mut names: Vec<&str> = cases.iter().map(|case| case.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Row::ALL.len());
        for (case, row) in cases.iter().zip(Row::ALL) {
            assert_eq!(case.name(), name(row));
            let (runs, transcript) = (case.carried_transcript())
                .expect("a carried answer")
                .expect("carried");
            assert_eq!(runs, CARRIED_RUNS);
            assert!(case.allowances().is_empty());
            let words = format!("{transcript:?}");
            for (_, seen) in row.metal() {
                assert!(words.contains(&seen.word()), "{}: {words}", case.name());
            }
            let chip = match case.metal_source() {
                MetalSource::Carried { measured_on, .. } => measured_on,
                other => panic!("{}: {other:?}", case.name()),
            };
            let want = match row {
                Row::OverManagedOneCopy => crate::recording::INTEL_UHD_GRAPHICS_630,
                _ => crate::recording::AMD_RADEON_PRO_5300M,
            };
            assert_eq!(chip, want, "{}", case.name());
            assert_eq!(case.shaders().expect("shaders").is_empty(), !row.kernel());
        }
    }
}
