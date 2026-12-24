//! Which commit takes a Managed buffer's named range to the GPU, one case a reader
//! ([`crate::managed_naming::Way`]): a compute slot, a declaration by `useResource:usage:`, a
//! reach through the buffer's address alone, a vertex slot with a draw, and a blit copy's source.
//! [`crate::managed_naming`] states the sequence and what each reader answers.
//!
//! # Where Metal's answer comes from
//!
//! Carried, from a table measured on an AMD Radeon Pro 5300M under macOS 26.7.1, 8 rounds a
//! reader, by a probe of the same sequence (jobs 81602 and 81644): the readers that name the
//! buffer read the bytes as of their own commit, and the reader through the address the bytes the
//! GPU's copy last took. The oracle keeps one copy of a Managed buffer (`hasUnifiedMemory` true),
//! so its run would answer another question, and record mode keeps the measured table.
//! `managed-named-address-one-copy` carries the same probe's answer on an Intel UHD Graphics 630
//! (jobs 81603 and 81645), which keeps one copy: the bytes as of the reader's commit. The site
//! holds which of the sequence's three contents the reader read, which is what the table states;
//! the probe's own bytes are not the case's.
//!
//! # Where it compares
//!
//! The reader through the address alone is two cases, one for a device that keeps two copies of a
//! Managed buffer and one for a device that keeps one, and each venue's other one reads the
//! venue's gap. The other rows read the bytes as of their commit in either form, as the 5300M's
//! and the 630's did.
//!
//! # Why it is safe
//!
//! Every reader reads 256 bytes of a live buffer: two kernels of one thread an element, one
//! triangle over a 4 by 4 target, and blit copies and fills inside their buffers. Every wait is
//! bounded.

use crate::case::{answered, made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::managed_naming::{Content, Libraries, Read, Way};
use crate::recording::ShaderRef;
use crate::replay::NOTICES_SITE;
use crate::transcript::{Sites, Transcript, Value};

/// The fixture of the compute slot's and the vertex slot's readers.
const EXAMPLES: Fixture = Fixture {
    name: "examples/runtime_examples",
    entry: "scale_and_offset",
};

/// The fixture of the readers through the address.
const POINTERS: Fixture = Fixture {
    name: "ab_pointers",
    entry: "ab_address",
};

/// The carried measurement, and where it is written down.
const CARRIED_FROM: &str = "an AMD Radeon Pro 5300M measurement under macOS 26.7.1, 8 rounds a \
                            reader (jobs 81602 and 81644), which found that a named Managed range \
                            reaches the GPU at the first commit whose encoders name the buffer, \
                            with its bytes as of that commit, and that a buffer no encoder names \
                            keeps the bytes its GPU copy last took";

/// The carried measurement of the reader on a device that keeps one copy.
const CARRIED_ONE_COPY_FROM: &str = "an Intel UHD Graphics 630 measurement under macOS 26.7.1, 8 \
                                     rounds a reader (jobs 81603 and 81645), which keeps one copy \
                                     of a Managed buffer: every reader read the bytes as of its \
                                     own commit";

/// Why record mode must not replace the carried table on the oracle.
const NEVER_RE_RECORD: &str = "the oracle keeps one copy of a Managed buffer (hasUnifiedMemory \
                               true), so its run answers what one copy holds, not which commit \
                               takes a range to a second copy";

/// The rounds the carried measurement stands on.
const CARRIED_RUNS: u32 = 8;

/// One case of the family: its name, its reader, and what the 5300M's reader read.
pub struct ManagedNaming {
    name: &'static str,
    way: Way,
    metal: Content,
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    let case = |name, way, metal| -> Box<dyn Case> { Box::new(ManagedNaming { name, way, metal }) };
    vec![
        case(
            "managed-named-compute-slot",
            Way::ComputeSlot,
            Content::Later,
        ),
        case("managed-named-declared", Way::Declared, Content::Later),
        case("managed-named-address-only", Way::Address, Content::Synced),
        case(
            "managed-named-address-one-copy",
            Way::AddressOneCopy,
            Content::Later,
        ),
        case("managed-named-vertex-slot", Way::VertexSlot, Content::Later),
        case("managed-named-blit-source", Way::BlitSource, Content::Later),
    ]
}

/// The two fixtures' texts in both dialects.
fn shaders_of() -> Result<Vec<ShaderRef>, String> {
    let mut shaders = Vec::new();
    for fixture in [EXAMPLES, POINTERS] {
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{}{extension}", fixture.name),
                entry: fixture.entry.to_owned(),
                source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
            });
        }
    }
    Ok(shaders)
}

impl ManagedNaming {
    /// The sites a run that read `content` emits.
    fn transcript(&self, content: Content) -> Result<Transcript, String> {
        let mut sites = Sites::new();
        sites.push(crate::case::inputs_node(&self.inputs()?));
        sites.leaf("examples", answered());
        sites.leaf("pointers", answered());
        sites.leaf("sequence", answered());
        sites.value("reads", reads(Read::Content(content)));
        sites.notices(NOTICES_SITE, &[] as &[&str]);
        Ok(sites.finish())
    }
}

/// The value the `reads` site holds.
fn reads(read: Read) -> Value {
    Value::Lines(vec![read.word().to_owned()])
}

impl Case for ManagedNaming {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        let (from, chip) = match self.way {
            Way::AddressOneCopy => (
                CARRIED_ONE_COPY_FROM,
                crate::recording::INTEL_UHD_GRAPHICS_630,
            ),
            _ => (CARRIED_FROM, crate::recording::AMD_RADEON_PRO_5300M),
        };
        MetalSource::carried_only(from, NEVER_RE_RECORD).measured_on(chip)
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shaders_of()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for (fixture, short) in [(EXAMPLES, "examples"), (POINTERS, "pointers")] {
            inputs.push(Input::bytes(
                format!("air:{short}"),
                fixture.text(RUNTIME_TEXT)?.as_bytes(),
            ));
            inputs.push(Input::bytes(
                format!("air-typed:{short}"),
                fixture.text(METAL_TEXT)?.as_bytes(),
            ));
        }
        for content in Content::ALL {
            inputs.push(Input::bytes(
                format!("contents:{content:?}"),
                &content.bytes(),
            ));
        }
        inputs.push(Input::bytes("reader", self.way.name().as_bytes()));
        Ok(inputs)
    }

    fn carried_transcript(&self) -> Result<Option<(u32, Transcript)>, String> {
        Ok(Some((CARRIED_RUNS, self.transcript(self.metal)?)))
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let load = |fixture: Fixture, at: &str| {
            fixture.loaded().map_err(|why| Abort {
                at: at.to_owned(),
                failure: Failure::named("FixtureNotRead", why),
            })
        };
        let (examples, pointers) = (load(EXAMPLES, "examples")?, load(POINTERS, "pointers")?);
        let examples = made(sites, "examples", side.library(&examples.source()))?;
        let pointers = made(sites, "pointers", side.library(&pointers.source()))?;
        let libraries = Libraries { examples, pointers };
        let read = made(sites, "sequence", side.managed_naming(self.way, libraries))?;
        sites.value("reads", reads(self.way.read(&read)));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Six cases, each named once: a reader each carrying the 5300M's answer (the bytes the GPU's
    /// copy last took for the reader through the address alone, the bytes as of the reader's commit
    /// for every other), and the reader through the address again carrying the 630's.
    #[test]
    fn every_reader_is_a_case_carrying_the_measured_answer() {
        let cases = all();
        assert_eq!(cases.len(), 6);
        let mut names: Vec<&str> = cases.iter().map(|case| case.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 6);
        for case in &cases {
            let (runs, transcript) = (case.carried_transcript())
                .expect("a carried answer")
                .expect("carried");
            assert_eq!(runs, CARRIED_RUNS);
            assert!(case.allowances().is_empty());
            let words = format!("{transcript:?}");
            let (chip, content) = match case.name() {
                "managed-named-address-only" => {
                    (crate::recording::AMD_RADEON_PRO_5300M, Content::Synced)
                }
                "managed-named-address-one-copy" => {
                    (crate::recording::INTEL_UHD_GRAPHICS_630, Content::Later)
                }
                _ => (crate::recording::AMD_RADEON_PRO_5300M, Content::Later),
            };
            let MetalSource::Carried { measured_on, .. } = case.metal_source() else {
                panic!("{}: not carried", case.name());
            };
            assert_eq!(measured_on, chip, "{}", case.name());
            assert!(words.contains(content.word()), "{}: {words}", case.name());
        }
    }
}
