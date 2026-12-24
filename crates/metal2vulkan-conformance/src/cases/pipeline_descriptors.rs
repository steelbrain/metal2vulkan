//! What a render pipeline **descriptor** says about itself, and what `reset` puts back.
//!
//! `MTLRenderPipelineDescriptor` was exercised at ten of its thirty-five items: the nine fields
//! every drawing case sets, and the array of colour attachments. The other twenty-five are what a
//! program does **not** set — and therefore what Metal's own defaults decide — plus the
//! deprecated spelling of the sample count, the tessellation state, the per-stage buffer
//! mutability, the lists of supplied objects, and `reset`.
//!
//! The runtime holds every one of those defaults as a literal in
//! [`RenderPipelineDescriptor::new`](metal2vulkan::pipeline::RenderPipelineDescriptor::new) and
//! [`TessellationDescriptor::default`](metal2vulkan::pipeline::TessellationDescriptor), read off
//! Apple's documentation, and nothing in the tree ran Metal to check one.
//! [`crate::render_descriptors`] says which claim each getter is; this family is the three runs
//! that hold them.
//!
//! # The shapes, and why each is here
//!
//! - **the descriptor of a vertex function alone** (`pipeline-descriptor-defaults`): Metal's
//!   default for all thirty-odd other fields, which is the one shape that can say what a program
//!   gets for free. A fragment function is deliberately **not** set, so `fragmentFunction`'s nil is
//!   recorded as the nil it is;
//! - **the descriptor with every field stated** (`pipeline-descriptor-set`): each field away from
//!   its default and no two stated values equal ([`crate::render_descriptors::AWAY`]), read
//!   straight back. This is where an enumeration whose ordinals we numbered differently from Metal
//!   reads wrong rather than passing, and where the deprecated `sampleCount` is shown to be the
//!   same field as `rasterSampleCount`;
//! - **the same descriptor after `reset`** (`pipeline-descriptor-reset`): every field stated, then
//!   `reset`, then the vertex function set again. Its answer must be the first shape's, which is
//!   the only way to say "a reset descriptor is a fresh one" with both shapes in one recording.
//!   It reads every field the first shape does **except** the four per-stage lists of supplied
//!   objects, and that exclusion is itself a measurement: Metal's `reset` leaves
//!   `vertexPreloadedLibraries` **nil** where its `init` leaves a non-nil empty array, which
//!   `objc2-metal` 0.3.2 declares cannot happen and panics on. Nothing of the runtime's answers
//!   that question — it has no descriptor object to reset — so the shape leaves the four sites out
//!   ([`crate::render_descriptors::SuppliedLists`]).
//!
//! The third shape is the one with a counterpart worth naming: the runtime has no mutable
//! descriptor, so its `reset` is `RenderPipelineDescriptor::new` again (the coverage map says so),
//! and the case makes our side build the stated descriptor and then replace it — rather than skip
//! the setting, which would leave nothing for the reset to undo.
//!
//! # Exactness
//!
//! Every field is a number, a bool, a name or an ordinal. The family declares no tolerance and
//! announces nothing: no case touches a texture, a sampler, a float or the GPU.
//!
//! Five items are compared **at their default alone** — `binaryArchives`, the two preloaded-library
//! lists and the two linked-function objects — because the runtime takes each of them somewhere
//! other than the descriptor and a count is the one shape both sides can state. The four per-stage
//! ones are compared on the first two shapes and not the third.
//! [`crate::render_descriptors`] gives the reasoning; nothing is widened for it.
//!
//! # Why this family is safe
//!
//! No shape compiles a pipeline, allocates a resource, makes a command buffer or reaches a queue:
//! each makes one library, one or two functions of it, and a descriptor it reads and drops. The one
//! setter of Metal's that can end a process here is `setLabel:` with nil, which no shape sends.

use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render_descriptors::{DescriptorSpec, Shape};
use crate::transcript::{Digest, Node, Observed, Sites};

/// The site the library's make sits at.
const LIBRARY: &str = "library";

/// The site the descriptor's own answers sit at.
const FACTS: &str = "facts";

/// The fixture whose vertex function is a fullscreen triangle and whose fragment function returns
/// white: `color_write_masks`' own, which [`crate::cases::pipeline_facts`] also borrows, so this
/// family needs no fixture of its own.
const FIXTURE: &str = "rt6_resolves";
const VERTEX: &str = "rt6_resolve_full";
const FRAGMENT: &str = "rt6_resolve_white";

/// A case over one render pipeline descriptor's own facts.
pub struct PipelineDescriptorCase {
    name: &'static str,
    spec: DescriptorSpec<'static>,
}

/// Every case of the family.
pub fn all() -> Vec<PipelineDescriptorCase> {
    vec![
        // The floor: a descriptor carrying one vertex function. Every other field is Metal's own
        // default, and no case before this one asked Metal for any of them.
        PipelineDescriptorCase {
            name: "pipeline-descriptor-defaults",
            spec: DescriptorSpec::new(VERTEX, Shape::Defaults),
        },
        // Every field stated, each away from its default, read straight back: the round trip that
        // an enumeration numbered differently, or a getter wired to a neighbour's field, fails.
        PipelineDescriptorCase {
            name: "pipeline-descriptor-set",
            spec: DescriptorSpec::new(VERTEX, Shape::Set).with_fragment(FRAGMENT),
        },
        // The same, then `reset`, then the vertex function again: the answer must be the first
        // case's, field for field.
        PipelineDescriptorCase {
            name: "pipeline-descriptor-reset",
            spec: DescriptorSpec::new(VERTEX, Shape::Reset).with_fragment(FRAGMENT),
        },
    ]
}

impl PipelineDescriptorCase {
    fn loaded(&self) -> Fixture {
        Fixture {
            name: FIXTURE,
            entry: VERTEX,
        }
    }
}

impl Case for PipelineDescriptorCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = self.loaded();
        fixture.shaders(&[VERTEX])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = self.loaded();
        Ok(vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            // The spec is the whole of the rest of what the case feeds: the stage functions, the
            // shape, and — where the shape states anything — the stated table itself, so a table
            // that moves invalidates every recording of the family rather than passing against an
            // older one.
            Input::bytes("descriptor", &self.spec.words()),
            // The slot bounds the facts are read over. A record of three attachments compared
            // against a record of two is a different observation, so the bounds are inputs.
            Input::bytes(
                "slots",
                &[
                    crate::render_descriptors::READ_COLORS,
                    crate::render_descriptors::READ_BUFFERS,
                    crate::render_descriptors::READ_VERTEX_SLOTS,
                ]
                .iter()
                .flat_map(|bound| bound.to_le_bytes())
                .collect::<Vec<u8>>(),
            ),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.loaded().library(side, sites, LIBRARY)?;
        match side.render_descriptor_facts(library, &self.spec) {
            Ok(facts) => sites.push(facts.node(FACTS)),
            Err(failure) => {
                sites.push(Node::leaf(FACTS, Observed::value(failure.recorded())));
                return Err(Abort {
                    at: FACTS.to_owned(),
                    failure,
                });
            }
        }
        Ok(())
    }
}

/// The stated table holds no two equal numbers among the ones a getter could be crossed with, which
/// is the property that makes the set shape a measurement rather than a shape that passes by
/// coincidence.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_descriptors::AWAY;

    /// Every number the set shape states is distinct, so a side answering one getter out of
    /// another's field reads a different value.
    #[test]
    fn the_stated_numbers_are_all_different() {
        let numbers = [
            AWAY.sample_count,
            AWAY.max_vertex_amplification_count,
            AWAY.max_tessellation_factor,
            AWAY.max_vertex_call_stack_depth,
            AWAY.max_fragment_call_stack_depth,
        ];
        let unique: std::collections::BTreeSet<u32> = numbers.iter().copied().collect();
        assert_eq!(
            unique.len(),
            numbers.len(),
            "two stated numbers are equal, so a crossed getter would pass: {numbers:?}"
        );
    }

    /// Every slot the stated table names is inside the bounds the facts are read over, so a stated
    /// value always appears in the record. A table that stated colour attachment 5 while the facts
    /// read three would set a field no case ever looks at.
    #[test]
    fn every_stated_slot_is_read_back() {
        for color in AWAY.colors {
            assert!(
                color.index < crate::render_descriptors::READ_COLORS,
                "colour attachment {} is stated and never read",
                color.index
            );
        }
        for (index, _) in AWAY.vertex_buffers.iter().chain(AWAY.fragment_buffers) {
            assert!(
                *index < crate::render_descriptors::READ_BUFFERS,
                "buffer {index} is stated and never read"
            );
        }
        for attribute in AWAY.attributes {
            assert!(
                attribute.index < crate::render_descriptors::READ_VERTEX_SLOTS,
                "attribute {} is stated and never read",
                attribute.index
            );
        }
        for layout in AWAY.layouts {
            assert!(
                layout.index < crate::render_descriptors::READ_VERTEX_SLOTS,
                "layout {} is stated and never read",
                layout.index
            );
        }
    }

    /// The three shapes fingerprint differently, so no recording of one is read against another.
    #[test]
    fn the_three_shapes_have_three_fingerprints() {
        let words: std::collections::BTreeSet<Vec<u8>> =
            all().iter().map(|case| case.spec.words()).collect();
        assert_eq!(words.len(), all().len());
    }
}
