//! What a committed command buffer that waits for a shared event sees of what the host writes
//! before it sets the event's value ([`crate::host_writes`]): a Shared texture's
//! `replaceRegion:`, the commands of an indirect command buffer the host resets and encodes, and a
//! heap texture the host makes, writes and names in an argument buffer. Each is a program with a
//! step of the host's between two of the GPU's.

use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::host_writes::{States, AFTER, BEFORE, PARAMS, SETTLING, SIDE};
use crate::recording::ShaderRef;
use crate::render::{RenderPipelineSpec, StageFunction};
use crate::transcript::{Digest, Node, Observed, Sites};

/// The case's name.
pub const HOST_WRITES: &str = "event-host-writes-behind-a-wait";

/// The owned fixture whose vertex function writes a word a vertex ([`States::draws`]).
const DRAWS: Fixture = Fixture {
    name: "icb_render_replay_template",
    entry: "icb_render_replay_template",
};

/// The owned fixture whose kernel reads a texel through an argument buffer ([`States::reads`]).
const READS: Fixture = Fixture {
    name: "ab_tier2",
    entry: "ab_read",
};

/// [`HOST_WRITES`].
pub struct HostWritesBehindAWait;

impl Case for HostWritesBehindAWait {
    fn name(&self) -> &'static str {
        HOST_WRITES
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for fixture in [DRAWS, READS] {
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

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for fixture in [DRAWS, READS] {
            for (kind, extension) in [("air", RUNTIME_TEXT), ("air-typed", METAL_TEXT)] {
                inputs.push(Input {
                    name: format!("{kind}:{}", fixture.entry),
                    digest: Digest::sha256(fixture.text(extension)?.as_bytes()),
                });
            }
        }
        inputs.push(Input::bytes("texel-bytes", &[BEFORE, AFTER]));
        inputs.push(Input::bytes("texture-side", &SIDE.to_le_bytes()));
        inputs.push(Input::bytes(
            "draw-parameters",
            &PARAMS.map(u32::to_le_bytes).concat(),
        ));
        inputs.push(Input::bytes(
            "settling-millis",
            &(SETTLING.as_millis() as u64).to_le_bytes(),
        ));
        Ok(inputs)
    }

    fn answers_vary(&self) -> bool {
        true
    }

    fn record_runs(&self) -> u32 {
        // Whether a write landed ahead of a read is an order: a field that flaps says so.
        5
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = |fixture: Fixture| {
            fixture.loaded().map_err(|why| Abort {
                at: "library".to_owned(),
                failure: Failure::named("FixtureNotRead", why),
            })
        };
        let library = made(
            sites,
            "draws/library",
            side.library(&loaded(DRAWS)?.source()),
        )?;
        let mut spec = RenderPipelineSpec::of(StageFunction::named(DRAWS.entry), None, &[]);
        spec.rasterization = false;
        spec.support_indirect_command_buffers = true;
        let draws = made(
            sites,
            "draws/pipeline",
            side.render_pipeline(library, &spec),
        )?;
        let library = made(
            sites,
            "reads/library",
            side.library(&loaded(READS)?.source()),
        )?;
        let reads = made(
            sites,
            "reads/pipeline",
            side.compute_pipeline(library, READS.entry),
        )?;
        match side.host_writes_behind_a_wait(States { draws, reads }) {
            Ok(seen) => sites.push(seen.node("seen")),
            Err(failure) => sites.push(Node::leaf("seen", Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}
