//! One IOSurface the CPU and the GPU use in turn ([`crate::surface_turns`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`IN_TURN`] | the CPU writes the surface under a lock, a kernel reads it, a draw and a blit write parts of it, and the CPU reads it under a lock for reading alone and under one for writing too: each finds every write before its own, beside the bytes nobody wrote since |
//! | [`TWO_TEXTURES`] | two textures over one surface, each reading what a draw or a blit wrote through the other, on one queue in the next command buffer and on a second queue once it completed |
//! | [`MADE_BETWEEN`] | textures made after the surface was written, and let go right behind the commit of their own writes |
//! | [`TWO_SURFACES`] | two surfaces filled by the CPU, read and drawn over by the GPU and read back by turns, two rounds each |
//!
//! The rows are 256 bytes apart and hold 32 bytes of texels. What lies past the texels is not
//! compared: a GPU with memory of its own keeps none of it.

use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::surface_turns::{drawn, texels, Step, Turns, ROW, SIDE};
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const IN_TURN: &str = "surface-cpu-and-gpu-in-turn";
pub const TWO_TEXTURES: &str = "surface-through-two-textures";
pub const MADE_BETWEEN: &str = "surface-textures-made-between";
pub const TWO_SURFACES: &str = "surfaces-by-turns";

/// The fixture whose functions draw the rectangle and read the texels.
const FIXTURE: Fixture = Fixture::new("api_probes");
const ENTRIES: &[&str] = &["apr_rect", "apr_colour", "apr_texels"];

/// The site every case's node sits at.
const AT: &str = "surface";

/// A case of the family: its program.
pub struct SurfaceTurns {
    name: &'static str,
    turns: Turns,
}

/// The family.
pub fn all() -> [SurfaceTurns; 4] {
    [
        (IN_TURN, Turns::InTurn),
        (TWO_TEXTURES, Turns::TwoTextures),
        (MADE_BETWEEN, Turns::MadeBetween),
        (TWO_SURFACES, Turns::TwoSurfaces),
    ]
    .map(|(name, turns)| SurfaceTurns { name, turns })
}

impl Case for SurfaceTurns {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(ENTRIES)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        let laid = [u64::from(SIDE), ROW as u64];
        inputs.push(Input::bytes("laid", &laid.map(u64::to_le_bytes).concat()));
        for (at, step) in self.turns.steps().iter().enumerate() {
            let mut bytes = format!("{step:?}").into_bytes();
            match *step {
                Step::CpuWrites { turn, of, .. } | Step::Copy { turn, of, .. } => {
                    bytes.extend(texels(turn, of));
                }
                Step::Draw { turn, of, .. } => {
                    bytes.extend(drawn(turn, of).iter().flat_map(|word| word.to_le_bytes()));
                }
                _ => {}
            }
            inputs.push(Input::bytes(format!("step-{at}"), &bytes));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        match side.surface_turns(self.turns, library) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}
