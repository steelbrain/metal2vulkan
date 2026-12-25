//! Functions the device stitches of a library's stitchable ones
//! (`newLibraryWithStitchedDescriptor:error:`), and kernels that call them.
//!
//! The graphs are [`PROBE_GRAPHS`]: `fused(a, b, c)` is `product2(sum2(a, b), c)`, two calls, and
//! `fused4(a, b, c, d)` is `sum2(fused(a, b, c), d)`, three. The case reads what each stitched
//! function answers of itself, then runs the fixture's two kernels, each linked with the one it
//! calls, on the inputs 2, 3, 4 and 5.
//!
//! Metal's side stitches the library. The runtime's consumer hands it the bytes of a library its
//! Metal stitched, so the runtime's side reads one of the same structure
//! (`metal2vulkan_devtools::stitched`), and the graphs' own classes are the consumer's.

use crate::case::{call, made, Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::linked_runs::{Linked, LinkedOutcome, LinkedRun, Second};
use crate::recording::ShaderRef;
use crate::transcript::{Sites, Value};
use metal2vulkan_devtools::stitched::PROBE_GRAPHS;

/// The fixture of the stitchable functions and the kernels.
const FIXTURE: Fixture = Fixture {
    name: "stitched_caller",
    entry: "stitch_caller",
};

/// Each kernel, and the stitched function it calls.
const CALLS: [(&str, &str); 2] = [("stitch_caller", "fused"), ("stitch_caller4", "fused4")];

/// The case.
pub struct StitchedFunctions;

/// The family.
pub fn all() -> [StitchedFunctions; 1] {
    [StitchedFunctions]
}

/// `entry` linked with the stitched `function`, one thread storing one float.
fn run(entry: &'static str, function: &'static str) -> LinkedRun {
    LinkedRun {
        linked: vec![Linked::named(function)],
        second: Second::Words([2.0f32, 3.0, 4.0, 5.0].map(f32::to_bits).to_vec()),
        ..LinkedRun::new(entry, 1)
    }
}

impl Case for StitchedFunctions {
    fn name(&self) -> &'static str {
        "stitched-functions"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&CALLS.map(|(entry, _)| entry))
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes(
            "graphs",
            format!("{PROBE_GRAPHS:?}").as_bytes(),
        ));
        for (entry, function) in CALLS {
            inputs.push(Input::bytes(
                format!("run:{entry}"),
                &run(entry, function).fingerprint(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let stitched = made(
            sites,
            "stitched",
            side.stitched_library(library, &PROBE_GRAPHS),
        )?;
        for (entry, function) in CALLS {
            let at = format!("function/{function}");
            let facts = made(
                sites,
                &format!("{at}/made"),
                side.function_facts(stitched, function, &[]),
            )?;
            sites.push(facts.stated_node(at));
            let run = run(entry, function);
            let outcome: LinkedOutcome = call(
                sites,
                &format!("{entry}/run"),
                side.linked_run(library, &[stitched], &run),
                |_| Value::Absent,
            )?;
            sites.push(outcome.node(entry));
        }
        Ok(())
    }
}
