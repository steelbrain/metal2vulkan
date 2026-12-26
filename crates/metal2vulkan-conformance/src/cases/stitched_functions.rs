//! Functions the device stitches of a library's stitchable ones
//! (`newLibraryWithStitchedDescriptor:error:`), and kernels that call them.
//!
//! The graphs are [`PROBE_GRAPHS`]: `fused(a, b, c)` is `product2(sum2(a, b), c)`, two calls, and
//! `fused4(a, b, c, d)` is `sum2(fused(a, b, c), d)`, three. The case reads what each stitched
//! function answers of itself, then runs the fixture's two kernels, each linked with the one it
//! calls, on the inputs 2, 3, 4 and 5.
//!
//! [`STITCHED_PAIR`] is `stitch_add(a, b)`, a function of two inputs that its kernel declares and
//! calls with three.
//!
//! Metal's side stitches the library. The runtime's consumer hands it the bytes of a library its
//! Metal stitched, so the runtime's side reads one of the same structure
//! (`metal2vulkan_devtools::stitched`), and the graphs' own classes are the consumer's.

use crate::case::{call, made, Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::linked_runs::{Linked, LinkedOutcome, LinkedRun, Second};
use crate::recording::ShaderRef;
use crate::transcript::{Sites, Value};
use metal2vulkan_devtools::linked_signatures::STITCHED_PAIR;
use metal2vulkan_devtools::stitched::{Graph, PROBE_GRAPHS};

/// One case: the fixture of the stitchable functions and the kernels, the graphs, and each kernel
/// with the stitched function it calls and the words it writes.
pub struct StitchedFunctions {
    name: &'static str,
    fixture: Fixture,
    graphs: &'static [Graph<'static>],
    calls: &'static [(&'static str, &'static str, u32)],
}

/// The family.
pub fn all() -> [StitchedFunctions; 2] {
    [
        StitchedFunctions {
            name: "stitched-functions",
            fixture: Fixture {
                name: "stitched_caller",
                entry: "stitch_caller",
            },
            graphs: &PROBE_GRAPHS,
            calls: &[
                ("stitch_caller", "fused", 1),
                ("stitch_caller4", "fused4", 1),
            ],
        },
        StitchedFunctions {
            name: "stitched-function-of-fewer-inputs",
            fixture: Fixture {
                name: "linked_signature_caller",
                entry: "k_stitched_extra",
            },
            graphs: &[STITCHED_PAIR],
            calls: &[("k_stitched_extra", "stitched_pair", 2)],
        },
    ]
}

/// `entry` linked with the stitched `function`, one thread writing `words` words.
fn run(&(entry, function, words): &(&'static str, &'static str, u32)) -> LinkedRun {
    LinkedRun {
        linked: vec![Linked::named(function)],
        second: Second::Words([2.0f32, 3.0, 4.0, 5.0].map(f32::to_bits).to_vec()),
        words,
        ..LinkedRun::new(entry, 1)
    }
}

impl Case for StitchedFunctions {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let entries: Vec<&str> = self.calls.iter().map(|call| call.0).collect();
        self.fixture.shaders(&entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture.inputs()?;
        inputs.push(Input::bytes(
            "graphs",
            format!("{:?}", self.graphs).as_bytes(),
        ));
        for call in self.calls {
            inputs.push(Input::bytes(
                format!("run:{}", call.0),
                &run(call).fingerprint(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.fixture.library(side, sites, "library")?;
        let stitched = made(
            sites,
            "stitched",
            side.stitched_library(library, self.graphs),
        )?;
        for made_of in self.calls {
            let (entry, function, _) = *made_of;
            let at = format!("function/{function}");
            let facts = made(
                sites,
                &format!("{at}/made"),
                side.function_facts(stitched, function, &[]),
            )?;
            sites.push(facts.stated_node(at));
            let run = run(made_of);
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
