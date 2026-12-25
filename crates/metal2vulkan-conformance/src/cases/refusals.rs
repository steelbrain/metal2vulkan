//! What Metal refuses to make, or a host wait ends without, beside what it takes
//! ([`crate::refusals`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`CONSTANTS`] | a kernel made with a constant's value of another type than it declares, by index and by name, a value for a constant it does not read or its library lacks, one constant set twice, and the kernel made right |
//! | [`PAST_THEIR_MEMORY`] | textures over a buffer and a texture buffer in a placement heap that end at the memory's last byte and past it, and what the one made reads after the others were refused |
//! | [`WAITS`] | `waitUntilSignaledValue:timeoutMS:` with no timeout and a short one for a value not reached and one reached, two threads that wait for different values, and a wait for a signal of the GPU's after waits that ended without one |
//!
//! A refused function is refused alone: every row after it is made of the same library.

use crate::case::{call, Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::linked_runs::{LinkedOutcome, LinkedRun, MadeBy};
use crate::recording::ShaderRef;
use crate::refusals::{RefusalProbe, HEAP_BYTES, HEAP_TEXELS, PLACES, SHORT_WAIT};
use crate::transcript::{Node, Observed, Sites, Value};
use metal2vulkan::metal::DataType;

/// The cases' names.
pub const CONSTANTS: &str = "function-constants-of-other-types";
pub const PAST_THEIR_MEMORY: &str = "creations-past-their-memory";
pub const WAITS: &str = "event-waits-that-end-unsignalled";

/// The library of [`CONSTANTS`]' kernel, which declares constant 0 a `uint`, 1 a `bool` and 2 a
/// `float`, and whose kernel reads 0 alone.
const LIBRARY: Fixture = Fixture::new("unspecialized_stage_functions");
const KERNEL: &str = "unspecialized_guarded";
const CONSTANT: &str = "optional_count";

/// The threads of [`CONSTANTS`]' dispatches.
const THREADS: u32 = 8;

/// The site a probe's node sits at.
const AT: &str = "probe";

/// The family's cases.
#[derive(Clone, Copy)]
pub enum Refusals {
    Constants,
    Probe(RefusalProbe),
}

/// The family.
pub fn all() -> [Refusals; 3] {
    [
        Refusals::Constants,
        Refusals::Probe(RefusalProbe::PastTheirMemory),
        Refusals::Probe(RefusalProbe::UnsignalledWaits),
    ]
}

/// The rows whose value is of another type than the constant, which Metal refuses. Each asks for the
/// creation alone: what a function made so writes is no answer of Metal's.
const OF_ANOTHER_TYPE: [&str; 4] = [
    "by-index/a-float",
    "by-index/an-int",
    "by-index/a-bool",
    "by-name/a-float",
];

/// [`CONSTANTS`]' rows.
fn constant_runs() -> Vec<(&'static str, LinkedRun)> {
    let at = |index, data_type, bytes: &[u8]| ConstantValue {
        at: ConstantAt::Index(index),
        data_type,
        bytes: bytes.to_vec(),
    };
    let named = |name: &str, data_type, bytes: &[u8]| ConstantValue {
        at: ConstantAt::Name(name.to_owned()),
        data_type,
        bytes: bytes.to_vec(),
    };
    let (five, real) = (5u32.to_le_bytes(), 5f32.to_le_bytes());
    let rows = [
        ("by-index/a-float", vec![at(0, DataType::Float, &real)]),
        ("by-index/an-int", vec![at(0, DataType::Int, &five)]),
        ("by-index/a-bool", vec![at(0, DataType::Bool, &[1])]),
        ("by-index/its-own", vec![at(0, DataType::UInt, &five)]),
        (
            "by-name/a-float",
            vec![named(CONSTANT, DataType::Float, &real)],
        ),
        (
            "by-name/its-own",
            vec![named(CONSTANT, DataType::UInt, &five)],
        ),
        (
            "one-the-kernel-does-not-read",
            vec![at(2, DataType::Float, &real)],
        ),
        (
            "an-index-the-library-lacks",
            vec![at(40, DataType::UInt, &five)],
        ),
        (
            "a-name-the-library-lacks",
            vec![named("no_such_constant", DataType::UInt, &five)],
        ),
        (
            "a-float-then-its-own",
            vec![at(0, DataType::Float, &real), at(0, DataType::UInt, &five)],
        ),
    ];
    let run = |values| LinkedRun {
        made: MadeBy::Constants(values),
        ..LinkedRun::new(KERNEL, THREADS)
    };
    rows.map(|(site, values)| (site, run(values))).to_vec()
}

impl Case for Refusals {
    fn name(&self) -> &'static str {
        match self {
            Self::Constants => CONSTANTS,
            Self::Probe(RefusalProbe::PastTheirMemory) => PAST_THEIR_MEMORY,
            Self::Probe(RefusalProbe::UnsignalledWaits) => WAITS,
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        match self {
            Self::Constants => LIBRARY.shaders(&[KERNEL]),
            Self::Probe(_) => Ok(Vec::new()),
        }
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(match self {
            Self::Constants => {
                let mut inputs = LIBRARY.inputs()?;
                for (site, run) in constant_runs() {
                    inputs.push(Input::bytes(format!("run:{site}"), &run.fingerprint()));
                }
                inputs
            }
            Self::Probe(RefusalProbe::PastTheirMemory) => {
                let mut inputs = vec![Input::bytes(
                    "heap",
                    &[HEAP_BYTES, HEAP_TEXELS.into()]
                        .map(u64::to_le_bytes)
                        .concat(),
                )];
                for place in PLACES {
                    let numbers = [place.length, place.offset, place.pitch(), place.end()];
                    inputs.push(Input::bytes(
                        format!("place:{}", place.name),
                        &numbers.map(u64::to_le_bytes).concat(),
                    ));
                }
                inputs
            }
            Self::Probe(RefusalProbe::UnsignalledWaits) => vec![Input::bytes(
                "short-wait-millis",
                &(SHORT_WAIT.as_millis() as u64).to_le_bytes(),
            )],
        })
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let probe = match self {
            Self::Constants => {
                let library = LIBRARY.library(side, sites, "library")?;
                for (site, run) in constant_runs() {
                    let outcome: LinkedOutcome = call(
                        sites,
                        &format!("{site}/run"),
                        side.linked_run(library, &[library], &run),
                        |_| Value::Absent,
                    )?;
                    // A side that makes one of these answers that alone.
                    let asked = match OF_ANOTHER_TYPE.contains(&site) {
                        true => LinkedOutcome {
                            ran: None,
                            ..outcome
                        },
                        false => outcome,
                    };
                    sites.push(asked.node(site));
                }
                return Ok(());
            }
            Self::Probe(probe) => *probe,
        };
        match side.refusal_probe(probe) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}
