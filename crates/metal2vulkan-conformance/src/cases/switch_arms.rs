//! SIMD-group and quad-group operations in the arms of a switch that threads of several selector
//! values take.
//!
//! The threads that take an arm of a Metal switch run it together, so a `simd_sum` in the default
//! arm counts the threads of every value without a label of its own. An `OpSwitch` keeps together
//! the invocations of one selector value alone: "Invocations with different 'Selector' values
//! executing the same 'case construct' *may* be partitioned into the same tangle"
//! (`SPV_KHR_maximal_reconvergence`, "Divergence"), and a driver that parts them counts fewer.
//!
//! Each kernel of the owned fixture `switch_arms` is one row of 64 threads in one threadgroup, two
//! SIMD-groups of 32: a default arm, an arm of several labels, a quad's operation, an operation in
//! a function the arm calls, one in a loop of four trips, and an arm another falls into. A thread
//! writes one word, and every value is a thread's index or a sum of indices.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Bindings, Case, Input, MetalSource, Side};
use crate::fixture::{Fixture, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::shader_programs::reconvergence_notice;
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};

const FIXTURE: &str = "switch_arms";

/// The threads of a row, one threadgroup of them.
const THREADS: usize = 64;

/// Every kernel of the fixture.
const KERNELS: [&str; 6] = [
    "sa_default",
    "sa_labels",
    "sa_quad",
    "sa_call",
    "sa_loop",
    "sa_falls",
];

pub struct SwitchArms;

impl Case for SwitchArms {
    fn name(&self) -> &'static str {
        "switch-arms"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        reconvergence_notice()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for entry in KERNELS {
            let fixture = Fixture {
                name: FIXTURE,
                entry,
            };
            shaders.extend(fixture.shaders(&[entry])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![Input::bytes(
            "library",
            Fixture::new(FIXTURE).text(RUNTIME_TEXT)?.as_bytes(),
        )])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        for entry in KERNELS {
            let at = |site: &str| format!("{entry}/{site}");
            let pipeline = made(
                sites,
                &at("pipeline"),
                side.compute_pipeline(library, entry),
            )?;
            let out = made(sites, &at("buffer/out"), side.zeroed_buffer(4 * THREADS))?;
            let threads = [THREADS as u32, 1, 1];
            let command_buffer = made(
                sites,
                &at("dispatch"),
                side.dispatch_threads(pipeline, &Bindings::new(&[], &[out]), &[], threads, threads),
            )?;
            call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let words = call(
                sites,
                &at("read-back"),
                side.read_buffer(out, 0, 4 * THREADS),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(
                at("threads"),
                Observed::bytes(
                    words,
                    ByteLayout::buffer(0, 4 * THREADS as u64, Element::U32),
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Over the threads of `t`'s group of `size` that `takes` holds for: the sum of `value`.
    fn sum(t: u32, size: u32, takes: impl Fn(u32) -> bool, value: impl Fn(u32) -> u32) -> u32 {
        let first = t / size * size;
        (first..first + size).filter(|&k| takes(k)).map(value).sum()
    }

    /// What thread `t` of `entry` writes where every thread of an arm runs it together.
    fn together(entry: &str, t: u32) -> u32 {
        let first = t / 32 * 32;
        match (entry, t & 3) {
            ("sa_default", 0) => t + 1,
            ("sa_default", 1) => first + 29 + 1000,
            ("sa_default", _) => sum(t, 32, |k| k & 3 >= 2, |k| k) + 2000,
            ("sa_labels", _) => {
                let labels = |k: u32| matches!(k & 7, 1 | 4 | 6);
                match t & 7 {
                    1 | 4 | 6 => sum(t, 32, labels, |k| k) + 1000,
                    2 => first + 2 + 2000,
                    3 | 5 => t * 3,
                    _ => t * 5,
                }
            }
            ("sa_quad", 0) => t,
            ("sa_quad", 1) => t + 500,
            ("sa_quad", _) => sum(t, 4, |k| k & 3 >= 2, |k| k) + 1000,
            ("sa_call", 0) => t,
            ("sa_call", 2) => t + 500,
            ("sa_call", _) => sum(t, 32, |k| k & 1 == 1, |k| k) * 2 + 3000,
            ("sa_loop", _) => (0..4u32).fold(0, |r, i| match (t + i) & 3 {
                0 => r + t,
                1 => r * 3 + 1,
                _ => r + (sum(t, 32, |k| (k + i) & 3 >= 2, |k| k + i) << i),
            }),
            ("sa_falls", 3) => t + 9,
            ("sa_falls", _) => {
                let value = |k: u32| if k & 3 == 0 { k * 7 + 1 } else { k };
                sum(t, 32, |k| k & 3 < 3, value) + 1000
            }
            _ => panic!("no kernel {entry}"),
        }
    }

    /// Metal's threads of one arm run it together in every row.
    #[test]
    fn metal_runs_the_threads_of_an_arm_together() {
        let recording = crate::recording::read("switch-arms").expect("the recording");
        let root = &recording.answers[0].outcomes[0].transcript.root;
        for entry in KERNELS {
            let name = format!("{entry}/threads");
            let node = (root.child(&name)).unwrap_or_else(|| panic!("no site {name}"));
            let Value::Bytes(bytes) = &node.observed.value else {
                panic!("{name} holds no bytes");
            };
            assert_eq!(bytes.len(), 4 * THREADS, "{name}");
            for (t, word) in (0..).zip(bytes.as_chunks::<4>().0) {
                let word = u32::from_le_bytes(*word);
                assert_eq!(word, together(entry, t), "{name}: thread {t}");
            }
        }
    }
}
