//! `uint4` and `float4` accesses at each word phase past a buffer's bound base: where Metal reads
//! and writes a vector whose AIR states `align 16` at an address that is a multiple of 4 only.
//!
//! The kernels are the owned fixture `vector_word_phases` (its source says what each thread does).
//! One compute pass runs `vwp_words` over two `uint` buffers bound at the case's offset, 0, 4, 8
//! or 12 (a `uint` buffer binds at any multiple of 4), so its vector accesses through cast
//! pointers land 0, 4, 8 or 12 bytes past a multiple of 16, then `vwp_vec16` over two `float4`
//! buffers bound at multiples of 16. One more case, `vector-word-phases-vec16-4-8`, binds
//! `vwp_words`'s at 0 and `vwp_vec16`'s 4 and 8 bytes past a multiple of 16
//! (`VEC16_AT_WORDS`): `float4` arguments (alignment 16) at multiples of 4 only, which Metal's API
//! validation refuses ("must be a multiple of 16") and plain Metal runs, each element at its own
//! address (`probes/misaligned_buffer_binds.m`). Two more, `vector-word-phases-stated-16-64` and
//! `vector-word-phases-stated-4-8`, run `sal_vec16` (the owned fixture `stated_alignments`) in its
//! place at those offsets: the same accesses through `float4 *` pointers cast from `float`
//! arguments, whose alignment is 4, so that the second is a bind Metal's API validation takes too.
//! Every buffer's bytes are read back whole, the bytes before
//! the bind offset and past the kernels' regions included, so an access placed anywhere but its
//! own address shows as words that moved. The inputs and the bind offsets are
//! `metal2vulkan_devtools::vector_word_phases`'s, whose `answer_at` is every access at its own
//! address; this module's tests hold Metal's recorded answer equal to it, and the runtime's
//! device test holds its own equal to it.
//!
//! Every input word is a normal `float`, so the kernels' negations and moves are exact on every
//! device, and every byte compares exactly. Nothing here can fault a GPU: one pass of two
//! dispatches of 64 threads, each access inside its buffer, no loop.

use crate::case::{made, Abort, Case, Input, MetalSource, Side};
use crate::compute_pass::{ComputePass, ComputeStep, Dispatching};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Region, Sites};
use metal2vulkan_devtools::vector_word_phases::{
    inputs, vec16_offsets, FIXTURE, OFFSETS, STATED, STATED_FIXTURE, THREADS, VEC16,
    VEC16_AT_WORDS, WORDS,
};

/// The case: `vwp_words`'s buffers bound at `offset`, `vwp_vec16`'s, or with `stated`
/// `sal_vec16`'s, at `vec16`.
pub struct VectorWordPhases {
    name: &'static str,
    offset: u64,
    vec16: (u64, u64),
    stated: bool,
}

/// The case whose `vwp_vec16` buffers are bound at multiples of 4 only ([`VEC16_AT_WORDS`]).
pub const VEC16_AT_WORDS_CASE: &str = "vector-word-phases-vec16-4-8";

/// One case per word phase, then [`VEC16_AT_WORDS_CASE`], then the two of `sal_vec16`.
pub fn all() -> Vec<VectorWordPhases> {
    let names = [
        "vector-word-phases-0",
        "vector-word-phases-4",
        "vector-word-phases-8",
        "vector-word-phases-12",
    ];
    let mut cases: Vec<VectorWordPhases> = names
        .into_iter()
        .zip(OFFSETS)
        .map(|(name, offset)| VectorWordPhases {
            name,
            offset,
            vec16: vec16_offsets(offset),
            stated: false,
        })
        .collect();
    cases.push(VectorWordPhases {
        name: VEC16_AT_WORDS_CASE,
        offset: 0,
        vec16: VEC16_AT_WORDS,
        stated: false,
    });
    for (name, vec16) in [
        ("vector-word-phases-stated-16-64", vec16_offsets(0)),
        ("vector-word-phases-stated-4-8", VEC16_AT_WORDS),
    ] {
        cases.push(VectorWordPhases {
            name,
            offset: 0,
            vec16,
            stated: true,
        });
    }
    cases
}

/// The buffers in the order the case makes them, and their bytes.
const BUFFERS: [&str; 4] = ["src", "dst", "a", "b"];

fn fixture(entry: &'static str) -> Fixture {
    Fixture {
        name: FIXTURE,
        entry,
    }
}

/// A buffer's bytes as one row of words, so a difference names the word that moved.
fn layout(length: usize) -> ByteLayout {
    let words = u32::try_from(length / 4).expect("words in a u32");
    ByteLayout {
        region: Region::Buffer {
            offset: 0,
            length: length as u64,
        },
        element: Element::U32,
        row_offset: 0,
        row_elements: words,
        row_pitch: 4 * words,
        rows: 1,
        image_pitch: 4 * words,
        images: 1,
        gaps: Gaps::Ignored,
    }
}

impl VectorWordPhases {
    /// The kernel over `a` and `b`, in its fixture.
    fn second(&self) -> Fixture {
        match self.stated {
            true => Fixture {
                name: STATED_FIXTURE,
                entry: STATED,
            },
            false => fixture(VEC16),
        }
    }

    /// The pass: `vwp_words` with `src` and `dst` at the case's offset, then `vwp_vec16` with `a`
    /// and `b` at the case's `vec16` offsets, each one threadgroup of [`THREADS`].
    fn steps(
        &self,
        (words, vec16): (crate::case::Handle, crate::case::Handle),
        buffers: &[crate::case::Handle; 4],
    ) -> Vec<ComputeStep> {
        let (a_at, b_at) = self.vec16;
        let dispatch = ComputeStep::DispatchThreadgroups {
            groups: [1, 1, 1],
            threads: [THREADS, 1, 1],
        };
        let bind = |buffer, offset, index| ComputeStep::Buffer {
            buffer,
            offset,
            index,
        };
        vec![
            ComputeStep::Pipeline(words),
            bind(buffers[0], self.offset, 0),
            bind(buffers[1], self.offset, 1),
            dispatch.clone(),
            ComputeStep::Pipeline(vec16),
            bind(buffers[2], a_at, 0),
            bind(buffers[3], b_at, 1),
            dispatch,
        ]
    }

    fn bytes() -> [Vec<u8>; 4] {
        let i = inputs();
        [i.src, i.dst, i.a, i.b]
    }
}

impl Case for VectorWordPhases {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for f in [fixture(WORDS), self.second()] {
            shaders.extend(f.shaders(&[f.entry])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let f = fixture(WORDS);
        let mut inputs = f.inputs()?;
        if self.stated {
            for mut input in self.second().inputs()? {
                input.name = format!("stated:{}", input.name);
                inputs.push(input);
            }
        }
        for (name, bytes) in BUFFERS.iter().zip(Self::bytes()) {
            inputs.push(Input::bytes(format!("buffer:{name}"), &bytes));
        }
        // The pass, with its bind offsets: a case re-pointed at another offset is another
        // question, so its recording cannot stand for this one.
        let handles = [crate::case::Handle(0); 4];
        let steps = self.steps((crate::case::Handle(0), crate::case::Handle(0)), &handles);
        inputs.push(Input::bytes(
            "pass",
            &ComputePass {
                dispatching: Dispatching::Serial,
                steps: &steps,
            }
            .words(),
        ));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = fixture(WORDS).library(side, sites, "library")?;
        let words = made(
            sites,
            "pipeline/words",
            side.compute_pipeline(library, WORDS),
        )?;
        let second = self.second();
        let library = match self.stated {
            true => second.library(side, sites, "library/stated")?,
            false => library,
        };
        let vec16 = made(
            sites,
            "pipeline/vec16",
            side.compute_pipeline(library, second.entry),
        )?;
        let bytes = Self::bytes();
        let mut buffers = [crate::case::Handle(0); 4];
        for ((held, name), b) in buffers.iter_mut().zip(BUFFERS).zip(&bytes) {
            *held = made(sites, &format!("buffer/{name}"), side.buffer(b))?;
        }
        let steps = self.steps((words, vec16), &buffers);
        let outcome = made(
            sites,
            "pass",
            side.compute_pass(&ComputePass {
                dispatching: Dispatching::Serial,
                steps: &steps,
            }),
        )?;
        sites.push(outcome.node("outcome", &steps));
        if let Some((at, failure)) = outcome.first_refusal() {
            return Err(Abort {
                at: format!("outcome/step/{at}/{}", steps[at].call()),
                failure: failure.clone(),
            });
        }
        for ((held, name), b) in buffers.iter().zip(BUFFERS).zip(&bytes) {
            let read = made(
                sites,
                &format!("read-back/{name}"),
                side.read_buffer(*held, 0, b.len()),
            )?;
            sites.push(Node::leaf(name, Observed::bytes(read, layout(b.len()))));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::Value;
    use metal2vulkan_devtools::vector_word_phases::answer_at;

    /// Metal's recorded answer at each word phase, and with `vwp_vec16`'s `float4` buffers at
    /// multiples of 4 only, is every access at its own address: the buffers
    /// `metal2vulkan_devtools::vector_word_phases::answer_at` gives, byte for byte, which the
    /// product's interpreter test and the runtime's device test hold their own answers to.
    #[test]
    fn metal_places_each_vector_at_its_own_address() {
        for case in all() {
            let recording = crate::recording::read(case.name)
                .unwrap_or_else(|e| panic!("{}: no recording: {e}", case.name));
            let want = answer_at(case.offset, case.vec16);
            let want = [want.src, want.dst, want.a, want.b];
            let mut answers = 0;
            for metal in &recording.answers {
                for outcome in &metal.outcomes {
                    answers += 1;
                    for (name, want) in BUFFERS.iter().zip(&want) {
                        let got = outcome
                            .transcript
                            .root
                            .child(name)
                            .map(|n| &n.observed.value);
                        assert!(
                            matches!(got, Some(Value::Bytes(b)) if b == want),
                            "{}: Metal's {name} is not every access at its own address",
                            case.name
                        );
                    }
                }
            }
            assert!(answers > 0, "{}: no Metal answer", case.name);
        }
    }

    /// Metal's API validation refuses [`VEC16_AT_WORDS_CASE`]'s binds, which plain Metal runs with
    /// every access at its own address (the test above): the recording's validated fact holds
    /// the validation's words for both `float4` buffers.
    #[test]
    fn metal_validation_refuses_the_word_aligned_float4_binds() {
        use crate::recording::Validated;
        let recording = crate::recording::read(VEC16_AT_WORDS_CASE)
            .unwrap_or_else(|e| panic!("{VEC16_AT_WORDS_CASE}: no recording: {e}"));
        assert!(!recording.answers.is_empty(), "no Metal answer");
        for metal in &recording.answers {
            assert!(
                matches!(&metal.validated, Validated::Stopped { message, .. }
                    if message.contains("must be a multiple of 16 but was set to 4")
                        && message.contains("must be a multiple of 16 but was set to 8")),
                "{VEC16_AT_WORDS_CASE}: the validated fact is {:?}",
                metal.validated
            );
        }
    }

    /// The four phase cases bind at the four word phases, with `vwp_vec16`'s buffers at
    /// multiples of 16, the next binds those 4 and 8 bytes past one, and `sal_vec16`'s two bind at
    /// each, under distinct names.
    #[test]
    fn the_cases_take_each_word_phase() {
        let cases = all();
        let binds: Vec<(u64, (u64, u64))> = cases.iter().map(|c| (c.offset, c.vec16)).collect();
        assert_eq!(
            binds,
            [
                (0, (16, 64)),
                (4, (32, 48)),
                (8, (48, 32)),
                (12, (64, 16)),
                (0, (4, 8)),
                (0, (16, 64)),
                (0, (4, 8))
            ]
        );
        let names: std::collections::BTreeSet<&str> = cases.iter().map(|c| c.name).collect();
        assert_eq!(names.len(), cases.len());
    }
}
