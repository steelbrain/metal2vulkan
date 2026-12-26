//! Words a kernel works out in ways few programs do.
//!
//! - `words-worked-out-from-function-constants`: bit counts, minimums, shifts and roundings whose
//!   operands are function constants alone.
//! - `results-stored-through-a-chosen-pointer`: `modf`, `frexp` and `sincos`, whose second results
//!   go to an element of an array that the thread chooses.
//! - `a-switch-whose-arms-wait`: a switch, the same for every thread of a threadgroup, whose arms
//!   each hold a barrier of their own, in a loop.
//! - `words-beside-a-pipeline-of-a-table`: words before and after the place of a compute pipeline
//!   state in a struct, at indices the thread chooses, from each array and from one of the two. The
//!   place itself holds nothing and is not read.
//!
//! # Why this family is safe
//!
//! One dispatch of at most sixteen threads a row, each access inside its buffer, and loops of at
//! most four turns.

use crate::case::{Abort, Handle};
use crate::compute_pass::ComputeStep;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::DataType;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("words-worked-out-from-function-constants", constants),
        Scene::new("results-stored-through-a-chosen-pointer", stores),
        Scene::new("a-switch-whose-arms-wait", waits),
        Scene::new("words-beside-a-pipeline-of-a-table", beside),
    ]
}

const FIXTURE: &str = "shader_programs/worked_words";

/// `threads` threads of one threadgroup under `pipeline`, behind `steps`, with `buffers` bound from
/// slot 0.
fn dispatched(
    b: &mut Bench<'_>,
    mut steps: Vec<ComputeStep>,
    pipeline: Handle,
    buffers: &[Handle],
    threads: u32,
) -> Result<(), Abort> {
    steps.push(ComputeStep::Pipeline(pipeline));
    for (index, &buffer) in (0..).zip(buffers) {
        steps.push(ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        });
    }
    steps.push(ComputeStep::DispatchThreads {
        grid: [threads, 1, 1],
        threads: [threads, 1, 1],
    });
    b.compute(&steps)
}

fn constants(b: &mut Bench<'_>) {
    for (name, mask, low, few, part) in [
        ("mixed", 0x00f3_1050u32, -7i32, 0x0c25u16, 2.75f32),
        ("ends", u32::MAX, i32::MIN + 1, 1, -0.5),
        ("small", 1, 40, u16::MAX, 0.125),
    ] {
        b.row(name, |b| {
            let values = [
                (DataType::UInt, mask.to_le_bytes().to_vec()),
                (DataType::Int, low.to_le_bytes().to_vec()),
                (DataType::UShort, few.to_le_bytes().to_vec()),
                (DataType::Float, part.to_le_bytes().to_vec()),
            ];
            let constants: Vec<ConstantValue> = (0..)
                .zip(values)
                .map(|(index, (data_type, bytes))| ConstantValue {
                    at: ConstantAt::Index(index),
                    data_type,
                    bytes,
                })
                .collect();
            let pipeline = b.kernel_with(FIXTURE, "ww_constants", &constants)?;
            let out = b.zeroed(64)?;
            dispatched(b, Vec::new(), pipeline, &[out], 1)?;
            let read = b.read(out, 64)?;
            b.shows("words", read, Element::U32, 4);
            Ok(())
        });
    }
}

fn stores(b: &mut Bench<'_>) {
    const THREADS: u32 = 8;
    b.row("arrays", |b| {
        // The second half is what the sines are of: zeros, whose sine and cosine are exact.
        let x = b.floats(&[
            1.25, -2.5, 0.75, 1024.0, -0.0625, 7.0, 3.5, -100.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
        ])?;
        let at = b.words(&[0, 3, 1, 2, 2, 0, 3, 1])?;
        let length = 4 * 16 * THREADS as usize;
        let out = b.zeroed(length)?;
        let pipeline = b.kernel(FIXTURE, "ww_stores")?;
        dispatched(b, Vec::new(), pipeline, &[x, at, out], THREADS)?;
        let read = b.read(out, length)?;
        b.shows("parts, powers, cosines, results", read, Element::F32, 16);
        Ok(())
    });
}

fn waits(b: &mut Bench<'_>) {
    const THREADS: u32 = 16;
    for which in [0, 1, 2, 5, 9, 20] {
        b.row(&format!("from-{which}"), |b| {
            let first = b.words(&[which])?;
            let turns = b.words(&[4])?;
            let out = b.zeroed(4 * THREADS as usize)?;
            let pipeline = b.kernel(FIXTURE, "ww_waits")?;
            let held = ComputeStep::ThreadgroupMemory {
                length: 4 * THREADS,
                index: 0,
            };
            dispatched(b, vec![held], pipeline, &[first, turns, out], THREADS)?;
            let read = b.read(out, 4 * THREADS as usize)?;
            b.shows("words", read, Element::U32, 8);
            Ok(())
        });
    }
}

fn beside(b: &mut Bench<'_>) {
    for (name, entry) in [("each", "ww_beside"), ("either", "ww_either")] {
        b.row(name, |b| {
            let table = b.words(&[11, 12, 13, 14, 0, 0, 21, 22, 23, 24])?;
            let at = b.words(&[0, 0, 1, 1, 2, 2, 3, 3])?;
            let out = b.zeroed(64)?;
            let pipeline = b.kernel(FIXTURE, entry)?;
            dispatched(b, Vec::new(), pipeline, &[table, at, out], 8)?;
            let read = b.read(out, 64)?;
            b.shows("read", read, Element::U32, 8);
            Ok(())
        });
    }
}
