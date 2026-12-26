//! Words read as other types than they were written as, and pointers kept in structs, tables and
//! volatile memory.
//!
//! - `constants-read-as-other-types`: program-scope constants worked out from function constants, a
//!   struct's members read as words, lanes, bytes and floats; the bits of a constant counted.
//! - `constants-worked-out-by-branches-and-tables`: such constants by a branch and by an index
//!   into a table.
//! - `wide-lanes-read-as-narrow-ones`: products and shifts of 64-bit lanes, read as 32 and 16 bits.
//! - `pointers-stepped-turned-and-kept`: an address stepped as a number, a struct of pointers a
//!   function turns round, and words behind volatile pointers of a table.
//! - `a-switch-of-waits-before-a-wait-by-a-word`: a switch every thread takes the same way, whose
//!   arms wait for the threadgroup, and behind it a wait each thread reaches by a word of its own.
//! - `structs-of-pointers-of-any-space`: such structs copied, inside one another, and reached
//!   through a pointer that was null first.
//! - `threadgroup-memory-a-constant-leaves-out`: a threadgroup argument under a function constant,
//!   used behind that constant and behind a word that no thread finds set where it is left out.
//!
//! # Why this family is safe
//!
//! Dispatches of eight threads, without a loop but one of at most 32 rounds. Every read and write is
//! inside its buffer.

use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ, USAGE_WRITE};
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::DataType;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("constants-read-as-other-types", constants),
        Scene::new("constants-worked-out-by-branches-and-tables", ways),
        Scene::new("wide-lanes-read-as-narrow-ones", lanes),
        Scene::new("pointers-stepped-turned-and-kept", pointers),
        Scene::new("a-switch-of-waits-before-a-wait-by-a-word", waits),
        Scene::new("structs-of-pointers-of-any-space", spaces),
        Scene::new("threadgroup-memory-a-constant-leaves-out", left_out),
    ]
}

const BYTES: &str = "shader_programs/static_bytes";
const SLOTS: &str = "shader_programs/pointer_slots";
const SPACES: &str = "shader_programs/generic_slots";
const THREADS: u32 = 8;

/// One dispatch of `pipeline` over one threadgroup of [`THREADS`] threads, behind `steps`, with
/// `buffers` bound from slot 0.
fn dispatched(
    b: &mut Bench<'_>,
    pipeline: Handle,
    buffers: &[Handle],
    mut steps: Vec<ComputeStep>,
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
        grid: [THREADS, 1, 1],
        threads: [THREADS, 1, 1],
    });
    b.compute(&steps)
}

fn shown(
    b: &mut Bench<'_>,
    name: &str,
    buffer: Handle,
    words: u32,
    element: Element,
) -> Result<(), Abort> {
    let read = b.read(buffer, 4 * words as usize)?;
    b.shows(name, read, element, THREADS.min(words));
    Ok(())
}

/// `count` words from `from` on.
fn counting(b: &mut Bench<'_>, from: u32, count: u32) -> Result<Handle, Abort> {
    b.words(&(from..from + count).collect::<Vec<u32>>())
}

fn constants(b: &mut Bench<'_>) {
    for (name, x, n) in [
        ("small", 3.0f32, 4u32),
        ("every-byte", -0.1, 0x8421_0f35),
        ("zeros", 0.0, 0),
    ] {
        let values = [
            (DataType::Float, x.to_le_bytes().to_vec()),
            (DataType::UInt, n.to_le_bytes().to_vec()),
        ];
        let constants: Vec<ConstantValue> = (0..)
            .zip(values)
            .map(|(index, (data_type, bytes))| ConstantValue {
                at: ConstantAt::Index(index),
                data_type,
                bytes,
            })
            .collect();
        b.row(&format!("{name}/read"), |b| {
            let pipeline = b.kernel_with(BYTES, "sb_read", &constants)?;
            for at in 0..4 {
                let out = b.zeroed(48)?;
                let index = b.words(&[at])?;
                dispatched(b, pipeline, &[out, index], Vec::new())?;
                shown(b, &format!("at-{at}"), out, 12, Element::U32)?;
            }
            Ok(())
        });
        b.row(&format!("{name}/counted"), |b| {
            let pipeline = b.kernel_with(BYTES, "sb_counted", &constants)?;
            let out = b.zeroed(16)?;
            dispatched(b, pipeline, &[out], Vec::new())?;
            shown(b, "counted", out, 4, Element::U32)
        });
    }
}

fn ways(b: &mut Bench<'_>) {
    for (x, n, on) in [(3i32, 100u32, 1u8), (0, 6, 0), (-7, 1, 1)] {
        let values = [
            (DataType::Int, x.to_le_bytes().to_vec()),
            (DataType::UInt, n.to_le_bytes().to_vec()),
            (DataType::Bool, vec![on]),
        ];
        let constants: Vec<ConstantValue> = (0..)
            .zip(values)
            .map(|(index, (data_type, bytes))| ConstantValue {
                at: ConstantAt::Index(index),
                data_type,
                bytes,
            })
            .collect();
        b.row(&format!("{n}-by-{x}"), |b| {
            let fixture = "shader_programs/branched_constants";
            let pipeline = b.kernel_with(fixture, "bc_read", &constants)?;
            for at in 0..4 {
                let out = b.zeroed(20)?;
                let index = b.words(&[at])?;
                dispatched(b, pipeline, &[out, index], Vec::new())?;
                shown(b, &format!("at-{at}"), out, 5, Element::U32)?;
            }
            Ok(())
        });
    }
}

fn lanes(b: &mut Bench<'_>) {
    b.row("a-kernel", |b| {
        let from: Vec<u8> = (1..=2 * u64::from(THREADS + 1))
            .flat_map(|at| (at.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (at * 3)).to_le_bytes())
            .collect();
        let from = b.buffer(&from)?;
        let halves = b.zeroed(32 * THREADS as usize)?;
        let quarters = b.zeroed(8 * THREADS as usize)?;
        // A function of the library that reads no constant is made as any other.
        let pipeline = b.kernel(BYTES, "sb_lanes")?;
        dispatched(b, pipeline, &[from, halves, quarters], Vec::new())?;
        shown(b, "halves", halves, 8 * THREADS, Element::U32)?;
        let read = b.read(quarters, 8 * THREADS as usize)?;
        b.shows("quarters", read, Element::U16, 4);
        Ok(())
    });
}

fn pointers(b: &mut Bench<'_>) {
    let used = |buffers: [Handle; 2]| {
        vec![ComputeStep::UseResources {
            resources: buffers.map(PassResource::Buffer).to_vec(),
            usage: USAGE_READ | USAGE_WRITE,
        }]
    };
    let table = |b: &mut Bench<'_>, buffers: [Handle; 2]| {
        b.arguments(&buffers.map(|buffer| ArgumentSlot::Address { buffer, offset: 0 }))
    };
    b.row("an-address-stepped-as-a-number", |b| {
        let words = [counting(b, 100, 16)?, counting(b, 500, 16)?];
        let addresses = table(b, words)?;
        let pick = b.words(&[0, 3, 3, 1, 2, 3, 0, 0])?;
        let out = b.zeroed(4 * THREADS as usize)?;
        let pipeline = b.kernel(SLOTS, "ps_stepped")?;
        dispatched(b, pipeline, &[addresses, pick, out], used(words))?;
        shown(b, "read", out, THREADS, Element::U32)
    });
    b.row("a-struct-turned-round", |b| {
        let (x, y) = (counting(b, 10, 8)?, counting(b, 40, 8)?);
        let out = b.zeroed(4 * THREADS as usize)?;
        let pipeline = b.kernel(SLOTS, "ps_turned")?;
        dispatched(b, pipeline, &[x, y, out], Vec::new())?;
        shown(b, "read", out, THREADS, Element::U32)
    });
    b.row("volatile-pointers-of-a-thread-s-table", |b| {
        let (x, y) = (counting(b, 10, 24)?, counting(b, 40, 24)?);
        let pick = b.words(&[1, 0, 0, 1, 1, 1, 0, 0])?;
        let pipeline = b.kernel(SLOTS, "ps_volatile")?;
        dispatched(b, pipeline, &[x, y, pick], Vec::new())?;
        shown(b, "first", x, 24, Element::U32)?;
        shown(b, "second", y, 24, Element::U32)
    });
    b.row("volatile-pointers-of-a-table-in-memory", |b| {
        let words = [counting(b, 10, 8)?, counting(b, 40, 8)?];
        let rows = table(b, words)?;
        let pick = b.words(&[1, 0, 0, 1, 1, 1, 0, 0])?;
        let pipeline = b.kernel(SLOTS, "ps_volatile_rows")?;
        dispatched(b, pipeline, &[rows, pick], used(words))?;
        shown(b, "first", words[0], 8, Element::U32)?;
        shown(b, "second", words[1], 8, Element::U32)
    });
}

fn waits(b: &mut Bench<'_>) {
    for which in [0, 1, 5, 7, 8, 9] {
        for (name, go) in [("behind-it", 1), ("alone", 0)] {
            b.row(&format!("arm-{which}/{name}"), |b| {
                let which = b.words(&[which])?;
                let go = b.words(&[go; THREADS as usize])?;
                let out = b.zeroed(4 * THREADS as usize)?;
                let pipeline = b.kernel(SLOTS, "ps_waits")?;
                let held = ComputeStep::ThreadgroupMemory {
                    length: 4 * THREADS,
                    index: 0,
                };
                dispatched(b, pipeline, &[which, go, out], vec![held])?;
                shown(b, "words", out, THREADS, Element::U32)
            });
        }
    }
}

fn spaces(b: &mut Bench<'_>) {
    for (name, entry, each) in [
        ("copied-whole", "gs_copied", 1),
        ("reached-by-a-pointer", "gs_reached", 2),
    ] {
        b.row(name, |b| {
            let from: Vec<f32> = (0..16).map(|at| at as f32 + 0.5).collect();
            let from = b.floats(&from)?;
            let out = b.zeroed((4 * each * THREADS) as usize)?;
            let pipeline = b.kernel(SPACES, entry)?;
            dispatched(b, pipeline, &[out, from], Vec::new())?;
            shown(b, "told", out, each * THREADS, Element::F32)
        });
    }
}

fn left_out(b: &mut Bench<'_>) {
    for (name, on) in [("there", 1u8), ("left-out", 0)] {
        for (by, entry) in [
            ("the-constant", "lm_by_the_constant"),
            ("a-word", "lm_by_a_word"),
        ] {
            b.row(&format!("{name}/by-{by}"), |b| {
                let constant = ConstantValue {
                    at: ConstantAt::Index(0),
                    data_type: DataType::Bool,
                    bytes: vec![on],
                };
                let fixture = "shader_programs/left_out_memory";
                let pipeline = b.kernel_with(fixture, entry, &[constant])?;
                let out = b.zeroed(4 * THREADS as usize)?;
                let mut buffers = vec![out];
                if by == "a-word" {
                    buffers.push(b.words(&[on.into()])?);
                }
                let mut steps = Vec::new();
                if on == 1 {
                    steps.push(ComputeStep::ThreadgroupMemory {
                        length: 4 * THREADS,
                        index: 0,
                    });
                }
                dispatched(b, pipeline, &buffers, steps)?;
                shown(b, "words", out, THREADS, Element::U32)
            });
        }
    }
}
