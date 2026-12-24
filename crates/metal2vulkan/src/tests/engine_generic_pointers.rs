//! MSL 4.1's generic pointers, as compute pipelines of the owned fixture `engine/generic_pointers`
//! on committed profiles: `generic_spaces` (generic pointers into the device, thread and
//! threadgroup spaces, each of one space, read, written and asked their space), `generic_null`
//! (generic pointers the run may make null), `generic_slots`, `generic_fields` and
//! `generic_array` (generic pointers a struct holds: in the thread's struct read by reference, its
//! fields passed by value, and an array member passed as one aggregate), and `generic_captured`
//! and `generic_functor` (the struct read through its address another thread object holds: a
//! lambda's by-reference capture, and a functor whose call operator takes it as a generic
//! pointer) compile. `generic_mixed` (one generic pointer into the thread or the device space as
//! the run decides) and the kernels of `engine/mixed_pointers` (one written through, one that may be
//! null, one that goes round a loop from space to space) write on the CPU interpreter what the
//! fixtures' headers state of Metal.

use crate::air::ir::print::print;
use crate::budget::Budget;
use crate::device::Device;
use crate::error::Error;
use crate::library::{FunctionConstantValues, Library};
use crate::pipeline::testing::{description, engine_dir, llvm_assemble, meter, specialized_entry};
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};

use super::engine_pooled_cells::{answers, THREADS};

fn fixture() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("generic_pointers.ll"))
}

const PROFILES: [&str; 3] = ["lavapipe", "amd-780m-radv", "moltenvk-m3"];

/// Kernel `entry`'s pipeline on profile `stem`.
fn compiled(library: &Library, stem: &str, entry: &str) -> Result<(), Error> {
    let dev =
        Device::from_queries(description(stem).expect("committed description")).expect("device");
    let d = ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
        library.function(entry).expect("entry"),
    )));
    dev.compile_compute_pipeline(&d, &Budget::standard())
        .map(|_| ())
}

/// Kernel `entry` of `bc` as the compile specializes it, printed: the module a refusal's location
/// names an instruction of.
fn specialized(bc: &[u8], entry: &str) -> String {
    let none = FunctionConstantValues::defaults();
    match specialized_entry(bc, entry, &none, &[], &mut meter()) {
        Ok(e) => print(&e.module),
        Err(e) => format!("not specialized: {e}"),
    }
}

/// Generic pointers each of one space, the null pointer among them, compile on every profile.
#[test]
fn generic_pointers_of_one_space_compile() {
    let bc = fixture();
    let library = Library::from_air(&bc).expect("library");
    for stem in PROFILES {
        for entry in [
            "generic_spaces",
            "generic_null",
            "generic_slots",
            "generic_fields",
            "generic_array",
            "generic_captured",
            "generic_functor",
        ] {
            if let Err(e) = compiled(&library, stem, entry) {
                panic!("{stem} {entry}: {e}\n{}", specialized(&bc, entry));
            }
        }
    }
}

/// Kernel `entry` of fixture `file`, which writes `want` a thread over `in[i] = i`, eight threads
/// in one threadgroup, on every committed profile: compiled, past L3 and run on the CPU
/// interpreter.
fn writes(file: &str, entry: &str, want: impl Fn(usize) -> Vec<f32>) {
    let bc = llvm_assemble(&engine_dir().join(file));
    let input = (0..16u8).flat_map(|i| f32::from(i).to_le_bytes()).collect();
    let out = vec![0; (0..THREADS).map(|t| 4 * want(t).len()).sum()];
    for (stem, buffers, _) in answers(&bc, (entry, None), &[out, input]) {
        let words: Vec<f32> = (buffers[0].as_chunks::<4>().0.iter())
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        for (t, got) in words.chunks(words.len() / THREADS).enumerate() {
            assert_eq!(got, want(t), "{stem} {entry}: thread {t}");
        }
    }
}

/// `t` as a float.
fn f(t: usize) -> f32 {
    f32::from(u8::try_from(t).expect("a thread"))
}

/// A generic pointer into the thread or the device space as the run decides reads that space's
/// memory and answers its queries.
#[test]
fn a_generic_pointer_of_two_spaces_is_read_where_it_points() {
    writes("generic_pointers.ll", "generic_mixed", |t| {
        vec![f(t & 1) + if t < 4 { 210.0 } else { 100.0 }]
    });
}

/// One written through changes the memory of its space alone, and equals the pointer it was made
/// from.
#[test]
fn a_generic_pointer_of_two_spaces_is_written_where_it_points() {
    writes("mixed_pointers.ll", "mixed_store", |t| {
        let k = t & 1;
        let (mut local, mut device) = ([10.0, 11.0], [20.0, 21.0]);
        let (of, space) = match t < 4 {
            true => (&mut local, 2.0),
            false => (&mut device, 1.0),
        };
        of[k] += 0.5;
        let read = of[k] + 100.0 * space;
        let bit = |b| if b { 1.0 } else { 0.0 };
        let words = [read, local[k], bit(t < 4), 0.0];
        let more = [device[0], device[1], bit(t >= 4), 0.0];
        words.into_iter().chain(more).collect()
    });
}

/// One that may be null is in no space where it is, and equals null there alone.
#[test]
fn a_generic_pointer_of_two_spaces_may_be_null() {
    writes("mixed_pointers.ll", "mixed_null", |t| match t {
        0 | 1 => vec![2.0, 0.0, 11.0, 0.0],
        2..5 => vec![1.0, 0.0, 1.0, 1.0],
        _ => vec![4.0, 1.0, -1.0, 0.0],
    });
}

/// One that goes round a loop from the thread's memory to the threadgroup's and the device's.
#[test]
fn a_generic_pointer_goes_from_space_to_space() {
    writes("mixed_pointers.ll", "mixed_three", |t| {
        let read = |space: usize, i: usize| {
            let k = i & 1;
            let word = [f(k), f(t + k), 2.0 * f(k)][space - 1];
            word + 100.0 * f(space)
        };
        let (mut space, mut sum) = (2, 0.0);
        for i in 0..3 {
            sum += read(space, i);
            if i == t % 3 {
                space = 3;
            } else if i == (t + 1) % 3 {
                space = 1;
            }
        }
        vec![sum, f(space)]
    });
}
