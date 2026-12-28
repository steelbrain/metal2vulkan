//! Structures walked by pointers to their bytes, or to the one kind of number they hold, under a
//! device cfg on every device of the cfg's kind: the walks no recording of Metal's can hold.
//!
//! Two kinds, kept apart here:
//! - what Metal's language defines: any byte of an object, a constant table's included, read or
//!   written through a `char` pointer to the object. Metal's own compiler gives other words for some
//!   of these (seen on the M3 Max), so the program's own bytes are what each answer is held to;
//! - what it leaves undefined: a pointer to a member array of shorts, halves or words walked past
//!   that array's end, and a `char` pointer to one member walked into another. Metal owes no answer
//!   there. Ours is the bytes that lie there, which costs nothing, and these tests hold it as ours.

use crate::tests::command::on_device::{dispatched, each_device};
use crate::tests::opencl_mode::{words, words_buffer};
use crate::{ComputePipelineDescriptor, Device, FunctionDescriptor, Library, StageSource};
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

/// The library of `shader_programs/NAME`, built with and without optimization.
fn libraries(name: &str) -> [(String, Library); 2] {
    [name.to_string(), format!("{name}_o0")].map(|name| {
        let program = fixtures_dir().join(format!("shader_programs/{name}.ll"));
        let library = Library::from_air(&llvm_assemble(&program)).expect("the library");
        (name, library)
    })
}

/// The `count` words that `threads` threads of `kernel` write to buffer 0, given those of buffer 1.
fn written(
    device: &Device,
    (name, library): &(String, Library),
    kernel: &str,
    threads: u32,
    given: &[u32],
    count: usize,
) -> Vec<u32> {
    let what = format!("{name}: {kernel}");
    let function = library.function(kernel).expect("the kernel");
    let descriptor =
        ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)));
    let state = (device
        .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
    .unwrap_or_else(|error| panic!("{what}: {error}"));
    let output = words_buffer(device, &vec![0xDDDD_DDDD; count]);
    let input = words_buffer(device, given);
    dispatched(&what, device, &state, |encoder| {
        encoder.set_buffer(Some(&output), 0, 0)?;
        encoder.set_buffer(Some(&input), 0, 1)?;
        encoder.dispatch_threads([threads, 1, 1], [threads, 1, 1])
    });
    words(&output)
}

/// Where each thread of `walked_bytes` starts.
const STARTS: [u32; 8] = [3, 0, 7, 19, 2, 11, 40, 5];

/// The bytes of a structure of bools, by a `char` pointer to it, which the language defines; and a
/// structure's shorts, halves and words past the member array their pointer starts at, which it does
/// not: the bytes there are our own answer. Metal gives the same words at one of its compiler's
/// settings, where the conformance cases `structures-walked-by-their-bytes*` compare them; ours are
/// the same at both.
#[test]
fn both_settings_walk_past_an_array_alike() {
    let libraries = libraries("walked_bytes");
    each_device(|name, _, device| {
        for (kernel, place, count) in [
            ("shorts", 1, 11),
            ("halves", 1, 7),
            ("words", 1, 9),
            ("flags", 4, 8),
        ] {
            let given: Vec<u32> = STARTS.into_iter().chain([place, 0, 0, 0]).collect();
            let [one, other] = libraries
                .each_ref()
                .map(|library| written(&device, library, kernel, 8, &given, 8 * count));
            assert_eq!(one, other, "{name}: {kernel}");
        }
    });
}

/// The bytes of a constant table, by a `char` pointer to one of its structures, which the language
/// defines: three of its first array's six, and three of the vector's twelve after it.
#[test]
fn a_constant_tables_bytes_are_read_past_its_first_array() {
    let first = [[1, 2, 3, 4, 5, 6], [0xFF, 0xFE, 0xFD, 0xFC, 0xFB, 0xFA]];
    let after: [[i32; 3]; 2] = [[0x0708_090A, 11, 12], [-7, -8, -9]];
    let places = [1, 5, 9];
    let want: Vec<u32> = (STARTS.iter())
        .flat_map(|start| {
            let of = (start % 2) as usize;
            let after: Vec<u8> = after[of].iter().flat_map(|n| n.to_le_bytes()).collect();
            let near = places.map(|place: usize| first[of][place % 6]);
            near.into_iter()
                .chain(places.map(|place| u32::from(after[place])))
        })
        .collect();
    let given: Vec<u32> = STARTS.into_iter().chain([1, 5, 9, 0]).collect();
    let libraries = libraries("walked_bytes");
    each_device(|name, _, device| {
        for library in &libraries {
            let held = written(&device, library, "table", 8, &given, want.len());
            assert_eq!(held, want, "{name}: {}", library.0);
        }
    });
}
