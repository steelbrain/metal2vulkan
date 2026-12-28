//! Structures walked by pointers to their bytes, or to the one kind of number they hold, and unions,
//! under a device cfg on every device of the cfg's kind: the reads no recording of Metal's can hold.
//!
//! The walks are of two kinds, kept apart here:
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

/// The `count` words that `threads` threads of `kernel` write to the first of the two buffers `at`,
/// given those of the second.
fn written(
    device: &Device,
    (name, library): &(String, Library),
    (kernel, at): (&str, [u32; 2]),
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
        encoder.set_buffer(Some(&output), 0, at[0])?;
        encoder.set_buffer(Some(&input), 0, at[1])?;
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
                .map(|library| written(&device, library, (kernel, [0, 1]), 8, &given, 8 * count));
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
            let held = written(&device, library, ("table", [0, 1]), 8, &given, want.len());
            assert_eq!(held, want, "{name}: {}", library.0);
        }
    });
}

/// Kernels drawn by lot, by `scripts/drawn-programs/walked_structures.py`: each sets a structure of its
/// own, writes and reads its bytes at places the run picks among its members, and hashes every member.
/// The words are those of the script's model of the structure's bytes. A pointer to the whole structure
/// is the language's own; one that starts at a member and leaves it is our own answer.
#[test]
fn structures_walked_by_lot_hold_their_bytes() {
    hold_their_words(
        "walked_by_lot",
        (20, 16),
        &[7, 1, 0x10, 3, 0x8000_0001, 12, 0xFFFF, 5],
    );
}

/// Kernels drawn by lot, by `scripts/drawn-programs/drawn_unions.py`: each sets unions of its own,
/// writes their members, copies one to the other, and hashes the numbers of every member. The words
/// are those of the script's model of the unions' bytes, all of them the language's own; Metal's
/// compiler gives up on one of the kernels (seen on the M3 Max), so no recording holds them.
#[test]
fn unions_drawn_by_lot_hold_their_bytes() {
    let given: Vec<u32> = (0..64).map(|n| 0x4100_0800 + n * 0x0001_0107).collect();
    hold_their_words("drawn_unions", (12, 8), &given);
}

/// Each of the `kernels` kernels of `shader_programs/NAME`, at both settings, writes in `threads`
/// threads, given `given`, the words `NAME.words` has for it.
fn hold_their_words(name: &str, (kernels, threads): (usize, u32), given: &[u32]) {
    let path = fixtures_dir().join(format!("shader_programs/{name}.words"));
    let text = std::fs::read_to_string(&path).expect("the words");
    let of: Vec<(&str, Vec<u32>)> = (text.lines())
        .map(|line| {
            let mut parts = line.split(' ');
            let name = parts.next().expect("a kernel's name");
            (name, parts.map(|w| w.parse().expect("a word")).collect())
        })
        .collect();
    assert_eq!(of.len(), kernels, "the kernels");
    let libraries = libraries(name);
    each_device(|name, _, device| {
        for library in &libraries {
            for (kernel, want) in &of {
                let kernel_at = (*kernel, [0, 1]);
                let held = written(&device, library, kernel_at, threads, given, want.len());
                assert_eq!(&held, want, "{name}: {}: {kernel}", library.0);
            }
        }
    });
}

/// The authored case of `engine/ob2_sized_array`: an array of four words between four words before it
/// and eight past it, stored to and loaded at signed indices that stay in the structure and may leave
/// the array. That is undefined in Metal's language; ours reaches the word that lies there, so the
/// load past the array and the bits a store changed beside it are the structure's own.
#[test]
fn an_index_past_a_thread_local_array_reaches_the_word_beside_it() {
    let program = fixtures_dir().join("engine/ob2_sized_array.ll");
    let library = Library::from_air(&llvm_assemble(&program)).expect("the library");
    let library = ("ob2_sized_array".to_string(), library);
    let loads: [i32; 8] = [0, 1, 2, 3, 4, 11, -1, -4];
    let stores: [i32; 8] = [2, 3, 4, 11, -1, -4, 7, 0];
    let given: Vec<u32> = loads.iter().chain(&stores).map(|&i| i as u32).collect();
    let first: Vec<u32> = [(0xB000_0000, 4), (0xA000_0000, 4), (0xD000_0000, 8)]
        .into_iter()
        .flat_map(|(tag, words)| (0..words).map(move |k| tag | k))
        .collect();
    let mut want = Vec::new();
    for t in 0..8u32 {
        let word = |i: i32| usize::try_from(4 + i).expect("a word of the frame");
        let mut frame = first.clone();
        frame[word(stores[t as usize])] = 0xC000_0000 | t;
        let changed = |at: std::ops::Range<usize>| {
            (frame[at.clone()].iter().zip(&first[at])).fold(0, |all, (now, was)| all | (now ^ was))
        };
        want.push(frame[word(loads[t as usize])]);
        want.extend(&frame[4..8]);
        want.extend([changed(0..4), changed(8..16), 0xF000_0000 | t]);
    }
    each_device(|name, _, device| {
        let kernel = ("ob2_sized_array", [1, 0]);
        let held = written(&device, &library, kernel, 8, &given, want.len());
        assert_eq!(held, want, "{name}");
    });
}
