//! MSL 4.1's generic pointers, as compute pipelines of the owned fixture `engine/generic_pointers`
//! on committed profiles: `generic_spaces` (generic pointers into the device, thread and
//! threadgroup spaces, each of one space, read, written and asked their space), `generic_null`
//! (generic pointers the run may make null), `generic_slots`, `generic_fields` and
//! `generic_array` (generic pointers a struct holds: in the thread's struct read by reference, its
//! fields passed by value, and an array member passed as one aggregate), and `generic_captured`
//! and `generic_functor` (the struct read through its address another thread object holds: a
//! lambda's by-reference capture, and a functor whose call operator takes it as a generic
//! pointer) compile. `generic_mixed` (one generic pointer into the thread or the device space as
//! the run decides) and the kernels of `engine/mixed_pointers` (one written through, one that may
//! be null, one that goes round a loop from space to space) and of `engine/generic_atomics`
//! (atomics through such pointers), and that of `shader_programs/generic_words` (such pointers made
//! integers), write on the CPU interpreter what the fixtures' headers state of
//! Metal.

use crate::air::ir::print::print;
use crate::budget::Budget;
use crate::device::Device;
use crate::error::Error;
use crate::library::{FunctionConstantValues, Library};
use crate::pipeline::testing::{
    description, engine_dir, llvm_assemble, llvm_assemble_text, meter, specialized_entry,
};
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

/// [`stores`] of a kernel that writes floats and takes no more buffers.
fn writes(file: &str, entry: &str, want: impl Fn(usize) -> Vec<f32>) {
    let bits = |t| want(t).into_iter().map(f32::to_bits).collect();
    stores(file, entry, &[], bits);
}

/// Kernel `entry` of fixture `file`, which writes the words `want` a thread over `in[i] = i` and
/// `more` at buffers 2 up, eight threads in one threadgroup, on every committed profile: compiled,
/// past L3 and run on the CPU interpreter.
fn stores(file: &str, entry: &str, more: &[Vec<u8>], want: impl Fn(usize) -> Vec<u32>) {
    let bc = llvm_assemble(&engine_dir().join(file));
    let input = (0..16u8).flat_map(|i| f32::from(i).to_le_bytes()).collect();
    let out = vec![0; (0..THREADS).map(|t| 4 * want(t).len()).sum()];
    let buffers: Vec<Vec<u8>> = [out, input]
        .into_iter()
        .chain(more.iter().cloned())
        .collect();
    for (stem, buffers, _) in answers(&bc, (entry, None), &buffers) {
        let words: Vec<u32> = (buffers[0].as_chunks::<4>().0.iter())
            .map(|w| u32::from_le_bytes(*w))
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

/// Two that a thread keeps in an array, made integers: how far apart they are, and which is first.
#[test]
fn generic_pointers_of_two_spaces_are_made_integers() {
    let from = [11, 13, 17, 19, 23, 29, 31, 37];
    // The overwriting pointer, the two read, and the element.
    let which: [[u32; 4]; THREADS] = [
        [0, 0, 0, 3],
        [0, 1, 1, 0],
        [1, 0, 1, 1],
        [1, 1, 0, 3],
        [0, 0, 0, 0],
        [0, 1, 1, 2],
        [1, 0, 0, 2],
        [1, 0, 1, 0],
    ];
    let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let buffers = [vec![0; 16 * THREADS], bytes(&from), bytes(&which.concat())];
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/generic_words.ll"));
    for (stem, buffers, _) in answers(&bc, ("gw_apart", None), &buffers) {
        let words: Vec<u32> = (buffers[0].as_chunks::<4>().0.iter())
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        for (got, [over, read, _, element]) in words.chunks(4).zip(which) {
            let memory = |at: u32| match over + read {
                0 => from[at as usize],
                _ => at * 100 + 7,
            };
            let want = [
                4u32.wrapping_mul(element.wrapping_sub(2)),
                u32::from(element < 2),
                memory(2),
                memory(element),
            ];
            assert_eq!(got, want, "{stem}: {over} {read} {element}");
        }
    }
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

/// An atomic through a generic pointer is the atomic of the space it points into, threadgroup or
/// device as the run decides.
#[test]
fn an_atomic_through_a_generic_pointer_lands_where_it_points() {
    let sums = [vec![0; 4]];
    stores("generic_atomics.ll", "mixed_atomic", &sums, |_| {
        vec![10, 26]
    });
}

/// Each operation through one generic pointer to a thread's own threadgroup, device or thread word.
#[test]
fn each_atomic_operation_through_a_generic_pointer_answers() {
    let words = [vec![0; 4 * THREADS]];
    stores("generic_atomics.ll", "atomic_operations", &words, |t| {
        let t = u32::try_from(t).expect("a thread");
        let less = (99 + t).max(50);
        vec![100, 100 + t, 99 + t, less, less | 256, 1, t, 4 * t + 3]
    });
}

/// A pointer to an element of the kernel's threadgroup argument or of a device buffer, as the run
/// decides, read and written: no constant names a threadgroup place in it.
const OF_AN_ARGUMENT: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.0"

define void @of_an_argument(ptr addrspace(3) noundef %near, ptr addrspace(1) noundef %out, i32 noundef %t) {
entry:
  %e = getelementptr inbounds i32, ptr addrspace(3) %near, i32 %t
  store i32 5, ptr addrspace(3) %e, align 4
  %first = icmp ult i32 %t, 4
  br i1 %first, label %shared, label %far

shared:
  %s = addrspacecast ptr addrspace(3) %e to ptr addrspace(8)
  br label %met

far:
  %f = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  %d = addrspacecast ptr addrspace(1) %f to ptr addrspace(8)
  br label %met

met:
  %p = phi ptr addrspace(8) [ %s, %shared ], [ %d, %far ]
  %x = load i32, ptr addrspace(8) %p, align 4
  %y = add i32 %x, 1
  store i32 %y, ptr addrspace(8) %p, align 4
  %z = load i32, ptr addrspace(3) %e, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %z, ptr addrspace(1) %o, align 4
  ret void
}

!air.kernel = !{!30}
!air.version = !{!20}
!air.language_version = !{!21}

!1 = !{}
!11 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"near"}
!12 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!13 = !{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!22 = !{!11, !12, !13}
!30 = !{ptr @of_an_argument, !1, !22}
!20 = !{i32 2, i32 9, i32 0}
!21 = !{!"Metal", i32 4, i32 1, i32 0}
"#;

/// A mixed pointer whose threadgroup part comes from the kernel's argument compiles on every
/// profile: the side without one names the argument, since a `phi` holds no null threadgroup
/// pointer.
#[test]
fn a_mixed_pointer_into_a_threadgroup_argument_compiles() {
    let bc = llvm_assemble_text(OF_AN_ARGUMENT);
    let library = Library::from_air(&bc).expect("library");
    for stem in PROFILES {
        if let Err(e) = compiled(&library, stem, "of_an_argument") {
            panic!("{stem}: {e}\n{}", specialized(&bc, "of_an_argument"));
        }
    }
}
