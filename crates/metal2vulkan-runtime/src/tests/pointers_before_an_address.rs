//! Pointers at run-time displacements from the byte a buffer is bound at, 256, before it and after
//! it, under a device cfg on every device of the cfg's kind: what a program does with the address
//! of such a pointer, where nothing is accessed through it.
//!
//! - `addresses` stores the bound pointer and one at each of two displacements from it, the second
//!   as an integer, and compares the first of the two with the second, and with a pointer bound at
//!   byte 240 of the same buffer. The stored addresses are the buffer's `gpuAddress` plus their
//!   bytes, and the compares are those addresses'.
//! - `load_through`, a second dispatch, loads the pointer `addresses` stored and reads the word at
//!   it: the buffer's own word there. It runs only where the stored address is right, since another
//!   may lie in no memory.
//!
//! Each runs in the device's own form, and again, a liberty, on the device described with its
//! `maxStorageBufferRange` raised to `u32::MAX`, so that a device whose own range alone keeps it
//! from binding a kernel's buffers (lavapipe's 128 MiB) binds them.
//!
//! `llvm-as` assembles the functions; without it the tests skip visibly.

use crate::tests::command::on_device::{each_device_with, finished};
use crate::tests::labels::Label;
use crate::tests::no_constexpr_samplers;
use crate::{
    Buffer, ComputeCommandEncoder, ComputePipelineDescriptor, Device, DeviceOptions, DispatchType,
    FunctionDescriptor, Library, MemoryClass, Resource, ResourceUsage, StageSource,
};
use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

/// The kernels.
const POINTERS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @addresses(ptr addrspace(1) %p, ptr addrspace(2) %args, ptr addrspace(1) %q, ptr addrspace(1) %out) {
  %a32 = load i32, ptr addrspace(2) %args, align 4
  %pb = getelementptr inbounds i32, ptr addrspace(2) %args, i64 1
  %b32 = load i32, ptr addrspace(2) %pb, align 4
  %a = sext i32 %a32 to i64
  %b = sext i32 %b32 to i64
  %pa = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %a
  %pz = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %b
  store ptr addrspace(1) %p, ptr addrspace(1) %out, align 8
  %o1 = getelementptr inbounds i64, ptr addrspace(1) %out, i64 1
  store ptr addrspace(1) %pa, ptr addrspace(1) %o1, align 8
  %i = ptrtoint ptr addrspace(1) %pz to i64
  %o2 = getelementptr inbounds i64, ptr addrspace(1) %out, i64 2
  store i64 %i, ptr addrspace(1) %o2, align 8
  %below = icmp ult ptr addrspace(1) %pa, %pz
  %r3 = zext i1 %below to i64
  %o3 = getelementptr inbounds i64, ptr addrspace(1) %out, i64 3
  store i64 %r3, ptr addrspace(1) %o3, align 8
  %under = icmp ult ptr addrspace(1) %pa, %q
  %r4 = zext i1 %under to i64
  %o4 = getelementptr inbounds i64, ptr addrspace(1) %out, i64 4
  store i64 %r4, ptr addrspace(1) %o4, align 8
  ret void
}

define void @load_through(ptr addrspace(1) %table, ptr addrspace(1) %word) {
  %at = getelementptr inbounds i64, ptr addrspace(1) %table, i64 1
  %p = load ptr addrspace(1), ptr addrspace(1) %at, align 8
  %v = load i32, ptr addrspace(1) %p, align 4
  store i32 %v, ptr addrspace(1) %word, align 4
  ret void
}

!air.kernel = !{!0, !7}
!0 = !{ptr @addresses, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"p"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"args"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"q"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"out"}
!7 = !{ptr @load_through, !1, !8}
!8 = !{!9, !10}
!9 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"table"}
!10 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"word"}
"#;

/// The bytes of the buffer, and the bytes `p` and `q` are bound at.
const BYTES: usize = 1024;
const BOUND: usize = 256;
const BOUND_TOO: usize = 240;

/// The two displacements of a dispatch of `addresses`.
const CASES: [[i32; 2]; 7] = [
    [0, 0],
    [40, 96],
    [-64, 0],
    [0, -64],
    [-128, -32],
    [-32, -128],
    [-8, 40],
];

/// The library, or None where `llvm-as` is missing.
fn pointers() -> Option<Library> {
    match llvm_assemble_text(POINTERS) {
        Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
        Err(AssembleError::Missing(why)) => {
            println!("SKIPPED: {why}");
            None
        }
        Err(error) => panic!("the pointers: {error:?}"),
    }
}

/// A Shared buffer of `words` in a block of its own.
fn shared(name: &str, device: &Device, words: &[u32]) -> Buffer {
    let len = 4 * words.len() as u64;
    let block = (device.take_block(MemoryClass::Shared, len))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let buffer = (device.new_buffer(block.id, 0, len, None))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let contents = (buffer.contents()).expect("a Shared buffer").cast::<u32>();
    for (i, &word) in words.iter().enumerate() {
        // SAFETY: the word lies in the buffer, which no GPU work uses yet.
        unsafe { contents.as_ptr().add(i).write_volatile(word) };
    }
    buffer
}

/// Word `i` of `buffer`, whose work completed.
fn word<T: Copy>(buffer: &Buffer, i: usize) -> T {
    let contents = (buffer.contents()).expect("a Shared buffer").cast::<T>();
    // SAFETY: the buffer is alive and holds the word, and no work uses it.
    unsafe { contents.as_ptr().add(i).read_volatile() }
}

/// One thread of `kernel`, with what `bind` binds.
fn dispatch(
    name: &str,
    device: &Device,
    (library, kernel): (&Library, &str),
    bind: impl FnOnce(&mut ComputeCommandEncoder),
) {
    let function = library.function(kernel).expect("the kernel");
    let descriptor =
        ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)));
    let state = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
        .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut encoder =
        (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
    encoder.set_compute_pipeline_state(&state).expect("a state");
    bind(&mut encoder);
    (encoder.dispatch_threads([1, 1, 1], [1, 1, 1]))
        .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
    encoder.end_encoding();
    command_buffer.commit().expect("a commit");
    finished(name, &command_buffer);
    assert_eq!(command_buffer.error(), None, "{name}: {kernel}");
}

/// Every case of [`CASES`] on `device`: the cases that are wrong fail together.
fn check(name: &str, device: &Device, library: &Library) {
    let words: Vec<u32> = (0..BYTES as u32 / 4).map(|i| 0x5000 + i).collect();
    let buffer = shared(name, device, &words);
    let base = buffer.gpu_address() + BOUND as u64;
    let mut wrong = Vec::new();
    for [a, b] in CASES {
        let args = shared(name, device, &[a as u32, b as u32]);
        let out = shared(name, device, &[0; 10]);
        dispatch(name, device, (library, "addresses"), |encoder| {
            (encoder.set_buffer(Some(&buffer), BOUND as u64, 0)).expect("the bytes");
            (encoder.set_buffer(Some(&args), 0, 1)).expect("the displacements");
            (encoder.set_buffer(Some(&buffer), BOUND_TOO as u64, 2)).expect("the bytes again");
            (encoder.set_buffer(Some(&out), 0, 3)).expect("the addresses");
        });
        let read: [u64; 5] = std::array::from_fn(|i| word(&out, i));
        let at = |x: i32| base.strict_add_signed(i64::from(x));
        let q = buffer.gpu_address() + BOUND_TOO as u64;
        let want = [base, at(a), at(b), u64::from(a < b), u64::from(at(a) < q)];
        // How far each address is off, and the compares.
        let off: [i64; 3] = std::array::from_fn(|i| read[i].wrapping_sub(want[i]) as i64);
        println!(
            "{name}: from {a} and {b}: addresses off by {off:?}, compares {:?} for {:?}",
            &read[3..],
            &want[3..]
        );
        if read != want {
            wrong.push([a, b]);
        }
        if read[1] != want[1] {
            continue;
        }
        let loaded = shared(name, device, &[0]);
        dispatch(name, device, (library, "load_through"), |encoder| {
            (encoder.set_buffer(Some(&out), 0, 0)).expect("the addresses");
            (encoder.set_buffer(Some(&loaded), 0, 1)).expect("the word");
            (encoder.use_resource(Resource::Buffer(&buffer), ResourceUsage::READ))
                .expect("the bytes");
        });
        let byte = BOUND.strict_add_signed(a as isize);
        assert_eq!(
            word::<u32>(&loaded, 0),
            words[byte / 4],
            "{name}: the word at {a}, through its stored pointer"
        );
    }
    assert!(
        wrong.is_empty(),
        "{name}: displacements whose addresses or compares are wrong: {wrong:?}"
    );
}

/// The pointers in the device's own form.
#[test]
fn every_device_keeps_the_address_of_a_pointer_before_a_bound_address() {
    let Some(library) = pointers() else {
        return;
    };
    let test = Label::PointersBeforeAnAddress;
    each_device_with(test, DeviceOptions::default, |name, _, device| {
        check(name, &device, &library);
    });
}

/// The pointers into bound buffers, on every device whose other answers let it bind them (module
/// doc).
#[test]
fn every_device_keeps_the_address_of_a_pointer_before_a_bound_view_s_address() {
    let Some(library) = pointers() else {
        return;
    };
    let raised = || DeviceOptions {
        described: Some(|mut description| {
            description.limits.max_storage_buffer_range = u32::MAX;
            description
        }),
        ..DeviceOptions::default()
    };
    each_device_with(
        Label::PointersBeforeABoundView,
        raised,
        |name, _, device| {
            if !device.translator().profile().binds_kernel_buffers() {
                println!("SKIPPED: {name}: binds no kernel buffer");
                return;
            }
            check(name, &device, &library);
        },
    );
}
