//! A `memmove` of a run-time length within one buffer, bound at byte 256 of it, whose two ends
//! overlap and one of which lies before the bound address, under a device cfg on every device of
//! the cfg's kind: the bytes are the ones a move that reads all of its source first leaves, and
//! every other byte of the buffer is kept.
//!
//! - `move_down` moves the bytes from the argument's address to 64 bytes before it;
//! - `move_up` moves the bytes from 64 bytes before the argument's address to it;
//! - `move_by` moves between two run-time displacements from the argument's address, in both
//!   directions, one displacement or both of them negative;
//! - `move_between` moves as `move_by` does, its source displaced from a second argument, which is
//!   bound at byte 240 of the same buffer.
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
    Buffer, ComputePipelineDescriptor, ComputePipelineState, Device, DeviceOptions, DispatchType,
    FunctionDescriptor, Library, MemoryClass, StageSource,
};
use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

/// The kernels: `[[buffer(0)]]` is the bytes `p`, `[[buffer(1)]]` the length and the
/// displacements of the destination and of the source, which `move_down` and `move_up` do not read,
/// and `[[buffer(2)]]`, `move_between`'s alone, the bytes `q`.
const MOVES: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @move_down(ptr addrspace(1) %p, ptr addrspace(2) %args) {
  %n = load i32, ptr addrspace(2) %args, align 4
  %before = getelementptr inbounds i8, ptr addrspace(1) %p, i64 -64
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 4 %before, ptr addrspace(1) align 4 %p, i32 %n, i1 false)
  ret void
}

define void @move_up(ptr addrspace(1) %p, ptr addrspace(2) %args) {
  %n = load i32, ptr addrspace(2) %args, align 4
  %before = getelementptr inbounds i8, ptr addrspace(1) %p, i64 -64
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 4 %p, ptr addrspace(1) align 4 %before, i32 %n, i1 false)
  ret void
}

define void @move_by(ptr addrspace(1) %p, ptr addrspace(2) %args) {
  %n = load i32, ptr addrspace(2) %args, align 4
  %pto = getelementptr inbounds i32, ptr addrspace(2) %args, i64 1
  %to32 = load i32, ptr addrspace(2) %pto, align 4
  %to = sext i32 %to32 to i64
  %pfrom = getelementptr inbounds i32, ptr addrspace(2) %args, i64 2
  %from32 = load i32, ptr addrspace(2) %pfrom, align 4
  %from = sext i32 %from32 to i64
  %dst = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %to
  %src = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %from
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 1 %dst, ptr addrspace(1) align 1 %src, i32 %n, i1 false)
  ret void
}

define void @move_between(ptr addrspace(1) %p, ptr addrspace(2) %args, ptr addrspace(1) %q) {
  %n = load i32, ptr addrspace(2) %args, align 4
  %pto = getelementptr inbounds i32, ptr addrspace(2) %args, i64 1
  %to32 = load i32, ptr addrspace(2) %pto, align 4
  %to = sext i32 %to32 to i64
  %pfrom = getelementptr inbounds i32, ptr addrspace(2) %args, i64 2
  %from32 = load i32, ptr addrspace(2) %pfrom, align 4
  %from = sext i32 %from32 to i64
  %dst = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %to
  %src = getelementptr inbounds i8, ptr addrspace(1) %q, i64 %from
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 1 %dst, ptr addrspace(1) align 1 %src, i32 %n, i1 false)
  ret void
}

declare void @llvm.memmove.p1.p1.i32(ptr addrspace(1), ptr addrspace(1), i32, i1)

!air.kernel = !{!0, !5, !6, !7}
!0 = !{ptr @move_down, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"p"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"args"}
!5 = !{ptr @move_up, !1, !2}
!6 = !{ptr @move_by, !1, !2}
!7 = !{ptr @move_between, !1, !8}
!8 = !{!3, !4, !9}
!9 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"q"}
"#;

/// The bytes of the buffer, and the bytes `p` and `move_between`'s `q` are bound at.
const BYTES: usize = 1024;
const BOUND: usize = 256;
const BOUND_TOO: usize = 240;

/// A kernel, and the length and the two displacements (of the destination and of the source) it
/// moves by. The lengths leave a tail of 0, 1 and 3 bytes past the last whole word, and every
/// move's ends overlap.
const CASES: [(&str, [i32; 3]); 12] = [
    ("move_down", [300, -64, 0]),
    ("move_down", [301, -64, 0]),
    ("move_up", [300, 0, -64]),
    ("move_up", [303, 0, -64]),
    ("move_by", [301, -64, 0]),
    ("move_by", [301, 0, -64]),
    ("move_by", [200, -101, -60]),
    ("move_by", [200, -60, -101]),
    ("move_by", [300, 37, 90]),
    ("move_between", [301, -64, 0]),
    ("move_between", [301, 0, -64]),
    ("move_between", [301, 40, 0]),
];

/// The library, or None where `llvm-as` is missing.
fn moves() -> Option<Library> {
    match llvm_assemble_text(MOVES) {
        Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
        Err(AssembleError::Missing(why)) => {
            println!("SKIPPED: {why}");
            None
        }
        Err(error) => panic!("the moves: {error:?}"),
    }
}

/// A Shared buffer of `bytes` in a block of its own.
fn shared(name: &str, device: &Device, bytes: &[u8]) -> Buffer {
    let len = bytes.len() as u64;
    let block = (device.take_block(MemoryClass::Shared, len))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let buffer = (device.new_buffer(block.id, 0, len, None))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let contents = (buffer.contents()).expect("a Shared buffer").cast::<u8>();
    for (i, &byte) in bytes.iter().enumerate() {
        // SAFETY: the byte lies in the buffer, which no GPU work uses yet.
        unsafe { contents.as_ptr().add(i).write_volatile(byte) };
    }
    buffer
}

/// The bytes of the buffer after `state` moved by `args`, one thread, `p` bound at [`BOUND`] and
/// `q` at [`BOUND_TOO`].
fn moved(
    name: &str,
    device: &Device,
    state: &ComputePipelineState,
    before: &[u8],
    args: [i32; 3],
) -> Vec<u8> {
    let buffer = shared(name, device, before);
    let args: Vec<u8> = args.iter().flat_map(|a| a.to_le_bytes()).collect();
    let args = shared(name, device, &args);
    let queue = device.new_command_queue(1).expect("a queue");
    let command_buffer = queue.command_buffer().expect("a command buffer");
    let mut encoder =
        (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
    encoder.set_compute_pipeline_state(state).expect("a state");
    (encoder.set_buffer(Some(&buffer), BOUND as u64, 0)).expect("the bytes");
    (encoder.set_buffer(Some(&args), 0, 1)).expect("the arguments");
    (encoder.set_buffer(Some(&buffer), BOUND_TOO as u64, 2)).expect("the bytes again");
    (encoder.dispatch_threads([1, 1, 1], [1, 1, 1]))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    encoder.end_encoding();
    command_buffer.commit().expect("a commit");
    finished(name, &command_buffer);
    assert_eq!(command_buffer.error(), None, "{name}");
    let contents = (buffer.contents()).expect("a Shared buffer").cast::<u8>();
    (0..before.len())
        // SAFETY: the buffer is alive and holds the byte, and its work completed.
        .map(|i| unsafe { contents.as_ptr().add(i).read_volatile() })
        .collect()
}

/// Every case of [`CASES`] on `device`: the cases whose bytes are not the move's fail together.
fn check(name: &str, device: &Device, library: &Library) {
    // No byte repeats within the 251 after it, so a unit read after it was written shows.
    let before: Vec<u8> = (0..BYTES).map(|i| (i % 251) as u8).collect();
    let mut wrong = Vec::new();
    for (kernel, args) in CASES {
        let function = library.function(kernel).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
        let after = moved(name, device, &state, &before, args);
        let [len, to, from] = args;
        let source = match kernel {
            "move_between" => BOUND_TOO,
            _ => BOUND,
        };
        let (from, to) = (
            source.strict_add_signed(from as isize),
            BOUND.strict_add_signed(to as isize),
        );
        let mut want = before.clone();
        want.copy_within(from..from + len as usize, to);
        let bytes = (after.iter().zip(&want)).filter(|(a, w)| a != w).count();
        println!("{name}: {kernel} {args:?}: {bytes} bytes wrong");
        if bytes > 0 {
            wrong.push((kernel, args, bytes));
        }
    }
    assert!(
        wrong.is_empty(),
        "{name}: moves that kept no overlap: {wrong:?}"
    );
}

/// The moves in the device's own form.
#[test]
fn every_device_moves_overlapping_bytes_from_before_a_bound_address() {
    let Some(library) = moves() else {
        return;
    };
    let test = Label::MovesWithinABuffer;
    each_device_with(test, DeviceOptions::default, |name, _, device| {
        check(name, &device, &library);
    });
}

/// The moves through bound buffers, on every device whose other answers let it bind them (module
/// doc).
#[test]
fn every_device_moves_overlapping_bytes_from_before_a_bound_view_s_address() {
    let Some(library) = moves() else {
        return;
    };
    let raised = || DeviceOptions {
        described: Some(|mut description| {
            description.limits.max_storage_buffer_range = u32::MAX;
            description
        }),
        ..DeviceOptions::default()
    };
    each_device_with(Label::MovesWithinABoundView, raised, |name, _, device| {
        if !device.translator().profile().binds_kernel_buffers() {
            println!("SKIPPED: {name}: binds no kernel buffer");
            return;
        }
        check(name, &device, &library);
    });
}
