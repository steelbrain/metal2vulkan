//! The push window, under a device cfg on every device of the cfg's kind, at the device's own
//! window (256 bytes on every lab device) and at 128 bytes, Vulkan's least, with the device's
//! translator told so (`push_window_128`). Each kernel reads its grid position and its buffers at
//! a run-time offset, so it pushes a dispatch region, each buffer's address, and the containment
//! check's fields: the zero range's address and each buffer's bounds (its bytes before the bind
//! offset and its length, 8 bytes), which come last in the order, so they are the first to go to
//! a parameter block. In a window of 256 bytes a kernel of 12 buffers (232 bytes) pushes them all
//! and writes nothing into the parameter ring, and its dispatches after the first push nothing,
//! their bytes held. One of 24 buffers pushes its block's address, the region, 22 buffers'
//! addresses and the zero tail word 24 bytes above them (`docs/API.md` section 5), and the other 2
//! addresses, the zero range's and the 24 bounds go to a block; one of 30 pushes the same 22
//! addresses, and the other 8, the zero range's and the 30 bounds go to a block. In a window of
//! 128 bytes a kernel of 4 buffers (104 bytes) pushes them all; ones of 12 and 30 push 6
//! addresses, and the other 6 and 24, the zero range's and the bounds go to a block. Each kernel
//! with a block writes it once for its three dispatches, which take it at one address and so push
//! once. All answer the fold of their inputs, and each counts the same with every slot set again
//! before each dispatch to the buffer and offset it holds. A setter that leaves an encoder as it is
//! (an offset, a declaration, a threadgroup memory length it holds) leaves it what its last
//! dispatch found, and one that moves a bound buffer's offset what it found of the resources.
//!
//! On a device whose translator binds a kernel's buffers (`DeviceProfile::binds_kernel_buffers`)
//! the same kernels push no address and no check: each buffer is a view of set 0 whose bind
//! offset is the field (`FieldValue::BindOffset`), and the robust buffer access 2 of its pipeline
//! contains it. Each kernel pushes once for its three dispatches, which write one set and hold it
//! twice; one whose fields fit the window writes no block, and one with bind offsets past it one
//! block for the three.
//!
//! `llvm-as` assembles the kernels; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::pipeline::{FieldValue, Place};
    use crate::tests::command::on_device::{
        each_device, each_device_with, finished, push_window_128, Options,
    };
    use crate::tests::labels::Label;
    use crate::{
        ComputeCommandEncoder, ComputePipelineDescriptor, DeviceOptions, DispatchType, Error,
        FunctionDescriptor, Library, MemoryClass, Refusal, Resource, ResourceUsage, StageSource,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// The threads of a dispatch, and the words of each buffer.
    const THREADS: u32 = 64;

    /// The dispatches of each kernel.
    const DISPATCHES: u64 = 3;

    /// A kernel of `buffers` buffers: thread `gid` folds word `gid` of the first `buffers - 1`
    /// (`s · 3 + v`) into word `gid` of the last.
    fn kernel(buffers: u32) -> String {
        let inputs = buffers - 1;
        let mut params = Vec::new();
        let mut meta = Vec::new();
        for k in 0..buffers {
            params.push(format!("ptr addrspace(1) %b{k}"));
            let access = if k == inputs {
                "air.read_write"
            } else {
                "air.read"
            };
            meta.push(format!(
                "!{} = !{{i32 {k}, !\"air.buffer\", !\"air.location_index\", i32 {k}, i32 1, !\"{access}\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b{k}\"}}",
                10 + k
            ));
        }
        params.push("i32 %gid".to_owned());
        meta.push(format!(
            "!{} = !{{i32 {buffers}, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"gid\"}}",
            10 + buffers
        ));
        let mut body = String::from("  %w = zext i32 %gid to i64\n");
        for k in 0..inputs {
            body.push_str(&format!(
                "  %p{k} = getelementptr inbounds i32, ptr addrspace(1) %b{k}, i64 %w\n  %v{k} = load i32, ptr addrspace(1) %p{k}, align 4\n"
            ));
        }
        body.push_str("  %s0 = add i32 %v0, 0\n");
        for k in 1..inputs {
            body.push_str(&format!(
                "  %m{k} = mul i32 %s{}, 3\n  %s{k} = add i32 %m{k}, %v{k}\n",
                k - 1
            ));
        }
        let args: Vec<String> = (0..=buffers).map(|k| format!("!{}", 10 + k)).collect();
        format!(
            "; Owned synthetic kernel.\nsource_filename = \"wide.metal\"\n\n\
define void @wide({}) {{\nentry:\n{body}  %out = getelementptr inbounds i32, ptr addrspace(1) %b{inputs}, i64 %w\n  store i32 %s{}, ptr addrspace(1) %out, align 4\n  ret void\n}}\n\n\
!air.kernel = !{{!0}}\n!0 = !{{ptr @wide, !1, !2}}\n!1 = !{{}}\n!2 = !{{{}}}\n{}\n",
            params.join(", "),
            inputs - 1,
            args.join(", "),
            meta.join("\n"),
        )
    }

    /// Word `gid` of input `k`.
    fn word(k: u32, gid: u32) -> u32 {
        (k + 1).wrapping_mul(0x9e37_79b9) ^ gid.wrapping_mul(0x85eb_ca6b)
    }

    /// A kernel's buffers, its addresses and check fields in the block, and its blocks over the
    /// dispatches.
    type Case = (u32, (usize, usize), u64);

    /// The cases in a push window of `window` bytes.
    fn cases(window: u32) -> [Case; 3] {
        match window {
            256 => [(12, (0, 0), 0), (24, (2, 25), 1), (30, (8, 31), 1)],
            128 => [(4, (0, 0), 0), (12, (6, 13), 1), (30, (24, 31), 1)],
            other => panic!("no cases for a push window of {other} bytes"),
        }
    }

    /// In a window of 256 bytes the kernel of 12 buffers writes nothing into the ring, and pushes
    /// once for its three dispatches of the same bindings; the kernels of 24 and 30 push 22
    /// addresses below their tail and have the other 2 and 8 in their block with every check
    /// field. In a window of 128 bytes the kernel of 4 buffers does what the 12 do at 256, and the
    /// kernels of 12 and 30 push 6 and have the other 6 and 24 in their block. Each with a block
    /// writes it once for its three dispatches, and pushes once. Each answers the fold of its
    /// inputs.
    #[test]
    fn every_device_pushes_the_buffers_its_window_holds_and_rings_the_rest() {
        if let Err(AssembleError::Missing(why)) = llvm_assemble_text(&kernel(2)) {
            eprintln!("SKIPPED: {why}");
            return;
        }
        let arms: [(Label, Options); 2] = [
            (Label::PushWindow, DeviceOptions::default),
            (Label::PushWindow128, push_window_128),
        ];
        for (test, options) in arms {
            each_device_with(test, options, |name, _, device| {
                let window = device.translator().profile().push_window();
                println!("{name}: {test}: the push window is {window} bytes");
                for case in cases(window) {
                    wide(name, &device, window, case, false);
                }
            });
        }
    }

    /// Setting every slot again to the buffer and offset it holds before each dispatch costs
    /// nothing: the encoder keeps the facts its last dispatch found, and in either window each
    /// kernel's ring writes, pushes and pushes held, and on a device that binds kernel buffers its
    /// sets written and held, are those of the same dispatches with the slots set once (Metal's
    /// `setBuffer:offset:atIndex:` of what the slot holds).
    #[test]
    fn every_device_pushes_nothing_more_for_a_slot_set_again_to_what_it_holds() {
        if let Err(AssembleError::Missing(why)) = llvm_assemble_text(&kernel(2)) {
            eprintln!("SKIPPED: {why}");
            return;
        }
        let arms: [(Label, Options); 2] = [
            (Label::PushWindowRebound, DeviceOptions::default),
            (Label::PushWindow128Rebound, push_window_128),
        ];
        for (test, options) in arms {
            each_device_with(test, options, |name, _, device| {
                let window = device.translator().profile().push_window();
                for case in cases(window) {
                    wide(name, &device, window, case, true);
                }
            });
        }
    }

    /// What an encoder keeps of its last dispatch past one setter, as Metal's program calls it
    /// again before each dispatch: the bound resources' facts, the filled parameters and the
    /// pipeline. A `setBufferOffset:atIndex:` of the offset the slot has, a `useResource:usage:` of
    /// a resource and an access the encoder holds, and a `setThreadgroupMemoryLength:atIndex:` of
    /// the index's own length leave all three; an offset or a stride of its own, whether
    /// `setBufferOffset:atIndex:` or a `setBuffer:offset:atIndex:` of the slot's buffer sets it,
    /// drops the parameters alone; another buffer, a declaration or an access new to the encoder
    /// drops the facts and the parameters, and a length of its own the pipeline. A dispatch follows
    /// each setter. An offset off the argument's alignment is refused at its dispatch, as one
    /// bound so with the buffer is, and the offset moved back runs.
    #[test]
    fn every_device_keeps_its_last_dispatch_s_work_past_a_setter_of_what_it_holds() {
        let bitcode = match llvm_assemble_text(&kernel(3)) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("wide: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(library.function("wide").expect("the kernel")),
        ));
        type Encoder<'a> = &'a mut ComputeCommandEncoder;
        each_device(Label::PushWindowHeld, |name, _, device| {
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let len = u64::from(THREADS * 4);
            // Each buffer has room for the threads past an offset of one word.
            let block = (device.take_block(MemoryClass::Shared, 6 * len)).expect("a Shared block");
            let buffers = [0, 1, 2].map(|k| {
                (device.new_buffer(block.id, 2 * k * len, 2 * len, Some(0))).expect("a buffer")
            });
            let read = Resource::Buffer(&buffers[0]);
            type Set<'a> = &'a dyn Fn(Encoder<'_>) -> Result<(), Error>;
            let steps: [(&str, Set<'_>, [bool; 3]); 16] = [
                ("the offset held", &|e| e.set_buffer_offset(0, 0), [true; 3]),
                (
                    "nil at an empty slot",
                    &|e| e.set_buffer(None, 0, 7),
                    [true; 3],
                ),
                (
                    "a stride",
                    &|e| e.set_buffer_offset_with_attribute_stride(0, 16, 0),
                    [true, false, true],
                ),
                (
                    "the offset and stride held",
                    &|e| e.set_buffer_offset_with_attribute_stride(0, 16, 0),
                    [true; 3],
                ),
                (
                    "an offset",
                    &|e| e.set_buffer_offset(4, 0),
                    [true, false, true],
                ),
                (
                    "the slot's buffer at an offset",
                    &|e| e.set_buffer(Some(&buffers[0]), 8, 0),
                    [true, false, true],
                ),
                (
                    "two slots' offsets",
                    &|e| {
                        e.set_buffer_offset(4, 1)?;
                        e.set_buffer_offset(12, 0)?;
                        e.set_buffer_offset(4, 1)
                    },
                    [true, false, true],
                ),
                (
                    "another buffer",
                    &|e| e.set_buffer(Some(&buffers[1]), 8, 0),
                    [false, false, true],
                ),
                (
                    "the slot's buffer back",
                    &|e| e.set_buffer(Some(&buffers[0]), 0, 0),
                    [false, false, true],
                ),
                (
                    "a declaration",
                    &|e| e.use_resource(read, ResourceUsage::READ),
                    [false, false, true],
                ),
                (
                    "the declaration held",
                    &|e| e.use_resource(read, ResourceUsage::READ),
                    [true; 3],
                ),
                (
                    "its write",
                    &|e| e.use_resource(read, ResourceUsage::WRITE),
                    [false, false, true],
                ),
                (
                    "its read, held with the write",
                    &|e| e.use_resource(read, ResourceUsage::READ),
                    [true; 3],
                ),
                (
                    "a threadgroup length",
                    &|e| e.set_threadgroup_memory_length(64, 0),
                    [true, true, false],
                ),
                (
                    "the length held",
                    &|e| e.set_threadgroup_memory_length(64, 0),
                    [true; 3],
                ),
                (
                    "another length",
                    &|e| e.set_threadgroup_memory_length(128, 0),
                    [true, true, false],
                ),
            ];
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            for (slot, buffer) in (0..).zip(&buffers) {
                (encoder.set_buffer(Some(buffer), 0, slot)).expect("a buffer");
            }
            let grid = [THREADS, 1, 1];
            encoder.dispatch_threads(grid, grid).expect("a dispatch");
            let mut wrong = Vec::new();
            for (what, set, want) in steps {
                set(&mut encoder).unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                let kept = [
                    encoder.facts_held(),
                    encoder.keeps(),
                    encoder.variant_held(),
                ];
                println!("{name}: after {what}: the facts, the parameters, the pipeline {kept:?}");
                if kept != want {
                    wrong.push((what, kept, want));
                }
                encoder.dispatch_threads(grid, grid).expect("a dispatch");
            }
            // The last two after another slot moved to an offset it takes.
            for (at, (offset, runs)) in (0..).zip([
                (2, false),
                (4, true),
                (6, false),
                (0, true),
                (2, false),
                (8, true),
            ]) {
                encoder.set_buffer_offset(offset, 0).expect("an offset");
                if at >= 4 {
                    encoder.set_buffer_offset(4 * at, 1).expect("an offset");
                }
                let ran = encoder.dispatch_threads(grid, grid);
                match runs {
                    true => ran.unwrap_or_else(|error| panic!("{name}: at {offset}: {error}")),
                    false => assert!(
                        matches!(
                            ran,
                            Err(Error::Refused(Refusal::BufferOffsetAlignment {
                                index: 0,
                                ..
                            }))
                        ),
                        "{name}: at {offset}: {ran:?}"
                    ),
                }
            }
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert!(
                wrong.is_empty(),
                "{name}: what the encoder keeps past a setter, and what it is to keep: {wrong:?}"
            );
        });
    }

    /// Kernel `wide` of `buffers` buffers on `device`, its push window `window` bytes: its
    /// addresses and check fields in the block and its blocks over the dispatches are as the case
    /// gives, it pushes once, and it answers the fold of its inputs. On a device that binds kernel
    /// buffers, each buffer is a view with no address and no check, its blocks as its bind offsets
    /// past the window give, and its sets as the module's doc says. With `rebound`, every slot is
    /// set again to the buffer and offset it holds before each dispatch, and all of that holds the
    /// same.
    fn wide(name: &str, device: &crate::Device, window: u32, case: Case, rebound: bool) {
        let (buffers, (addresses, checks), blocks) = case;
        let binds = device.translator().profile().binds_kernel_buffers();
        let bitcode = llvm_assemble_text(&kernel(buffers)).expect("wide");
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("wide").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let len = u64::from(THREADS * 4);
        let what = format!("{name}, window {window}, {buffers} buffers, rebound {rebound}");
        let state = device
            .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        // The fields in the block: addresses, and the check's (the zero range's address
        // and the bounds), or, bound, bind offsets; nothing else goes there.
        let interface = &state.inner.compiled.whole.interface;
        let (mut ringed, mut offsets) = ((0, 0), 0);
        for field in &interface.fields {
            match (field.place, &field.value) {
                (_, FieldValue::BufferAddress { .. } | FieldValue::BufferBounds(_))
                | (_, FieldValue::ZeroAddress)
                    if binds =>
                {
                    panic!("{what}: an address or a check of a bound kernel")
                }
                (Place::Push(_), _) => {}
                (Place::Block(_), FieldValue::BufferAddress { .. }) => ringed.0 += 1,
                (Place::Block(_), FieldValue::BufferBounds(_) | FieldValue::ZeroAddress) => {
                    ringed.1 += 1
                }
                (Place::Block(_), FieldValue::BindOffset { .. }) if binds => offsets += 1,
                (Place::Block(_), _) => panic!("{what}: another field in the block"),
            }
        }
        let (addresses, checks, blocks) = match binds {
            true => {
                assert_eq!(
                    interface.views.len(),
                    buffers as usize,
                    "{what}: a view for each buffer"
                );
                (0, 0, u64::from(offsets > 0))
            }
            false => (addresses, checks, blocks),
        };
        assert_eq!(
            ringed,
            (addresses, checks),
            "{what}: addresses and check fields in the block"
        );
        let block = device
            .take_block(MemoryClass::Shared, u64::from(buffers) * len)
            .expect("a Shared block");
        let bound: Vec<_> = (0..u64::from(buffers))
            .map(|k| {
                device
                    .new_buffer(block.id, k * len, len, Some(0))
                    .expect("a buffer")
            })
            .collect();
        for (k, buffer) in bound.iter().enumerate().take(buffers as usize - 1) {
            let bytes: Vec<u8> = (0..THREADS)
                .flat_map(|gid| word(k as u32, gid).to_le_bytes())
                .collect();
            let contents = buffer.contents().expect("a Shared buffer");
            // SAFETY: the bytes lie in the buffer, which is alive, and no GPU work uses it.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len())
            };
        }
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let before = device.counters().metrics();
        let mut encoder = command_buffer
            .compute_command_encoder(DispatchType::Serial)
            .expect("an encoder");
        encoder.set_compute_pipeline_state(&state).expect("a state");
        for (k, buffer) in bound.iter().enumerate() {
            encoder
                .set_buffer(Some(buffer), 0, k as u32)
                .expect("a buffer");
        }
        for at in 0..DISPATCHES {
            if rebound {
                for (k, buffer) in bound.iter().enumerate() {
                    encoder
                        .set_buffer(Some(buffer), 0, k as u32)
                        .expect("a buffer");
                }
                assert!(
                    at == 0 || encoder.facts_held(),
                    "{what}: slots set again to what they hold leave the encoder the facts its \
                     last dispatch found"
                );
            }
            encoder
                .dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])
                .expect("a dispatch");
        }
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        let after = device.counters().metrics();
        let writes = after.ring_writes - before.ring_writes;
        assert_eq!(command_buffer.error(), None, "{what}");
        assert_eq!(writes, blocks, "{what}: ring writes");
        let pushed = after.pushes - before.pushes;
        let held = after.pushes_held - before.pushes_held;
        assert_eq!((pushed, held), (1, DISPATCHES - 1), "{what}: pushes, held");
        let sets = (
            after.buffer_sets_written - before.buffer_sets_written,
            after.buffer_sets_held - before.buffer_sets_held,
        );
        let want = if binds { (1, DISPATCHES - 1) } else { (0, 0) };
        assert_eq!(sets, want, "{what}: sets written, held");
        let inputs = buffers - 1;
        let contents = bound[inputs as usize].contents().expect("a Shared buffer");
        for gid in 0..THREADS {
            let want = (1..inputs).fold(word(0, gid), |s, k| {
                s.wrapping_mul(3).wrapping_add(word(k, gid))
            });
            // SAFETY: the word lies in the buffer, which is alive, and its work completed.
            let got = unsafe {
                contents
                    .as_ptr()
                    .cast::<u32>()
                    .add(gid as usize)
                    .read_unaligned()
            };
            assert_eq!(got, want, "{what}: thread {gid}");
        }
        let form = if binds { "bound" } else { "at their addresses" };
        println!(
            "{what}: {writes} ring writes and {pushed} pushes over {DISPATCHES} dispatches, \
             its buffers {form} ({offsets} bind offsets in the block)"
        );
    }
}
