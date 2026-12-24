//! A set of set 0 (`crate::bound`) that a later command buffer takes again: under a device cfg,
//! on every device of the cfg's kind that binds a kernel's buffer arguments through set 0 under
//! the test's options, a write of a set leaves it naming a buffer at its own bindings alone: each
//! binding the set's earlier write named a buffer at, and this write does not, is written a null
//! descriptor in the same call (`SetPools::calls`). A binding left as it was names an earlier
//! command buffer's buffer, which the program may let go while the new command buffer is between
//! its bind and its retirement: a buffer a bound set names may be accessed by the command buffer,
//! so its destruction makes the command buffer invalid (Vulkan 1.4, section 6.1, Command Buffer
//! Lifecycle), and its submission is `VUID-vkQueueSubmit2-commandBuffer-03874`.
//!
//! The kernels `reuse_wide`, which reads `a` (constant space, slot 0) and `b` (device space,
//! slot 1) and writes both words to `out` (slot 2), and `reuse_narrow`, which writes a word to
//! `out` (slot 0), run in three command buffers, each committed once the one before completed, so
//! each takes the pool's first set again: wide, narrow, wide. The narrow write nulls the wide
//! write's bindings past its own; where `a` is a uniform view (binding 31), the second wide write
//! nulls the narrow write's binding 0. Two forms, each a liberty, a device described so that it
//! binds a kernel's buffers (`DeviceOptions::described`): storage views alone, and uniform views of
//! the constant-space argument (skipped, visibly, where the device's other answers do not allow
//! it).
//!
//! Then, under the validation layer, `b` in a host-memory import: once the wide command buffer
//! completed, a narrow one binds the set, the import is let go and freed (its release runs), and
//! only then is the narrow one committed. The layer reports nothing, as the narrow write nulled
//! the import's binding before its bind. A device that imports no host memory is skipped,
//! visibly. `llvm-as` assembles the kernels; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::bound::Call;
    use crate::tests::command::on_device::{each_device_with, finished, within};
    use crate::tests::compute::on_device::{storage_range_raised, storage_views_alone};
    use crate::tests::import::on_device::{free, host_memory, releasing};
    use crate::tests::labels::Label;
    use crate::tests::no_constexpr_samplers;
    use crate::tests::skips::skipped;
    use crate::{
        Buffer, CommandBuffer, CommandQueue, ComputePipelineDescriptor, ComputePipelineState,
        Device, DispatchType, FunctionDescriptor, Library, MemoryClass, StageSource,
    };
    use ash::vk;
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};
    use std::collections::HashMap;
    use std::sync::atomic::Ordering;

    const KERNELS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @reuse_wide(ptr addrspace(2) noundef readonly %a, ptr addrspace(1) noundef readonly %b, ptr addrspace(1) %out, i32 %t) {
entry:
  %wa = load i32, ptr addrspace(2) %a, align 4
  %wb = load i32, ptr addrspace(1) %b, align 4
  store i32 %wa, ptr addrspace(1) %out, align 4
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  store i32 %wb, ptr addrspace(1) %q1, align 4
  ret void
}

define void @reuse_narrow(ptr addrspace(1) %out, i32 %t) {
entry:
  store i32 19088743, ptr addrspace(1) %out, align 4
  ret void
}

!air.kernel = !{!0, !10}
!0 = !{ptr @reuse_wide, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!10 = !{ptr @reuse_narrow, !1, !11}
!11 = !{!12, !13}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!13 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
"#;

    /// The words `a` and `b` hold in Shared buffers.
    const A: u32 = 0xa11c_e001;
    const B: u32 = 0xb0b0_0002;
    /// The word `reuse_narrow` writes: 19088743.
    const NARROW: u32 = 0x0123_4567;

    /// The assembled [`KERNELS`], or None where `llvm-as` is missing.
    fn kernels() -> Option<Library> {
        match llvm_assemble_text(KERNELS) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                println!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("reuse kernels: {error:?}"),
        }
    }

    /// The state of `function` of `library`.
    fn state(
        name: &str,
        device: &Device,
        library: &Library,
        function: &str,
    ) -> ComputePipelineState {
        let function = library.function(function).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// A Shared buffer of 256 bytes in a block of its own, its first word `word`.
    fn shared(name: &str, device: &Device, word: u32) -> Buffer {
        let block = (device.take_block(MemoryClass::Shared, 256))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let buffer = (device.new_buffer(block.id, 0, 256, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let contents = (buffer.contents()).expect("a Shared buffer").cast::<u32>();
        // SAFETY: the word lies in the buffer, which no GPU work uses yet.
        unsafe { contents.as_ptr().write_volatile(word) };
        buffer
    }

    /// Word `at` of a Shared buffer, as the host reads it.
    fn word(buffer: &Buffer, at: usize) -> u32 {
        let contents = (buffer.contents()).expect("a Shared buffer").cast::<u32>();
        // SAFETY: the buffer is alive and 256 bytes long, and its work completed.
        unsafe { contents.as_ptr().add(at).read_volatile() }
    }

    /// A command buffer of `queue` with one dispatch of `state`, its slots `buffers` in order,
    /// encoded and not committed.
    fn encoded(
        name: &str,
        queue: &CommandQueue,
        state: &ComputePipelineState,
        buffers: &[&Buffer],
    ) -> CommandBuffer {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(state).expect("a state");
        for (slot, &buffer) in buffers.iter().enumerate() {
            (encoder.set_buffer(Some(buffer), 0, slot as u32)).expect("a buffer");
        }
        (encoder.dispatch_threads([1, 1, 1], [1, 1, 1]))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
        command_buffer
    }

    /// Commits `command_buffer` and waits for it, which ends with no error.
    fn run(name: &str, command_buffer: &CommandBuffer) {
        command_buffer.commit().expect("a commit");
        finished(name, command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// The bindings each of `calls` wrote null, in order, once each call is held to write again,
    /// a buffer or a null, every binding the set's previous call among them named a buffer at.
    fn nulls_after_earlier_names(name: &str, calls: &[Call]) -> Vec<Vec<u32>> {
        let mut named: HashMap<vk::DescriptorSet, Vec<u32>> = HashMap::new();
        (calls.iter())
            .map(|(set, call)| {
                let written: Vec<u32> = call.iter().map(|&(binding, _, _)| binding).collect();
                let before = named.get(set).cloned().unwrap_or_default();
                let left: Vec<u32> = (before.into_iter())
                    .filter(|binding| !written.contains(binding))
                    .collect();
                assert!(
                    left.is_empty(),
                    "{name}: a write leaves its set naming the set's earlier buffers at bindings \
                     {left:?}; every call: {calls:?}"
                );
                let buffers = call.iter().filter(|&&(_, _, null)| !null);
                named.insert(*set, buffers.map(|&(binding, _, _)| binding).collect());
                let mut nulls: Vec<u32> = (call.iter())
                    .filter(|&&(_, _, null)| null)
                    .map(|&(binding, _, _)| binding)
                    .collect();
                nulls.sort_unstable();
                nulls
            })
            .collect()
    }

    /// Wide, narrow and wide, one command buffer each, each committed once the one before
    /// completed: each takes the pool's first set again, and each write nulls the bindings the
    /// set's earlier write named that it does not.
    fn reuse_case(name: &str, device: &Device, library: &Library) {
        let core = device.core();
        let wide = state(name, device, library, "reuse_wide");
        let narrow = state(name, device, library, "reuse_narrow");
        let (a, b) = (shared(name, device, A), shared(name, device, B));
        let outs = [0; 3].map(|_| shared(name, device, 0));
        let queue = device.new_command_queue(1).expect("a queue");
        core.buffer_sets.watch();
        run(name, &encoded(name, &queue, &wide, &[&a, &b, &outs[0]]));
        run(name, &encoded(name, &queue, &narrow, &[&outs[1]]));
        run(name, &encoded(name, &queue, &wide, &[&a, &b, &outs[2]]));
        let read = [
            [word(&outs[0], 0), word(&outs[0], 1)],
            [word(&outs[1], 0), 0],
            [word(&outs[2], 0), word(&outs[2], 1)],
        ];
        assert_eq!(read, [[A, B], [NARROW, 0], [A, B]], "{name}: the words");
        let calls = core.buffer_sets.calls();
        assert_eq!(
            calls.len(),
            3,
            "{name}: one write for each command buffer's set; every call: {calls:?}"
        );
        assert!(
            calls.iter().all(|(set, _)| *set == calls[0].0),
            "{name}: each command buffer takes the pool's first set again: {calls:?}"
        );
        let nulls = nulls_after_earlier_names(name, &calls);
        // Every slot of every dispatch is bound, so each null is a binding the set's earlier write
        // named and this one does not: the wide write's past the narrow one's, and where `a` is a
        // uniform view at binding 31, the narrow write's binding 0.
        let want: [&[u32]; 3] = match core.constant_views {
            true => [&[], &[1, 2, 31], &[0]],
            false => [&[], &[1, 2], &[]],
        };
        assert_eq!(
            nulls, want,
            "{name}: the bindings each write nulled; every call: {calls:?}"
        );
        println!("{name}: a reused set's writes nulled {nulls:?}");
    }

    /// Wide, narrow, wide on a device described so that it binds a kernel's buffer arguments
    /// through storage views alone (a liberty, `storage_views_alone`). A device that binds none
    /// under those options is skipped, visibly.
    #[test]
    fn every_device_nulls_a_reused_set_s_bindings_its_write_does_not_name() {
        let Some(library) = kernels() else {
            return;
        };
        each_device_with(Label::SetReuse, storage_views_alone, |name, _, device| {
            if !device.translator().profile().binds_kernel_buffers() {
                skipped(
                    name,
                    "binds no kernel's buffer arguments through storage views",
                );
                return;
            }
            reuse_case(name, &device, &library);
        });
    }

    /// [`every_device_nulls_a_reused_set_s_bindings_its_write_does_not_name`] on a device
    /// described so that it reads constant-space arguments through uniform views (a liberty,
    /// `storage_range_raised`): the narrow write's storage binding 0 is the twin of the wide
    /// write's uniform binding 31, the shape of a constant table first read through a storage view
    /// and then through a uniform one. A device that reads no constant-space argument so is
    /// skipped, visibly.
    #[test]
    fn every_device_nulls_a_reused_set_s_bindings_its_write_does_not_name_through_uniform_views() {
        let Some(library) = kernels() else {
            return;
        };
        each_device_with(
            Label::SetReuseUniform,
            storage_range_raised,
            |name, _, device| {
                if !device.core().constant_views {
                    skipped(
                        name,
                        "reads no constant-space argument through a uniform view",
                    );
                    return;
                }
                reuse_case(name, &device, &library);
            },
        );
    }

    /// The wide dispatch with `b` in a host-memory import, completed; then a narrow command buffer
    /// that binds the same set, encoded; then the import let go and freed, its release run; then
    /// the narrow command buffer committed. The validation layer reports nothing, as the narrow
    /// write nulled the import's binding before its bind, and the words are the kernels'. On a
    /// device described as `storage_views_alone` describes it (a liberty); one that binds no
    /// kernel's buffers so, or imports no host memory, is skipped, visibly.
    #[test]
    fn every_device_commits_a_reused_set_after_an_import_its_earlier_write_named_is_freed() {
        let Some(library) = kernels() else {
            return;
        };
        each_device_with(
            Label::SetReuseFreed,
            storage_views_alone,
            |name, _, device| {
                if !device.translator().profile().binds_kernel_buffers() {
                    skipped(
                        name,
                        "binds no kernel's buffer arguments through storage views",
                    );
                    return;
                }
                let Some(alignment) = (device.core().imports.host.as_ref()).map(|(_, at)| *at)
                else {
                    skipped(name, "imports no host memory");
                    return;
                };
                let wide = state(name, &device, &library, "reuse_wide");
                let narrow = state(name, &device, &library, "reuse_narrow");
                let len = 256u64.next_multiple_of(alignment);
                let (pointer, mapping) = host_memory(len, alignment);
                let (release, released) = releasing();
                // SAFETY: the memory is the test's, mapped until it frees it after the release.
                let (block, _) = unsafe { device.import_host_memory(pointer, len, release) }
                    .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
                let b = (device.new_buffer(block.id, 0, len, None))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let a = shared(name, &device, A);
                let outs = [0; 2].map(|_| shared(name, &device, 0));
                let queue = device.new_command_queue(1).expect("a queue");
                run(name, &encoded(name, &queue, &wide, &[&a, &b, &outs[0]]));
                let held = encoded(name, &queue, &narrow, &[&outs[1]]);
                drop((b, block));
                within("the import's release", || released.load(Ordering::SeqCst));
                run(name, &held);
                free(mapping);
                // The import's first word: its bytes 0, 7, 14 and 21 (`host_memory`).
                let imported = u32::from_le_bytes([0, 7, 14, 21]);
                let read = [word(&outs[0], 0), word(&outs[0], 1), word(&outs[1], 0)];
                assert_eq!(read, [A, imported, NARROW], "{name}: the words");
                println!(
                    "{name}: a reused set's command buffer committed after the import its set's \
                 earlier write named was freed"
                );
            },
        );
    }
}
