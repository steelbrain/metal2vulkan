//! The order of a set-0 write (`crate::bound`): under a device cfg, on every device of the cfg's
//! kind that binds a kernel's buffer arguments through set 0 under the test's options, each
//! `vkUpdateDescriptorSets` call that writes a set writes the bindings that name a buffer before
//! the null ones (`SetPools::calls`: each call's elements in its order, each null or not).
//!
//! The kernel `bind_order_words` reads `a`, `b` and `c` (slots 0 to 2: constant, device and
//! constant space) at offset 0 and writes the three words to `out` (slot 3). One command buffer
//! holds eight dispatches, one for each subset of `a`, `b` and `c` bound, the others unbound, each
//! writing at its own 16 bytes of `out`, so each dispatch writes a set of its own: the kinds of
//! call the bind makes, a null before a real storage buffer in one write and, through uniform
//! views, a null uniform buffer before a real storage buffer, a null storage buffer before a real
//! uniform buffer, and a null and a real uniform buffer in one write. The test asserts the eight
//! calls, that each writes the kernel's four bindings of their types, null exactly where nothing
//! is bound, with no null element before a real one in its call, and that each dispatch writes
//! the words of its bound arguments.
//!
//! Two forms, each a liberty, a device described so that it binds a kernel's buffers
//! (`DeviceOptions::described`): storage views alone, and uniform views of the constant-space
//! arguments, where the device's other answers allow (skipped, visibly, where they do not).
//! `llvm-as` assembles the kernel; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device_with, finished};
    use crate::tests::compute::on_device::{storage_range_raised, storage_views_alone};
    use crate::tests::labels::Label;
    use crate::tests::no_constexpr_samplers;
    use crate::{
        Buffer, ComputePipelineDescriptor, Device, DispatchType, FunctionDescriptor, Library,
        MemoryClass, StageSource,
    };
    use ash::vk;
    use metal2vulkan::device::KERNEL_BUFFER_BINDINGS;
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    const WORDS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @bind_order_words(ptr addrspace(2) noundef readonly %a, ptr addrspace(1) noundef readonly %b, ptr addrspace(2) noundef readonly %c, ptr addrspace(1) %out, i32 %t) {
entry:
  %wa = load i32, ptr addrspace(2) %a, align 4
  %wb = load i32, ptr addrspace(1) %b, align 4
  %wc = load i32, ptr addrspace(2) %c, align 4
  store i32 %wa, ptr addrspace(1) %out, align 4
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  store i32 %wb, ptr addrspace(1) %q1, align 4
  %q2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 2
  store i32 %wc, ptr addrspace(1) %q2, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @bind_order_words, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"c"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!7 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
"#;

    /// The words `a`, `b` and `c` hold.
    const ARGUMENTS: [u32; 3] = [0xa11c_e001, 0xb0b0_0002, 0xc0de_0003];
    /// The dispatches: one for each subset of `a`, `b` and `c` bound, bit `s` slot `s`.
    const SUBSETS: u32 = 8;

    /// The assembled [`WORDS`], or None where `llvm-as` is missing.
    fn words_library() -> Option<Library> {
        match llvm_assemble_text(WORDS) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                println!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("bind_order_words: {error:?}"),
        }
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

    /// The eight dispatches on `device`, and the order of each set-0 write they made.
    fn order_case(name: &str, device: &Device, library: &Library) {
        let function = library.function("bind_order_words").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let state = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let core = device.core();
        let arguments = ARGUMENTS.map(|word| shared(name, device, word));
        let out = shared(name, device, 0);
        let from = core.buffer_sets.calls().len();
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(&state).expect("a state");
        for subset in 0..SUBSETS {
            for (slot, argument) in arguments.iter().enumerate() {
                let bound = ((subset >> slot) & 1 == 1).then_some(argument);
                (encoder.set_buffer(bound, 0, slot as u32)).expect("an argument");
            }
            (encoder.set_buffer(Some(&out), 16 * u64::from(subset), 3)).expect("out");
            (encoder.dispatch_threads([1, 1, 1], [1, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: subset {subset}: {error}"));
        }
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        let calls = core.buffer_sets.calls().split_off(from);
        assert_eq!(
            calls.len(),
            SUBSETS as usize,
            "{name}: one call for each dispatch's set; calls: {calls:?}"
        );
        // The kernel's bindings: a constant-space argument's uniform view at its place past the
        // storage bindings, where the device reads it so.
        let uniform = core.constant_views;
        let (storage_type, uniform_type) = (
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
        );
        let constant = |slot: u32| match uniform {
            true => (slot + KERNEL_BUFFER_BINDINGS, uniform_type),
            false => (slot, storage_type),
        };
        let bindings = [
            constant(0),
            (1, storage_type),
            constant(2),
            (3, storage_type),
        ];
        for (subset, call) in (0..SUBSETS).zip(&calls) {
            let mut written = call.clone();
            written.sort_by_key(|&(binding, _, _)| binding);
            let mut want: Vec<_> = (bindings.iter().enumerate())
                .map(|(slot, &(binding, ty))| (binding, ty, slot < 3 && (subset >> slot) & 1 == 0))
                .collect();
            want.sort_by_key(|&(binding, _, _)| binding);
            assert_eq!(
                written, want,
                "{name}: subset {subset}'s call writes the kernel's bindings, null where nothing \
                 is bound; every call: {calls:?}"
            );
        }
        let null_first: Vec<_> = (calls.iter().enumerate())
            .filter(|(_, call)| {
                !(call.iter())
                    .skip_while(|&&(_, _, null)| !null)
                    .all(|&(_, _, null)| null)
            })
            .collect();
        assert!(
            null_first.is_empty(),
            "{name}: calls that write a null element before a buffer, by subset: {null_first:?}"
        );
        let contents = (out.contents()).expect("a Shared buffer").cast::<u32>();
        for subset in 0..SUBSETS {
            for (slot, &word) in ARGUMENTS.iter().enumerate() {
                if (subset >> slot) & 1 == 0 {
                    continue;
                }
                let at = 4 * subset as usize + slot;
                // SAFETY: the word lies in `out`, whose work completed.
                let read = unsafe { contents.as_ptr().add(at).read_volatile() };
                assert_eq!(read, word, "{name}: subset {subset}: slot {slot}'s word");
            }
        }
        let form = match uniform {
            true => "uniform views",
            false => "storage views",
        };
        println!(
            "{name}: {form}: buffers before nulls in each of {} calls: {calls:?}",
            calls.len()
        );
    }

    /// The eight dispatches on a device described so that it binds a kernel's buffer arguments
    /// through storage views alone (a liberty, `storage_views_alone`): each call writes its
    /// storage buffers before its null ones. A device that binds none under those options is
    /// skipped, visibly.
    #[test]
    fn every_device_writes_a_set_s_buffers_before_its_nulls() {
        let Some(library) = words_library() else {
            return;
        };
        each_device_with(Label::BindOrder, storage_views_alone, |name, _, device| {
            if !device.translator().profile().binds_kernel_buffers() {
                println!(
                    "SKIPPED: {name}: binds no kernel's buffer arguments through storage views"
                );
                return;
            }
            order_case(name, &device, &library);
        });
    }

    /// [`every_device_writes_a_set_s_buffers_before_its_nulls`] on a device described so that it
    /// reads constant-space arguments through uniform views (a liberty, `storage_range_raised`):
    /// each call writes its storage and uniform buffers before its null ones of either type. A
    /// device that reads no constant-space argument so is skipped, visibly.
    #[test]
    fn every_device_writes_a_set_s_buffers_before_its_nulls_through_uniform_views() {
        let Some(library) = words_library() else {
            return;
        };
        each_device_with(
            Label::BindOrderUniform,
            storage_range_raised,
            |name, _, device| {
                if !device.core().constant_views {
                    println!(
                        "SKIPPED: {name}: reads no constant-space argument through a uniform view"
                    );
                    return;
                }
                order_case(name, &device, &library);
            },
        );
    }
}
