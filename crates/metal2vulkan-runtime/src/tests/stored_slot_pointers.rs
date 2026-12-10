//! A slot pointer a kernel stores as a value, under a device cfg on every device of the cfg's
//! kind: its Metal address, the bound buffer's `gpuAddress` plus the bind offset plus the
//! element's offset, wherever it is stored. Thread `i` of `sp_through_loaded` stores `&buf[i]`
//! through the pointer it loads from its first argument, into a buffer only that address names
//! (made resident by `useResource:usage:`); thread `i` of `sp_open_cell` stores `&buf[i]` and
//! `&buf[i + 1]` into a thread cell and writes back, read as an integer at an index only the run
//! knows, the one `i & 1` names.
//!
//! `llvm-as` assembles the kernels; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::{
        Buffer, ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library, MemoryClass,
        Resource, ResourceUsage, StageSource,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// Threads a dispatch, all in one threadgroup.
    const THREADS: u64 = 16;

    /// The bind offset of `buf`.
    const BIND: u64 = 16;

    /// The bytes every 8-byte cell holds before the dispatch.
    const FILL: u8 = 0xC3;

    /// The owned synthetic kernels.
    const KERNELS: &str = r#"; Owned synthetic kernels.
source_filename = "stored_slot_pointers.metal"

define void @sp_through_loaded(ptr addrspace(1) noundef %holder, ptr addrspace(1) noundef %buf, i32 noundef %i) {
  %cells = load ptr addrspace(1), ptr addrspace(1) %holder, align 8
  %z = zext i32 %i to i64
  %cell = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %cells, i64 %z
  %p = getelementptr inbounds i32, ptr addrspace(1) %buf, i64 %z
  store ptr addrspace(1) %p, ptr addrspace(1) %cell, align 8
  ret void
}

define void @sp_open_cell(ptr addrspace(1) noundef %out, ptr addrspace(1) noundef %buf, i32 noundef %i) {
  %cells = alloca [2 x ptr addrspace(1)], align 8
  %z = zext i32 %i to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %buf, i64 %z
  %q = getelementptr inbounds i32, ptr addrspace(1) %p, i64 1
  store ptr addrspace(1) %p, ptr %cells, align 8
  %second = getelementptr inbounds [2 x ptr addrspace(1)], ptr %cells, i64 0, i64 1
  store ptr addrspace(1) %q, ptr %second, align 8
  %k = and i64 %z, 1
  %at = getelementptr inbounds [2 x i64], ptr %cells, i64 0, i64 %k
  %bits = load i64, ptr %at, align 8
  %o = getelementptr inbounds i64, ptr addrspace(1) %out, i64 %z
  store i64 %bits, ptr addrspace(1) %o, align 8
  ret void
}

!air.kernel = !{!0, !6}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @sp_through_loaded, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"uint**", !"air.arg_name", !"holder"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"buf"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!6 = !{ptr @sp_open_cell, !1, !7}
!7 = !{!10, !4, !5}
!8 = !{i32 2, i32 8, i32 0}
!9 = !{!"Metal", i32 4, i32 0, i32 0}
!10 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"out"}
"#;

    /// Write `bytes` at the start of Shared buffer `buffer`.
    fn write(buffer: &Buffer, bytes: &[u8]) {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the bytes lie in the buffer, which is alive, and no GPU work uses it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len()) };
    }

    /// The `count` 8-byte words at the start of Shared buffer `buffer`.
    fn words(buffer: &Buffer, count: u64) -> Vec<u64> {
        let contents = buffer.contents().expect("a Shared buffer");
        (0..count as usize)
            .map(|k| {
                // SAFETY: the word lies in the buffer, which is alive, and its work completed.
                unsafe { (contents.as_ptr().cast::<u64>()).add(k).read_unaligned() }
            })
            .collect()
    }

    /// `sp_through_loaded` stores each thread's `&buf[i]` at the loaded address, and
    /// `sp_open_cell` writes the one of `&buf[i]` and `&buf[i + 1]` it reads back: each Metal's
    /// address, the bound buffer's `gpuAddress` plus 16 plus the element's offset. The cell past
    /// the last thread's keeps its bytes.
    #[test]
    fn every_device_stores_a_slot_pointer_as_its_metal_address() {
        let bitcode = match llvm_assemble_text(KERNELS) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("stored_slot_pointers: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let descriptor = |entry: &str| {
            let function = library.function(entry).expect("the kernel");
            ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)))
        };
        let (loaded, open) = (descriptor("sp_through_loaded"), descriptor("sp_open_cell"));
        let cells_len = 8 * (THREADS + 1);
        let buf_len = BIND + 4 * (THREADS + 1);
        each_device(Label::StoredSlotPointers, |name, _, device| {
            let state = |d: &ComputePipelineDescriptor| {
                (device.new_compute_pipeline_state(d, crate::tests::no_constexpr_samplers))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let (loaded, open) = (state(&loaded), state(&open));
            let block = (device.take_block(MemoryClass::Shared, 256 + 2 * cells_len + buf_len))
                .expect("a Shared block");
            let buffer = |offset: u64, len: u64| {
                (device.new_buffer(block.id, offset, len, None)).expect("a buffer")
            };
            let holder = buffer(0, 8);
            let cells = buffer(64, cells_len);
            let out = buffer(128 + cells_len, cells_len);
            let buf = buffer(192 + 2 * cells_len, buf_len);
            write(&holder, &cells.gpu_address().to_le_bytes());
            write(&cells, &vec![FILL; cells_len as usize]);
            write(&out, &vec![FILL; cells_len as usize]);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder
                .set_compute_pipeline_state(&loaded)
                .expect("a state");
            encoder.set_buffer(Some(&holder), 0, 0).expect("a buffer");
            encoder.set_buffer(Some(&buf), BIND, 1).expect("a buffer");
            (encoder.use_resource(Resource::Buffer(&cells), ResourceUsage::WRITE))
                .expect("the cells");
            (encoder.dispatch_threads([THREADS as u32, 1, 1], [THREADS as u32, 1, 1]))
                .expect("a dispatch");
            encoder.set_compute_pipeline_state(&open).expect("a state");
            encoder.set_buffer(Some(&out), 0, 0).expect("a buffer");
            (encoder.dispatch_threads([THREADS as u32, 1, 1], [THREADS as u32, 1, 1]))
                .expect("a dispatch");
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let element = |k: u64| buf.gpu_address() + BIND + 4 * k;
            let spare = u64::from_le_bytes([FILL; 8]);
            let mut want: Vec<u64> = (0..THREADS).map(element).collect();
            want.push(spare);
            assert_eq!(
                words(&cells, THREADS + 1),
                want,
                "{name}: through a loaded pointer"
            );
            let mut want: Vec<u64> = (0..THREADS).map(|i| element(i + (i & 1))).collect();
            want.push(spare);
            assert_eq!(words(&out, THREADS + 1), want, "{name}: into an open cell");
            println!(
                "{name}: {} slot pointers stored as their Metal addresses",
                2 * THREADS
            );
        });
    }
}
