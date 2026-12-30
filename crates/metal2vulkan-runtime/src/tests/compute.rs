//! Compute encoders, under a device cfg on every device of the cfg's kind: dispatches over bound
//! buffers and `set_bytes`, of a ring chunk or less and past one, parameters past the push window
//! through the ring, indirect dispatch, indirect arguments read only at a multiple of 4 of their
//! block, barriers only at hazards in a serial encoder and only on
//! request in a concurrent one, end barriers that reach the host only after Shared writes and
//! signals, a dispatch after another over the seams between Vulkan command buffers of as many
//! indirect dispatches as one takes, a `set_bytes` copy in a ring chunk an earlier command buffer filled that reads as its
//! bytes, then zeros up to its bound (its length rounded up to a multiple of 4), then zeros, through
//! a storage view, a uniform view and its address, a dispatch of a kernel without effects that
//! records nothing, 2,000 dispatches whose
//! counts reach the device's counters only at their encoder's end, on a GPU the lock budget of
//! dispatches (`crate::tests::locks`), a dispatch's instructions unchanged under a stage-in region
//! its kernel does not read, a dispatch of four textures and eight buffers within its instruction
//! budget and, past a dispatch of one buffer, within its buffer form's bar, a dispatch with its own
//! `set_bytes` before it within the address form's instruction budget, a command buffer's
//! first dispatch in a serial encoder at what it costs in a concurrent one, and Metal's refusals,
//! that of a threadgroup whose threads pass 64 bits among them.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::command::INDIRECT_DISPATCHES;
    use crate::command_functions::Stated;
    use crate::hazard::{Access, SPANS};
    use crate::pipeline::{Constant, Field, FieldValue, Interface, Memory, OwnMemory, Place};
    use crate::tests::budget::DriverBars;
    use crate::tests::command::on_device::{
        dispatched, dispatched_on, each_device, each_device_with, finished, ran, shared_event,
        Arena, PATIENCE,
    };
    use crate::tests::kernels;
    use crate::tests::skips::skipped;
    use crate::{
        Buffer, CommandBuffer, ComputeCommandEncoder, ComputePipelineState, Device, DispatchType,
        Error, Gap, HeapRange, Limit, LoadAction, MemoryClass, PixelFormat, Refusal, RefusalBasis,
        RenderPassDescriptor, Resource, ResourceUsage, StoreAction, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use metal2vulkan::pipeline::{Axis, SpecKey};

    /// Words in each test buffer: 256 bytes.
    pub(crate) const WORDS: usize = 64;

    fn region() -> Field {
        Field {
            place: Place::Push(0),
            value: FieldValue::DispatchRegion,
        }
    }

    fn address(slot: u32, place: Place) -> Field {
        Field {
            place,
            value: FieldValue::BufferAddress { slot, mask: 0 },
        }
    }

    pub(crate) fn interface(
        buffers: Vec<(u32, Access)>,
        fields: Vec<Field>,
        push_len: u32,
    ) -> Interface {
        Interface {
            constant_data: None,
            slots: crate::pipeline::slot_uses(&buffers, &fields, &[], &[]),
            buffers,
            views: Vec::new(),
            view_words: Vec::new(),
            uniform_masks: Vec::new(),
            textures: Vec::new(),
            usages: Vec::new(),
            extended_slots: 0,
            storage_reads: Vec::new(),
            open_cl_mode: false,
            formatless: Vec::new(),
            rows: 0,
            storage: 0,
            numbered: Vec::new(),
            constexprs: Vec::new(),
            reads_unbound: false,
            copies_commands: false,
            copies_dispatches: false,
            encodes: Stated::default(),
            reaches_commands: false,
            handle_float_images: false,
            handle_float_writes: false,
            handle_texel_reads: false,
            handle_samplers: false,
            arrays: false,
            planes: false,
            writes_unbound: false,
            writes_records: false,
            unbound_storage: false,
            writes_handles: false,
            reaches_unbound: false,
            reaches_textures: false,
            has_effects: true,
            push_len,
            block_len: 0,
            block_address: 0,
            other_fields: fields.clone(),
            own_fields: crate::pipeline::of_each_dispatch(&fields),
            stage_in_region: (fields.iter())
                .any(|field| matches!(field.value, FieldValue::StageInRegion)),
            texture_fields: crate::pipeline::of_textures(&fields),
            tables: crate::pipeline::tables_of(fields.iter().map(|field| field.value)),
            fields,
            private_arena: None,
            imageblock: None,
            constants: vec![
                (0, Constant::Threadgroup(SpecKey::LocalSize(Axis::X))),
                (1, Constant::Threadgroup(SpecKey::LocalSize(Axis::Y))),
                (2, Constant::Threadgroup(SpecKey::LocalSize(Axis::Z))),
            ],
            words: None,
            threadgroups: Vec::new(),
            max_total_threads: 1024,
            metal_max_total_threads: 1024,
            memory: Memory {
                own: OwnMemory::Static(0),
                vote: 0,
            },
            multiples: Vec::new(),
            required_subgroup_size: None,
            stage_flags: ash::vk::PipelineShaderStageCreateFlags::empty(),
        }
    }

    /// `o = a + b` over slots 0, 1 and 2.
    pub(crate) fn add(device: &Device) -> ComputePipelineState {
        add_capped(device, 1024)
    }

    /// [`add`] with `max` as its `maxTotalThreadsPerThreadgroup` on this device, Metal's for the
    /// kernel staying 1024.
    fn add_capped(device: &Device, max: u32) -> ComputePipelineState {
        add_with(device, |interface| interface.max_total_threads = max)
    }

    /// [`add`]'s words under an interface that may write through something other than its bound
    /// slots (`Interface::writes_unbound`).
    pub(crate) fn add_unbound(device: &Device) -> ComputePipelineState {
        add_with(device, |interface| interface.writes_unbound = true)
    }

    /// [`add`]'s words under an interface that may reach a resource past its bound slots, and writes
    /// through none of them (`Interface::reaches_unbound`).
    pub(crate) fn add_reaching(device: &Device) -> ComputePipelineState {
        add_with(device, |interface| {
            (interface.reaches_unbound, interface.reads_unbound) = (true, true);
        })
    }

    /// [`add`] with its interface as `change` leaves it.
    fn add_with(device: &Device, change: impl FnOnce(&mut Interface)) -> ComputePipelineState {
        let fields = vec![
            region(),
            address(0, Place::Push(32)),
            address(1, Place::Push(40)),
            address(2, Place::Push(48)),
        ];
        let buffers = vec![(0, Access::Read), (1, Access::Read), (2, Access::Write)];
        let mut interface = interface(buffers, fields, 56);
        change(&mut interface);
        ComputePipelineState::for_test(device, &kernels::ADD, interface).expect("the add kernel")
    }

    /// `x = x * 2 + 1` over slot 0.
    pub(crate) fn step(device: &Device) -> ComputePipelineState {
        let fields = vec![region(), address(0, Place::Push(32))];
        let buffers = vec![(0, Access::ReadWrite)];
        ComputePipelineState::for_test(device, &kernels::STEP, interface(buffers, fields, 40))
            .expect("the step kernel")
    }

    /// [`step`]'s words under an interface that writes no memory (`Interface::has_effects` false,
    /// from the translator's `PipelineInterface::writes_memory`): its dispatches record nothing.
    pub(crate) fn quiet_step(device: &Device) -> ComputePipelineState {
        let fields = vec![region(), address(0, Place::Push(32))];
        let mut quiet = interface(vec![(0, Access::ReadWrite)], fields, 40);
        quiet.has_effects = false;
        ComputePipelineState::for_test(device, &kernels::STEP, quiet).expect("the step kernel")
    }

    /// [`step`] under an interface that may read through something other than its bound slot
    /// (`Interface::reads_unbound`).
    pub(crate) fn step_reading_unbound(device: &Device) -> ComputePipelineState {
        let fields = vec![region(), address(0, Place::Push(32))];
        let mut wild = interface(vec![(0, Access::ReadWrite)], fields, 40);
        wild.reads_unbound = true;
        ComputePipelineState::for_test(device, &kernels::STEP, wild)
            .expect("the step kernel, reading outside its resources")
    }

    /// [`step`] taking one threadgroup memory length from the encoder, at index 0, which its words
    /// do not read: each length the encoder sets, rounded up to 16 bytes, is a variant of its own.
    pub(crate) fn step_with_length(device: &Device) -> ComputePipelineState {
        let fields = vec![region(), address(0, Place::Push(32))];
        let mut with_length = interface(vec![(0, Access::ReadWrite)], fields, 40);
        with_length.threadgroups = vec![0];
        ComputePipelineState::for_test(device, &kernels::STEP, with_length)
            .expect("the step kernel")
    }

    fn write_words(buffer: &Buffer, word: impl Fn(u32) -> u32) {
        let contents = buffer.contents().expect("a Shared buffer").cast::<u32>();
        for index in 0..WORDS {
            // SAFETY: the buffer is alive, 256 bytes long, and no GPU work uses it.
            unsafe {
                contents
                    .as_ptr()
                    .add(index)
                    .write_volatile(word(index as u32))
            };
        }
    }

    pub(crate) fn words(buffer: &Buffer) -> Vec<u32> {
        let contents = buffer.contents().expect("a Shared buffer").cast::<u32>();
        // SAFETY: the buffer is alive and 256 bytes long, and its work completed.
        (0..WORDS)
            .map(|index| unsafe { contents.as_ptr().add(index).read_volatile() })
            .collect()
    }

    /// The dispatches' barriers by source grown from `before` to `after`, in their order: after
    /// a write, a write after a read, an encoder's end, a render pass's end, an indirect
    /// dispatch, an access outside every resource, a Private-arena piece, a heap's one id and
    /// another (`Metrics::dispatch_after_write_barriers` and the rest). Their sum is the
    /// dispatches' barriers grown (`Metrics::dispatch_hazard_barriers`).
    pub(crate) fn sources(after: &crate::Metrics, before: &crate::Metrics) -> [u64; 9] {
        let of = |m: &crate::Metrics| {
            [
                m.dispatch_after_write_barriers,
                m.dispatch_write_after_read_barriers,
                m.dispatch_encoder_end_barriers,
                m.dispatch_pass_end_barriers,
                m.dispatch_indirect_barriers,
                m.dispatch_unbound_barriers,
                m.dispatch_arena_piece_barriers,
                m.dispatch_heap_barriers,
                m.dispatch_other_barriers,
            ]
        };
        let (grown, was) = (of(after), of(before));
        let grown: [u64; 9] = std::array::from_fn(|at| grown[at] - was[at]);
        assert_eq!(
            grown.iter().sum::<u64>(),
            after.dispatch_hazard_barriers - before.dispatch_hazard_barriers,
            "the sources {grown:?} sum to the dispatches' barriers"
        );
        grown
    }

    /// `n` barriers in source `at` of [`sources`], and none in the others.
    fn only(at: usize, n: u64) -> [u64; 9] {
        std::array::from_fn(|source| if source == at { n } else { 0 })
    }

    /// Binds `state` and `buffers` at slots from 0, and dispatches 4 threadgroups of 16.
    fn dispatch(
        encoder: &mut ComputeCommandEncoder,
        state: &ComputePipelineState,
        buffers: &[&Buffer],
    ) {
        encoder.set_compute_pipeline_state(state).expect("a state");
        for (slot, buffer) in buffers.iter().enumerate() {
            (encoder.set_buffer(Some(buffer), 0, slot as u32)).expect("a buffer");
        }
        (encoder.dispatch_threadgroups([4, 1, 1], [16, 1, 1])).expect("a dispatch");
    }

    /// A dispatch reads bound buffers and `set_bytes` data by address and writes a bound buffer.
    #[test]
    fn every_device_dispatches_over_bound_buffers_and_set_bytes() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, o) = (arena.buffer(), arena.buffer());
            write_words(&a, |index| index);
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&a), 0, 0).expect("a buffer");
            let bytes: Vec<u8> = (0..WORDS as u32)
                .flat_map(|index| (100 + index).to_le_bytes())
                .collect();
            encoder.set_bytes(&bytes, 1).expect("bytes");
            encoder.set_buffer(Some(&o), 0, 2).expect("a buffer");
            encoder
                .dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])
                .expect("a dispatch");
            encoder.end_encoding();
            ran(name, &command_buffer);
            let expected: Vec<u32> = (0..WORDS as u32).map(|index| 2 * index + 100).collect();
            assert_eq!(words(&o), expected, "{name}");
        });
    }

    /// Kernels written for this test, as AIR text (no MSL source), each reading a copy at slot 0
    /// that it only reads into `out` at slot 1:
    ///
    /// - `copy_words`: `out[index] = copy[index]`, `copy` a device `uint` buffer, at a run-time
    ///   index;
    /// - `copy_pairs`: the same over `ulong`s, each a 64-bit load;
    /// - `constant_words`: `out[i] = copy[i]` for `i` from 0 to 3, `copy` a constant-space `uint`
    ///   buffer read at those constant offsets, which a device with constant views reads through a
    ///   uniform view (`DeviceProfile::binds_constant_buffers`).
    const COPY_WORDS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @copy_words(ptr addrspace(1) noundef readonly "air-buffer-no-alias" %copy, ptr addrspace(1) noundef "air-buffer-no-alias" %out, i32 noundef %index) {
entry:
  %w = zext i32 %index to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %copy, i64 %w
  %v = load i32, ptr addrspace(1) %p, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %w
  store i32 %v, ptr addrspace(1) %o, align 4
  ret void
}

define void @copy_pairs(ptr addrspace(1) noundef readonly "air-buffer-no-alias" %copy, ptr addrspace(1) noundef "air-buffer-no-alias" %out, i32 noundef %index) {
entry:
  %w = zext i32 %index to i64
  %p = getelementptr inbounds i64, ptr addrspace(1) %copy, i64 %w
  %v = load i64, ptr addrspace(1) %p, align 8
  %o = getelementptr inbounds i64, ptr addrspace(1) %out, i64 %w
  store i64 %v, ptr addrspace(1) %o, align 8
  ret void
}

define void @constant_words(ptr addrspace(2) noundef readonly %copy, ptr addrspace(1) noundef "air-buffer-no-alias" %out, i32 noundef %index) {
entry:
  %v0 = load i32, ptr addrspace(2) %copy, align 4
  %c1 = getelementptr inbounds i32, ptr addrspace(2) %copy, i64 1
  %v1 = load i32, ptr addrspace(2) %c1, align 4
  %c2 = getelementptr inbounds i32, ptr addrspace(2) %copy, i64 2
  %v2 = load i32, ptr addrspace(2) %c2, align 4
  %c3 = getelementptr inbounds i32, ptr addrspace(2) %copy, i64 3
  %v3 = load i32, ptr addrspace(2) %c3, align 4
  store i32 %v0, ptr addrspace(1) %out, align 4
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  store i32 %v1, ptr addrspace(1) %o1, align 4
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 2
  store i32 %v2, ptr addrspace(1) %o2, align 4
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 3
  store i32 %v3, ptr addrspace(1) %o3, align 4
  ret void
}

!air.kernel = !{!0, !8, !12}
!air.version = !{!1}
!air.language_version = !{!2}
!0 = !{ptr @copy_words, !3, !4}
!1 = !{i32 2, i32 8, i32 0}
!2 = !{!"Metal", i32 4, i32 0, i32 0}
!3 = !{}
!4 = !{!5, !6, !7}
!5 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"copy"}
!6 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!7 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"index"}
!8 = !{ptr @copy_pairs, !3, !9}
!9 = !{!10, !11, !7}
!10 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"copy"}
!11 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"out"}
!12 = !{ptr @constant_words, !3, !13}
!13 = !{!14, !6, !7}
!14 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"copy"}
"#;

    /// A dispatch of a kernel of [`COPY_WORDS`] over a `set_bytes` copy ([`read_copies`]): the
    /// kernel, the copy, its threads, and the words its `out` may hold after, one reading of them
    /// or another where Vulkan leaves the device a choice, and nothing else.
    struct CopyRead {
        function: &'static str,
        copy: &'static [u8],
        threads: u32,
        readings: &'static [&'static [u32]],
    }

    /// `copy_words` over 5 bytes, whose bound is 8: word 1 is the copy's fifth byte and the three
    /// zeros past it, and words 2 and 3, past the bound, read 0.
    const WORDS_READ: CopyRead = CopyRead {
        function: "copy_words",
        copy: &[1, 2, 3, 4, 5],
        threads: 4,
        readings: &[&[0x0403_0201, 0x0000_0005, 0, 0]],
    };

    /// `constant_words` over the same 5 bytes, at constant offsets: as [`WORDS_READ`].
    const CONSTANT_READ: CopyRead = CopyRead {
        function: "constant_words",
        copy: &[1, 2, 3, 4, 5],
        threads: 1,
        readings: &[&[0x0403_0201, 0x0000_0005, 0, 0]],
    };

    /// `copy_pairs` over 9 bytes, whose bound is 12, through a view: pair 1, bytes 8 to 15,
    /// straddles the bound, and robust buffer access 2 lets the device check the 64-bit load as
    /// two 32-bit accesses, its low word the copy's ninth byte and the three zeros past it and its
    /// high word, past the bound, 0 (lavapipe, RADV), or as one, partly past the range, which reads
    /// 0 in both words (the RTX 2080); pair 2 reads 0. Its high word reads nothing else.
    const PAIRS_READ: CopyRead = CopyRead {
        function: "copy_pairs",
        copy: &[1, 2, 3, 4, 5, 6, 7, 8, 9],
        threads: 3,
        readings: &[
            &[0x0403_0201, 0x0807_0605, 0x0000_0009, 0, 0, 0],
            &[0x0403_0201, 0x0807_0605, 0, 0, 0, 0],
        ],
    };

    /// [`PAIRS_READ`] at the copy's address, whose check takes the 8-byte load whole
    /// (`psb::limit`, the normative check): pair 1, partly past the bound, reads 0.
    const PAIRS_READ_AT_ADDRESSES: CopyRead = CopyRead {
        readings: &[&[0x0403_0201, 0x0807_0605, 0, 0, 0, 0]],
        ..PAIRS_READ
    };

    /// How `state`'s kernel reaches its slot 0: through a uniform view or a storage view of set 0
    /// (`crate::bound`), or at its address, checked.
    fn slot_zero(state: &ComputePipelineState) -> &'static str {
        let interface = &state.inner.compiled.whole.interface;
        match interface.views.iter().find(|&&(slot, _)| slot == 0) {
            Some((_, true)) => "a uniform view",
            Some((_, false)) => "a storage view",
            None => "its address",
        }
    }

    /// The assembled [`COPY_WORDS`].
    fn copy_library() -> crate::Library {
        use metal2vulkan_devtools::llvm_assemble_text;
        crate::Library::from_air(&llvm_assemble_text(COPY_WORDS)).expect("the library")
    }

    /// Each of `reads` on `device`, in one command buffer, after a command buffer that retired
    /// copied 40 whole chunks of 0xff bytes, every chunk of the ring's first block among them: each
    /// read's copy, bound at slot 0 by `set_bytes`, lies in one of those chunks, the first at its
    /// start, with the earlier command buffer's 0xff past its zeroed tail. Each kernel reaches its
    /// copy the way `reach` names for it ([`slot_zero`]), and its `out` holds the read's words
    /// after: the copy's bytes, then zeros up to its bound, its length rounded up to a multiple of
    /// 4, then zeros past it, never the earlier command buffer's 0xff.
    fn read_copies(
        name: &str,
        device: &Device,
        library: &crate::Library,
        reads: &[(CopyRead, &str)],
    ) {
        use crate::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
        let profile = device.translator().profile();
        let alignment = profile.limits().robust_storage_buffer_access_size_alignment;
        println!(
            "{name}: binds a kernel's buffers {}, constant views {}, \
             robustStorageBufferAccessSizeAlignment {alignment}",
            profile.binds_kernel_buffers(),
            device.core().constant_views
        );
        let states: Vec<ComputePipelineState> = (reads.iter())
            .map(|(read, _)| {
                let function = library.function(read.function).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                let state = device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers);
                state.unwrap_or_else(|error| panic!("{name}: {}: {error}", read.function))
            })
            .collect();
        let queue = device.new_command_queue(4).expect("a queue");
        let fill = vec![0xff; crate::ring::CHUNK as usize];
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer
            .compute_command_encoder(DispatchType::Serial)
            .expect("an encoder");
        for _ in 0..40 {
            (encoder.set_bytes(&fill, 0)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
        encoder.end_encoding();
        ran(name, &command_buffer);
        let mut arena = Arena::new(device);
        let outs: Vec<Buffer> = reads.iter().map(|_| arena.buffer()).collect();
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer
            .compute_command_encoder(DispatchType::Serial)
            .expect("an encoder");
        for (((read, _), state), out) in reads.iter().zip(&states).zip(&outs) {
            write_words(out, |_| 0x5a5a_5a5a);
            encoder.set_compute_pipeline_state(state).expect("a state");
            (encoder.set_bytes(read.copy, 0)).unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.set_buffer(Some(out), 0, 1).expect("a buffer");
            let threads = [read.threads, 1, 1];
            (encoder.dispatch_threads(threads, threads)).expect("a dispatch");
        }
        encoder.end_encoding();
        ran(name, &command_buffer);
        let hex = |words: &[u32]| {
            let words: Vec<String> = words.iter().map(|word| format!("{word:#010x}")).collect();
            words.join(" ")
        };
        let mut wrong = Vec::new();
        for (((read, reach), state), out) in reads.iter().zip(&states).zip(&outs) {
            let got = &words(out)[..read.readings[0].len()];
            let reached = slot_zero(state);
            println!(
                "{name}: {} over {} bytes, through {reached}, reads {}",
                read.function,
                read.copy.len(),
                hex(got)
            );
            if !read.readings.contains(&got) || reached != *reach {
                let readings: Vec<String> = read.readings.iter().copied().map(hex).collect();
                wrong.push(format!(
                    "{}: through {reached} read {}, not through {reach} {}",
                    read.function,
                    hex(got),
                    readings.join(" or ")
                ));
            }
        }
        assert!(wrong.is_empty(), "{name}: {wrong:#?}");
    }

    /// The options of a device whose translator binds a kernel's buffer arguments as storage
    /// buffers of set 0 but reads none of them through a uniform buffer: it reads a
    /// `maxStorageBufferRange` of `u32::MAX` in place of the device's own
    /// (`DeviceOptions::described`), so a device whose range alone keeps it from binding them,
    /// lavapipe's 128 MiB, binds them, and a `maxPerStageDescriptorUniformBuffers` of 30, one
    /// below set 0's uniform bindings, so `DeviceProfile::binds_constant_buffers` is false on every
    /// device. Every buffer the test binds is far below the device's own range.
    pub(crate) fn storage_views_alone() -> crate::DeviceOptions {
        crate::DeviceOptions {
            described: Some(|mut description| {
                description.limits.max_storage_buffer_range = u32::MAX;
                description.limits.max_per_stage_descriptor_uniform_buffers = 30;
                description
            }),
            ..crate::DeviceOptions::default()
        }
    }

    /// The options of a device whose translator reads a `maxStorageBufferRange` of `u32::MAX` in
    /// place of the device's own, so it binds a kernel's buffer arguments, and reads its
    /// constant-space arguments through uniform buffers, where the device's other answers allow:
    /// lavapipe's 128 MiB range alone keeps it from both.
    pub(crate) fn storage_range_raised() -> crate::DeviceOptions {
        crate::DeviceOptions {
            described: Some(|mut description| {
                description.limits.max_storage_buffer_range = u32::MAX;
                description
            }),
            ..crate::DeviceOptions::default()
        }
    }

    /// The options of a device described without `pipelineRobustness`: its translator reaches a
    /// kernel's buffers at their device addresses (`DeviceProfile::binds_kernel_buffers`), each
    /// access at an offset that is not a constant checked in the shader against the slot's pushed
    /// bounds (`FieldValue::BufferBounds`).
    pub(crate) fn addresses() -> crate::DeviceOptions {
        crate::DeviceOptions {
            described: Some(|mut description| {
                description
                    .features
                    .remove(&metal2vulkan::device::VkFeature::PipelineRobustness);
                description
            }),
            ..crate::DeviceOptions::default()
        }
    }

    /// A `set_bytes` copy reads as its bytes, then zeros up to its bound, its length rounded up to
    /// a multiple of 4, then zeros past it, through its storage view on a device that binds a
    /// kernel's buffers (a liberty: a device described so that it binds them, and reads none
    /// through a uniform buffer, [`storage_views_alone`]), where an earlier command buffer left
    /// 0xff in its ring chunk ([`read_copies`]): a 5-byte copy's word 1 is its fifth byte and three
    /// zeros, on a device whose `robustStorageBufferAccessSizeAlignment` is 1 as on one where it
    /// is 4, and a 9-byte copy's 64-bit pair 1, which straddles its bound, reads 0 in its high
    /// word and, in its low word, that byte and zeros or 0, as the device checks the load
    /// ([`PAIRS_READ`]). `constant_words` reads its constant-space argument through a storage
    /// view here. A device that binds no kernel's buffers under those options, for want of what
    /// they do not describe (the pipeline-robustness feature, robustBufferAccess2,
    /// robustBufferAccessUpdateAfterBind or a storage-buffer count), is skipped, visibly: it
    /// reaches the copies at their addresses, which
    /// [`every_device_reads_zero_past_a_set_bytes_copy_at_its_address`] holds.
    #[test]
    fn every_device_reads_zero_past_a_set_bytes_copy_in_a_reused_ring_chunk() {
        let library = copy_library();
        each_device_with(storage_views_alone, |name, _, device| {
            if !device.translator().profile().binds_kernel_buffers() {
                skipped(
                    name,
                    "binds no kernel's buffer arguments through storage views",
                );
                return;
            }
            let view = "a storage view";
            let reads = [
                (WORDS_READ, view),
                (PAIRS_READ, view),
                (CONSTANT_READ, view),
            ];
            read_copies(name, &device, &library, &reads);
        });
    }

    /// [`every_device_reads_zero_past_a_set_bytes_copy_in_a_reused_ring_chunk`] on a device that
    /// reads constant-space arguments through uniform views (a liberty: a device described with
    /// its `maxStorageBufferRange` raised, [`storage_range_raised`]): `constant_words` reads its
    /// 5-byte copy through a uniform view, whose bound is that copy's too, word 1 its fifth byte
    /// and three zeros, on a device whose `robustUniformBufferAccessSizeAlignment` is 1 as on one
    /// where it is larger. A device that reads no constant-space argument so is skipped, visibly.
    #[test]
    fn every_device_reads_zero_past_a_set_bytes_copy_through_a_uniform_view() {
        let library = copy_library();
        each_device_with(storage_range_raised, |name, _, device| {
            if !device.core().constant_views {
                skipped(
                    name,
                    "reads no constant-space argument through a uniform view",
                );
                return;
            }
            let storage = "a storage view";
            let reads = [
                (WORDS_READ, storage),
                (PAIRS_READ, storage),
                (CONSTANT_READ, "a uniform view"),
            ];
            read_copies(name, &device, &library, &reads);
        });
    }

    /// [`every_device_reads_zero_past_a_set_bytes_copy_in_a_reused_ring_chunk`] on a device that
    /// reaches a kernel's buffers at their addresses ([`addresses`]), each access at a run-time
    /// offset checked in the shader against the copy's bound: `copy_words` reads the 5-byte
    /// copy's word 1 as its fifth byte and three zeros, as a view does, and `copy_pairs` reads the
    /// 9-byte copy's pair 1 as 0, since the check takes the 64-bit load whole
    /// ([`PAIRS_READ_AT_ADDRESSES`]). `constant_words`, whose constant offsets carry no check, is
    /// not run.
    #[test]
    fn every_device_reads_zero_past_a_set_bytes_copy_at_its_address() {
        let library = copy_library();
        each_device_with(addresses, |name, _, device| {
            let address = "its address";
            let reads = [(WORDS_READ, address), (PAIRS_READ_AT_ADDRESSES, address)];
            read_copies(name, &device, &library, &reads);
        });
    }

    /// A dispatch after `setBufferOffset:atIndex:` alone writes the words of the slots moved and of
    /// no other, and makes a descriptor for none but a slot its kernel reaches through a uniform
    /// view, which starts at the slot's address: any other holds the set the last dispatch bound.
    /// Three dispatches in one encoder, the first of slots 0 and 1 as they were set, the second
    /// after slot 0 moved, the third after both did, each read and write at their own offsets. In
    /// three forms: at the buffers' addresses ([`addresses`]), through storage views alone
    /// ([`storage_views_alone`]) and with slot 0 through a uniform view ([`storage_range_raised`]).
    /// A device that binds no kernel's buffers, or none through a uniform view, under those options
    /// is skipped in that form, visibly. In an unoptimised build alone, whose encoder keeps the slots
    /// it wrote: an optimised one's instructions are counted.
    #[cfg(debug_assertions)]
    #[test]
    fn every_device_writes_the_words_of_a_moved_slot_alone() {
        let library = copy_library();
        type Form = (
            fn() -> crate::DeviceOptions,
            &'static str,
            &'static str,
            [[u32; 2]; 3],
            [u64; 2],
        );
        // Each dispatch's slots of written words and of made descriptors, then the sets written
        // and held.
        let forms: [Form; 3] = [
            (
                addresses,
                "copy_words",
                "its address",
                [[0b11, 0], [0b01, 0], [0b11, 0]],
                [0, 0],
            ),
            (
                storage_views_alone,
                "copy_words",
                "a storage view",
                [[0b11, 0b11], [0b01, 0], [0b11, 0]],
                [1, 2],
            ),
            (
                storage_range_raised,
                "constant_words",
                "a uniform view",
                [[0b10, 0b11], [0, 0b01], [0b10, 0b01]],
                [3, 0],
            ),
        ];
        for (options, kernel, reach, slots, sets) in forms {
            each_device_with(options, |name, _, device| {
                let function = library.function(kernel).expect("the kernel");
                let descriptor = crate::ComputePipelineDescriptor::new(
                    crate::StageSource::Function(crate::FunctionDescriptor::new(function)),
                );
                let state = (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                let reached = slot_zero(&state);
                if reached != reach {
                    skipped(
                        name,
                        format!("{kernel} reaches slot 0 through {reached}, not {reach}"),
                    );
                    return;
                }
                let block = (device.take_block(MemoryClass::Shared, 2048)).expect("a Shared block");
                let from = (device.new_buffer(block.id, 0, 1024, Some(0))).expect("a buffer");
                let to = (device.new_buffer(block.id, 1024, 1024, Some(0))).expect("a buffer");
                let word = |buffer: &Buffer, index: usize| {
                    let contents = buffer.contents().expect("a Shared buffer").cast::<u32>();
                    // SAFETY: the buffer is alive and 256 words long, and `index` is below that.
                    unsafe { contents.as_ptr().add(index) }
                };
                for index in 0..256 {
                    // SAFETY: as above, and no GPU work uses the buffers yet.
                    unsafe {
                        word(&from, index).write_volatile(1000 + index as u32);
                        word(&to, index).write_volatile(0);
                    }
                }
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let before = device.counters().metrics();
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                encoder.set_buffer(Some(&from), 0, 0).expect("a buffer");
                encoder.set_buffer(Some(&to), 0, 1).expect("a buffer");
                crate::encoder::WROTE_SLOTS.set([0; 2]);
                let mut filled = Vec::new();
                for (read, written) in [(0, 0), (256, 0), (512, 256)] {
                    encoder.set_buffer_offset(read, 0).expect("an offset");
                    encoder.set_buffer_offset(written, 1).expect("an offset");
                    (encoder.dispatch_threads([4, 1, 1], [4, 1, 1]))
                        .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                    filled.push(crate::encoder::WROTE_SLOTS.take());
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let after = device.counters().metrics();
                let bound = [
                    after.buffer_sets_written - before.buffer_sets_written,
                    after.buffer_sets_held - before.buffer_sets_held,
                ];
                println!(
                    "{name}: {kernel}, slot 0 through {reached}: the slots of written words and of \
                     made descriptors {filled:?}, the sets written and held {bound:?}"
                );
                // SAFETY: the buffer is alive and its work completed.
                let read = |index| unsafe { word(&to, index).read_volatile() };
                let words = [0, 1, 2, 3, 64, 65, 66, 67].map(read);
                let want = [1064, 1065, 1066, 1067, 1128, 1129, 1130, 1131];
                assert_eq!(words, want, "{name}: {kernel}: at the offsets moved to");
                assert_eq!(filled, slots, "{name}: {kernel}: what each dispatch wrote");
                assert_eq!(bound, sets, "{name}: {kernel}: the sets written and held");
            });
        }
    }

    /// `set_bytes` data longer than one parameter ring chunk, 80,000 bytes, more than an
    /// Apple M3 Max takes: a dispatch reads every word of the copy, those past the chunk's 64 KiB
    /// among them, and a second copy of 4 bytes set after it on the same encoder lies in the ring
    /// as before; and the block the long copy took goes back once its command buffer retired: with
    /// the block-maker thread's frees held it counts in `Gauges::unfreed_bytes`, at least the
    /// copy's bytes, and once they go on those read 0 while `Metrics::unfreed_bytes_max` keeps at
    /// least the copy's bytes.
    #[test]
    fn every_device_dispatches_over_set_bytes_past_one_ring_chunk() {
        const LONG: usize = 20_000;
        each_device(|name, _, device| {
            let len = (LONG * 4) as u64;
            let block = (device.take_block(MemoryClass::Shared, 2 * len)).expect("a Shared block");
            let a = (device.new_buffer(block.id, 0, len, Some(0))).expect("a buffer");
            let o = (device.new_buffer(block.id, len, len, Some(0))).expect("a buffer");
            let contents = a.contents().expect("a Shared buffer").cast::<u32>();
            for index in 0..LONG {
                // SAFETY: the buffer is alive, `LONG` words long, and no GPU work uses it.
                unsafe { (contents.as_ptr().add(index)).write_volatile(index as u32) };
            }
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let (counters, core) = (device.counters(), device.core());
            let unfreed = || counters.gauges().unfreed_bytes;
            let until = |what: &str, done: &dyn Fn() -> bool| {
                let deadline = std::time::Instant::now() + PATIENCE;
                while !done() {
                    assert!(std::time::Instant::now() < deadline, "{name}: {what}");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            };
            until("nothing given back", &|| unfreed() == 0);
            // The frees go on again however the test ends, so the device's teardown never waits on
            // a held one.
            struct Held<'a>(&'a crate::submit_calls::SubmitCalls);
            impl Drop for Held<'_> {
                fn drop(&mut self) {
                    self.0.hold_frees(false);
                }
            }
            core.submit_calls.hold_frees(true);
            let held_frees = Held(&core.submit_calls);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&a), 0, 0).expect("a buffer");
            let bytes: Vec<u8> = (0..LONG as u32)
                .flat_map(|index| (100 + index).to_le_bytes())
                .collect();
            (encoder.set_bytes(&bytes, 1)).unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.set_buffer(Some(&o), 0, 2).expect("a buffer");
            (encoder.dispatch_threads([LONG as u32, 1, 1], [16, 1, 1])).expect("a dispatch");
            encoder.set_bytes(&7u32.to_le_bytes(), 1).expect("bytes");
            (encoder.dispatch_threads([1, 1, 1], [1, 1, 1])).expect("a dispatch");
            encoder.end_encoding();
            ran(name, &command_buffer);
            let contents = o.contents().expect("a Shared buffer").cast::<u32>();
            // SAFETY: the buffer is alive and `LONG` words long, and its work completed.
            let got: Vec<u32> = (0..LONG)
                .map(|index| unsafe { contents.as_ptr().add(index).read_volatile() })
                .collect();
            let mut want: Vec<u32> = (0..LONG as u32).map(|index| 2 * index + 100).collect();
            want[0] = 7;
            assert_eq!(got, want, "{name}");
            until("the long copy's block given back", &|| unfreed() >= len);
            drop(held_frees);
            until("the long copy's block freed", &|| unfreed() == 0);
            let most = counters.metrics().unfreed_bytes_max;
            assert!(
                most >= len,
                "{name}: at most {most} bytes unfreed at once, below the long copy's {len}"
            );
        });
    }

    /// The user-space instructions a dispatch of a kernel that does not read the stage-in region
    /// (`add`) retires on the encoding thread, with no region set, with `set_stage_in_region`
    /// called before each, and the setter's own, called as often with no dispatch between: the
    /// second less the third is the first, within 2% and 16 instructions, so such a kernel pays
    /// nothing for a region it does not read. Printed per dispatch, and held, in an optimised
    /// build where the kernel offers the counter (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_counts_no_instructions_for_a_stage_in_region_a_kernel_does_not_read() {
        use crate::Region;
        const DISPATCHES: u32 = 512;
        each_device(|name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let mut arena = Arena::new(&device);
            let (a, b, o) = (arena.buffer(), arena.buffer(), arena.buffer());
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let region = Region {
                origin: [1, 2, 3],
                size: [4, 5, 6],
            };
            let mut per_dispatch = Vec::new();
            // No region, a region set before each dispatch, and the setter with no dispatch.
            for (set, dispatched) in [(false, true), (true, true), (true, false)] {
                let mut counted = 0;
                dispatched_on(name, &queue, &state, |encoder| {
                    for (slot, buffer) in [&a, &b, &o].into_iter().enumerate() {
                        encoder.set_buffer(Some(buffer), 0, slot as u32)?;
                    }
                    let dispatch = |encoder: &mut ComputeCommandEncoder| {
                        (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]))
                            .unwrap_or_else(|error| panic!("{name}: {error}"))
                    };
                    // One dispatch first, so the counted ones find their facts made.
                    dispatch(encoder);
                    ((), counted) = (counter.measure(|| {
                        for _ in 0..DISPATCHES {
                            if set {
                                encoder.set_stage_in_region(region);
                            }
                            if dispatched {
                                dispatch(encoder);
                            }
                        }
                    }))
                    .expect("a count");
                    Ok(())
                });
                per_dispatch.push(counted / u64::from(DISPATCHES));
            }
            let [plain, with_region, setter] = per_dispatch[..] else {
                unreachable!("three arms");
            };
            println!(
                "{name}: user-space instructions a dispatch: {plain} with no stage-in region, \
                 {with_region} with one set before each, of which the setter alone {setter}"
            );
            crate::tests::budget::measured(name);
            let paid = with_region.saturating_sub(setter);
            assert!(
                paid.abs_diff(plain) <= (plain / 50).max(16),
                "{name}: a dispatch {plain} instructions, {paid} under a region it does not read"
            );
        });
    }

    /// A kernel of `textures` textures (`texture2d<float, access::read>`, texture slots from 0)
    /// and `buffers` buffers (buffer slots from 0, at least one): thread `gid` stores at word `gid`
    /// of the last buffer the bits of texel (0, 0)'s red in each texture and word `gid` of the
    /// other buffers, summed.
    pub(crate) fn slots_kernel(textures: usize, buffers: usize) -> String {
        let mut params = Vec::new();
        let mut meta = Vec::new();
        let mut body = String::from("  %w = zext i32 %gid to i64\n  %a0 = add i32 0, 0\n");
        let mut declarations = String::new();
        if textures > 0 {
            body.push_str("  %s = tail call ptr addrspace(2) @air.get_read_sampler()\n");
            declarations.push_str(
                "declare ptr addrspace(2) @air.get_read_sampler()\n\
                 declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)\n",
            );
        }
        for k in 0..textures {
            params.push(format!("ptr addrspace(1) %t{k}"));
            meta.push(format!(
                "!{} = !{{i32 {k}, !\"air.texture\", !\"air.location_index\", i32 {k}, i32 1, !\"air.read\", !\"air.arg_type_name\", !\"texture2d<float, read>\", !\"air.arg_name\", !\"t{k}\"}}",
                10 + k
            ));
            body.push_str(&format!(
                "  %r{k} = tail call {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1) %t{k}, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)\n  %x{k} = extractvalue {{ <4 x float>, i8 }} %r{k}, 0\n  %e{k} = extractelement <4 x float> %x{k}, i64 0\n  %f{k} = bitcast float %e{k} to i32\n  %a{} = add i32 %a{k}, %f{k}\n",
                k + 1
            ));
        }
        for k in 0..buffers {
            let argument = textures + k;
            params.push(format!(
                "ptr addrspace(1) noundef \"air-buffer-no-alias\" %b{k}"
            ));
            let last = k + 1 == buffers;
            let access = if last { "air.read_write" } else { "air.read" };
            meta.push(format!(
                "!{} = !{{i32 {argument}, !\"air.buffer\", !\"air.location_index\", i32 {k}, i32 1, !\"{access}\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b{k}\"}}",
                10 + argument
            ));
            if !last {
                body.push_str(&format!(
                    "  %p{k} = getelementptr inbounds i32, ptr addrspace(1) %b{k}, i64 %w\n  %v{k} = load i32, ptr addrspace(1) %p{k}, align 4\n  %a{} = add i32 %a{argument}, %v{k}\n",
                    argument + 1
                ));
            }
        }
        let (gid, sum, out) = (textures + buffers, textures + buffers - 1, buffers - 1);
        params.push("i32 noundef %gid".to_owned());
        meta.push(format!(
            "!{} = !{{i32 {gid}, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"gid\"}}",
            10 + gid
        ));
        body.push_str(&format!(
            "  %o = getelementptr inbounds i32, ptr addrspace(1) %b{out}, i64 %w\n  store i32 %a{sum}, ptr addrspace(1) %o, align 4\n  ret void\n"
        ));
        let args: Vec<String> = (10..=10 + gid).map(|k| format!("!{k}")).collect();
        format!(
            "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
             target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
             define void @slots({}) {{\n{body}}}\n\n{declarations}\n\
             !air.kernel = !{{!0}}\n!air.version = !{{!1}}\n!air.language_version = !{{!2}}\n\
             !0 = !{{ptr @slots, !3, !4}}\n!1 = !{{i32 2, i32 8, i32 0}}\n!2 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n!3 = !{{}}\n!4 = !{{{}}}\n{}\n",
            params.join(", "),
            args.join(", "),
            meta.join("\n")
        )
    }

    /// Set 1, the texture and sampler arrays, is bound for compute before the first kernel of a
    /// command buffer that reads it, not before its first kernel: a kernel of two buffers alone and
    /// one that reads a texture too, in turn, the first of each command buffer either of them.
    #[test]
    fn every_device_binds_the_texture_arrays_before_the_first_kernel_that_reads_them() {
        use crate::{
            ComputePipelineDescriptor, FunctionDescriptor, IndexClass, Library, StageSource,
            StorageMode,
        };
        use metal2vulkan_devtools::llvm_assemble_text;
        /// Whether each dispatch's kernel reads the texture, an encoder's in a list and a command
        /// buffer's encoders in one of those.
        const READS: [&[&[bool]]; 3] = [
            &[&[false, true, false, true], &[true, false]],
            &[&[true, false, true]],
            &[&[false], &[true]],
        ];
        let libraries = [0, 1].map(|textures| {
            Library::from_air(&llvm_assemble_text(&slots_kernel(textures, 2))).expect("the library")
        });
        each_device(|name, _, device| {
            let states = libraries.each_ref().map(|library| {
                let function = library.function("slots").expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1)).expect("a grant");
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.storage_mode = StorageMode::Shared;
            d.usage = TextureUsage::SHADER_READ;
            let texture =
                (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            crate::tests::draw::on_device::put(&texture, 0, 0, &[0xff; 64]);
            let count = 1 + READS.concat().concat().len();
            let block = (device.take_block(MemoryClass::Shared, 256 * count as u64))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffers: Vec<Buffer> = (0..count)
                .map(|at| {
                    let at = 256 * at as u64;
                    (device.new_buffer(block.id, at, 256, Some(0))).expect("a buffer")
                })
                .collect();
            let (input, mut outputs) = (&buffers[0], buffers[1..].iter());
            write_words(input, |word| 1000 + word);
            let queue = device.new_command_queue(3).expect("a queue");
            for encoders in READS {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut wants = Vec::new();
                for dispatches in encoders {
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    for &reads in *dispatches {
                        let into = outputs.next().expect("a buffer for each dispatch");
                        let mut bind = || {
                            encoder.set_compute_pipeline_state(&states[usize::from(reads)])?;
                            encoder.set_texture(reads.then_some(&texture), 0)?;
                            encoder.set_buffer(Some(input), 0, 0)?;
                            encoder.set_buffer(Some(into), 0, 1)?;
                            encoder.dispatch_threads([64, 1, 1], [64, 1, 1])
                        };
                        bind().unwrap_or_else(|error| panic!("{name}: {error}"));
                        wants.push((into, reads));
                    }
                    encoder.end_encoding();
                }
                ran(name, &command_buffer);
                for (at, (into, reads)) in wants.into_iter().enumerate() {
                    let texel = if reads { 1.0f32.to_bits() } else { 0 };
                    let want: Vec<u32> = (0..64).map(|word| texel + 1000 + word).collect();
                    assert_eq!(words(into), want, "{name}: {encoders:?}: dispatch {at}");
                }
            }
        });
    }

    /// The most user-space instructions a dispatch of [`slots_kernel`]'s four textures and eight
    /// buffers may retire on the encoding thread, its slots set once before the dispatches, on a
    /// device opened without the validation layer, its count the runtime's and the driver's, in an
    /// optimised build: the most measured, an RTX 3090's 4 342 (NVIDIA 620.85.02), plus a tenth
    /// (`copy_over`'s bound of a draw past kept textures), rounded up. The rest measured fewer: an
    /// RTX 5080 Laptop GPU 4 185 (NVIDIA 615.71.09), an RTX 2080 3 734 (NVIDIA 620.85.02), an Iris
    /// Xe 2 408 (ANV), a Radeon 780M and an RX 7900 XTX 1 690 each (RADV) and lavapipe 1 418 (in
    /// the lavapipe image: llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4). It is the bar on the
    /// work every dispatch pays whatever its slots, which the difference the next two hold
    /// cancels.
    const DISPATCH_INSTRUCTIONS: u64 = 4_777;

    /// The most user-space instructions a dispatch of four textures and eight buffers may retire
    /// past a dispatch of one buffer, each with its slots set once, on a device that binds a
    /// kernel's buffers (`DeviceProfile::binds_kernel_buffers`), in an optimised build: the most
    /// measured, an RTX 2080's 230 (3 734 less 3 504, NVIDIA 620.85.02), and the 81 its driver's
    /// count moved from one run to another, plus a tenth, rounded up. The rest of the form
    /// measured less: an RTX 3090 229 (4 342 less 4 113), the RTX 5080 Laptop GPU 133 (4 185 less
    /// 4 052), an Iris Xe 28 (2 408 less 2 380), and a Radeon 780M and an RX 7900 XTX 13 each
    /// (1 690 less 1 677). A dispatch that finds the last one's slots walks none of them: what is
    /// left is the comparison of its push bytes, and the driver's.
    const BOUND_SLOTS_INSTRUCTIONS: u64 = 343;

    /// The same on a device that reaches a kernel's buffers at their addresses, in an optimised
    /// build: lavapipe's 18 in the lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD
    /// Zen 4; 1 369 less 1 351), rounded up to 32, fewer than three for each of the eleven slots.
    const ADDRESS_SLOTS_INSTRUCTIONS: u64 = 32;

    /// The most user-space instructions a dispatch of four textures and eight buffers after one
    /// buffer's offset moved may retire, the `setBufferOffset:atIndex:` and the dispatch together,
    /// on a device that reaches a kernel's buffers at their addresses, in an optimised build:
    /// lavapipe's 1 266 in the lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4),
    /// plus a twentieth, rounded up.
    const MOVED_OFFSET_INSTRUCTIONS: u64 = 1_330;

    /// The same of one after another buffer of the same memory was bound at a slot, the bind and the
    /// dispatch together. Lavapipe's 1 656 in the lavapipe image, plus a twentieth, rounded up.
    const OTHER_BUFFER_INSTRUCTIONS: u64 = 1_739;

    /// And of one after another texture was, what a kernel that reaches textures finds again of its
    /// slots: 4 402 there, plus a twentieth, rounded up.
    const OTHER_TEXTURE_INSTRUCTIONS: u64 = 4_623;

    /// The user-space instructions a dispatch retires on the encoding thread, 512 dispatches in
    /// one encoder after its slots are set once, of a kernel of four textures and eight buffers and
    /// of a kernel of one buffer, on the same device in the same run: the first at most
    /// [`DISPATCH_INSTRUCTIONS`], and the first past the second at most the bar of the device's
    /// form, [`BOUND_SLOTS_INSTRUCTIONS`] where it binds a kernel's buffers and
    /// [`ADDRESS_SLOTS_INSTRUCTIONS`] where it reaches them at their addresses. A dispatch after
    /// no change records the dispatch alone; the checks of the bound buffers' alignments and of
    /// each texture's usage against its slot's access run once after a change, so work grown at
    /// every dispatch for each slot shows in the difference, which the driver's cost of a dispatch
    /// of any slots leaves out. The one-buffer kernel takes none of the four textures, so the
    /// difference holds the textures' work too, which a reference of the same four would cancel.
    /// Then 512 more of the first kernel, each after its first buffer's bind offset moved, which
    /// looks at that slot again and writes its words: at most [`MOVED_OFFSET_INSTRUCTIONS`]
    /// where the device reaches a kernel's buffers at their addresses, and printed alone where it
    /// binds them, whose driver takes the push. And 512 after another buffer was bound at a slot,
    /// and 512 after another texture was, held likewise to [`OTHER_BUFFER_INSTRUCTIONS`] and
    /// [`OTHER_TEXTURE_INSTRUCTIONS`]: after another buffer of the same memory the dispatch looks
    /// at that slot again, writes its words and its descriptor and takes its block, and after
    /// another texture it asks each slot again what the kernel's content depends on, and a texture
    /// no more than its ID where nothing else depends on it.
    /// Printed per dispatch, and held, in an optimised build where the kernel offers the counter
    /// (Linux; `crate::tests::budget`).
    ///
    /// The three bars are counts of an optimised build on the dated nightly
    /// `rust-toolchain.toml` pins. Lavapipe, RADV and ANV measured the same in every run, within
    /// two instructions, and lavapipe the same in two fresh builds whose locks held serde 1.0.229
    /// and 1.0.230. NVIDIA's drivers did too but for an RTX 2080, whose difference read one of two
    /// values 81 apart from one run to another. A toolchain
    /// bump measures the bars again, on lavapipe and on a card of the bound form, in the commit
    /// that moves the pin.
    #[test]
    fn every_device_dispatches_twelve_slots_within_the_instruction_budget() {
        use crate::{
            ComputePipelineDescriptor, FunctionDescriptor, IndexClass, Library, StageSource,
            Texture,
        };
        use metal2vulkan_devtools::llvm_assemble_text;
        const DISPATCHES: u32 = 512;
        // Four textures and eight buffers, then one buffer.
        let mut libraries = Vec::new();
        for (textures, buffers) in [(4, 8), (0, 1)] {
            libraries.push((
                textures,
                buffers,
                Library::from_air(&llvm_assemble_text(&slots_kernel(textures, buffers)))
                    .expect("the library"),
            ))
        }
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, 8 * 512))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffers: Vec<Buffer> = (0..8)
                .map(|k| (device.new_buffer(block.id, k * 512, 512, Some(0))).expect("a buffer"))
                .collect();
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 1, 1);
            d.usage = TextureUsage::SHADER_READ;
            let textures: Vec<Texture> = (1..=4)
                .map(|index| (device.new_texture(&d, Some(index))).expect("a texture"))
                .collect();
            let queue = device.new_command_queue(4).expect("a queue");
            let (mut per_dispatch, mut moved, mut rebound) = (Vec::new(), 0, [0; 2]);
            for (texture_count, buffer_count, library) in &libraries {
                let function = library.function("slots").expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                let state = device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer
                    .compute_command_encoder(DispatchType::Concurrent)
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                for (slot, texture) in (0..).zip(&textures[..*texture_count]) {
                    (encoder.set_texture(Some(texture), slot)).expect("a texture");
                }
                for (slot, buffer) in (0..).zip(&buffers[..*buffer_count]) {
                    (encoder.set_buffer(Some(buffer), 0, slot)).expect("a buffer");
                }
                let dispatch = |encoder: &mut ComputeCommandEncoder| {
                    (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                };
                // One dispatch first, so the counted ones find their facts made.
                dispatch(&mut encoder);
                let ((), counted) = (counter.measure(|| {
                    for _ in 0..DISPATCHES {
                        dispatch(&mut encoder);
                    }
                }))
                .expect("a count");
                if *texture_count > 0 {
                    let ((), counted) = (counter.measure(|| {
                        for k in 1..=DISPATCHES {
                            (encoder.set_buffer_offset(16 * u64::from(k % 2), 0))
                                .expect("an offset");
                            dispatch(&mut encoder);
                        }
                    }))
                    .expect("a count");
                    moved = counted / u64::from(DISPATCHES);
                    let ((), counted) = (counter.measure(|| {
                        for k in 1..=DISPATCHES {
                            let other = &buffers[1 + (k % 2) as usize];
                            (encoder.set_buffer(Some(other), 0, 1)).expect("a buffer");
                            dispatch(&mut encoder);
                        }
                    }))
                    .expect("a count");
                    rebound[0] = counted / u64::from(DISPATCHES);
                    let ((), counted) = (counter.measure(|| {
                        for k in 1..=DISPATCHES {
                            let other = &textures[(k % 2) as usize];
                            (encoder.set_texture(Some(other), 0)).expect("a texture");
                            dispatch(&mut encoder);
                        }
                    }))
                    .expect("a count");
                    rebound[1] = counted / u64::from(DISPATCHES);
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                per_dispatch.push(counted / u64::from(DISPATCHES));
            }
            let [twelve, one] = per_dispatch[..] else {
                unreachable!("two arms");
            };
            let (form, bar) = if device.translator().profile().binds_kernel_buffers() {
                ("bound", BOUND_SLOTS_INSTRUCTIONS)
            } else {
                ("address", ADDRESS_SLOTS_INSTRUCTIONS)
            };
            let more = twelve.saturating_sub(one);
            println!(
                "{name}: user-space instructions a dispatch, its slots set once: {twelve} of four \
                 textures and eight buffers (the budget {DISPATCH_INSTRUCTIONS}), {one} of one \
                 buffer, {more} more for the eleven slots in the {form} form (the bar {bar}); \
                 {moved} of the first after an offset moved (the bar in the address form \
                 {MOVED_OFFSET_INSTRUCTIONS})"
            );
            let [buffer, texture] = rebound;
            println!(
                "{name}: user-space instructions a dispatch of those twelve slots, another buffer \
                 bound before it: {buffer} (the bar in the address form \
                 {OTHER_BUFFER_INSTRUCTIONS}); another texture: {texture} (the bar \
                 {OTHER_TEXTURE_INSTRUCTIONS})"
            );
            crate::tests::budget::measured(name);
            assert!(
                more <= bar,
                "{name}: a dispatch of twelve slots {more} instructions past one of one buffer, \
                 over the {form} form's {bar}"
            );
            assert!(
                twelve <= DISPATCH_INSTRUCTIONS,
                "{name}: a dispatch {twelve} instructions, over {DISPATCH_INSTRUCTIONS}"
            );
            assert!(
                form == "bound" || moved <= MOVED_OFFSET_INSTRUCTIONS,
                "{name}: a dispatch after an offset moved {moved} instructions, over \
                 {MOVED_OFFSET_INSTRUCTIONS}"
            );
            assert!(
                form == "bound" || buffer <= OTHER_BUFFER_INSTRUCTIONS,
                "{name}: a dispatch after another buffer was bound {buffer} instructions, over \
                 {OTHER_BUFFER_INSTRUCTIONS}"
            );
            assert!(
                form == "bound" || texture <= OTHER_TEXTURE_INSTRUCTIONS,
                "{name}: a dispatch after another texture was bound {texture} instructions, over \
                 {OTHER_TEXTURE_INSTRUCTIONS}"
            );
            drop((queue, textures, buffers));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A kernel written for this test, as AIR text (no MSL source), the compute harness's
    /// `lcg_step`: `words[index] = words[index] * 1664525 + increment`, `words` a device buffer at
    /// slot 0 and `increment` a constant-space `uint` at slot 1.
    const LCG_STEP: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @lcg_step(ptr addrspace(1) noundef "air-buffer-no-alias" %words, ptr addrspace(2) noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %increment, i32 noundef %index) {
entry:
  %w = zext i32 %index to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %words, i64 %w
  %v = load i32, ptr addrspace(1) %p, align 4
  %m = mul i32 %v, 1664525
  %i = load i32, ptr addrspace(2) %increment, align 4
  %s = add i32 %m, %i
  store i32 %s, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!1}
!air.language_version = !{!2}
!0 = !{ptr @lcg_step, !3, !4}
!1 = !{i32 2, i32 8, i32 0}
!2 = !{!"Metal", i32 4, i32 0, i32 0}
!3 = !{}
!4 = !{!5, !6, !7}
!5 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"words"}
!6 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"increment"}
!7 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"index"}
"#;

    /// The most user-space instructions a dispatch of [`LCG_STEP`] with its own `set_bytes` of
    /// the four-byte increment before it may retire on the encoding thread, the call's and the
    /// dispatch's together, on a device that reaches a kernel's buffers at their addresses, opened
    /// without the validation layer, in an optimised build: lavapipe's 2 185 in the lavapipe
    /// image (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4), plus a tenth, rounded up. The
    /// cards measured each bind a kernel's buffers, the form [`BOUND_SET_BYTES_INSTRUCTIONS`]
    /// holds.
    const ADDRESS_SET_BYTES_INSTRUCTIONS: u64 = 2_404;

    /// The same on a device that binds a kernel's buffers (`DeviceProfile::binds_kernel_buffers`),
    /// a bar for each driver, as the driver's own calls are most of the count on some: the count
    /// measured there, plus a tenth, rounded up. Measured: the Radeon 780M's 4 153 (RADV on Mesa
    /// 26.3.2); the Iris Xe's 6 926 (ANV on Mesa 26.2.6); the RTX 5080 Laptop's 11 731
    /// (NVIDIA 615.71.09).
    const BOUND_SET_BYTES_INSTRUCTIONS: DriverBars = DriverBars {
        radv: 4_569,
        anv: 7_619,
        nvidia: 12_905,
    };

    /// The user-space instructions a dispatch retires on the encoding thread with its own
    /// `set_bytes` before it, 512 such pairs in one serial encoder of one threadgroup of
    /// [`LCG_STEP`] each, the increment a new four bytes at every pair, as the compute harness's
    /// `dispatch_chain` records them. The count is the least of four such command buffers', one
    /// after another: the first makes the pools its sets of set 0 come from (`crate::bound`), which
    /// the later ones take again. It is at most [`ADDRESS_SET_BYTES_INSTRUCTIONS`] on a device that
    /// reaches a kernel's buffers at their addresses, and at most [`BOUND_SET_BYTES_INSTRUCTIONS`]
    /// on a device that binds them. The words end as every step leaves them.
    /// Printed per dispatch, and held, in an optimised build where the kernel offers the counter
    /// (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_dispatches_after_its_own_set_bytes_within_the_instruction_budget() {
        use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
        use metal2vulkan_devtools::llvm_assemble_text;
        const DISPATCHES: u32 = 512;
        const ENCODERS: u32 = 4;
        let increment = |step: u32| 1_013_904_223u32.wrapping_add(step);
        let library = Library::from_air(&llvm_assemble_text(LCG_STEP)).expect("the library");
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let mut arena = Arena::new(&device);
            let words_buffer = arena.buffer();
            write_words(&words_buffer, |index| index);
            let function = library.function("lcg_step").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut least = u64::MAX;
            for round in 0..ENCODERS {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                (encoder.set_buffer(Some(&words_buffer), 0, 0)).expect("a buffer");
                let step = |encoder: &mut ComputeCommandEncoder, k: u32| {
                    (encoder.set_bytes(&increment(k).to_le_bytes(), 1))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    (encoder.dispatch_threadgroups([1, 1, 1], [WORDS as u32, 1, 1]))
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                };
                // One pair first, so the counted ones find their facts made.
                let first = round * (DISPATCHES + 1);
                step(&mut encoder, first);
                let ((), counted) = (counter.measure(|| {
                    for k in 1..=DISPATCHES {
                        step(&mut encoder, first + k);
                    }
                }))
                .expect("a count");
                encoder.end_encoding();
                ran(name, &command_buffer);
                least = least.min(counted / u64::from(DISPATCHES));
            }
            let expected: Vec<u32> = (0..WORDS as u32)
                .map(|word| {
                    (0..ENCODERS * (DISPATCHES + 1)).fold(word, |word, k| {
                        word.wrapping_mul(1_664_525).wrapping_add(increment(k))
                    })
                })
                .collect();
            assert_eq!(words(&words_buffer), expected, "{name}");
            let per_dispatch = least;
            let (form, bar) = if device.translator().profile().binds_kernel_buffers() {
                ("bound", BOUND_SET_BYTES_INSTRUCTIONS.of(&device))
            } else {
                ("address", ADDRESS_SET_BYTES_INSTRUCTIONS)
            };
            println!(
                "{name}: user-space instructions a dispatch with its own set_bytes before it: \
                 {per_dispatch} in the {form} form (the bar {bar})"
            );
            crate::tests::budget::measured(name);
            assert!(
                per_dispatch <= bar,
                "{name}: a dispatch with its own set_bytes {per_dispatch} instructions, over the \
                 {form} form's {bar}"
            );
        });
    }

    /// The most user-space instructions a dispatch over its state's last dispatch may retire on the
    /// encoding thread where one of its three buffers is another one and the other two moved, the
    /// three binds and the dispatch together, on a device that reaches a kernel's buffers at their
    /// addresses, opened without the validation layer, in an optimised build: lavapipe's 2 005
    /// in the lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4), plus a tenth,
    /// rounded up.
    const ADDRESS_AGAIN_INSTRUCTIONS: u64 = 2_206;

    /// The same on a device that binds a kernel's buffers (`DeviceProfile::binds_kernel_buffers`),
    /// a bar for each driver, as the driver's own calls are most of the count on some: the count
    /// measured there, plus a tenth, rounded up. Measured: the Radeon 780M's 3 542 (RADV on Mesa
    /// 26.3.2); the RTX 5080 Laptop's 6 430 (NVIDIA 615.71.09). ANV's is not counted yet, and
    /// NVIDIA's stands there.
    const BOUND_AGAIN_INSTRUCTIONS: DriverBars = DriverBars {
        radv: 3_897,
        anv: 7_073,
        nvidia: 7_073,
    };

    /// The user-space instructions a dispatch retires on the encoding thread where a program runs
    /// one kernel over many small pieces of work, as a path renderer's fills do: 512 dispatches of
    /// one state in one concurrent encoder, each one threadgroup of 2 to 32 threads, with the
    /// kernel's three buffers bound before each: the first another buffer than the last time, the
    /// others at other offsets. The count is the least of four such encoders', at most
    /// [`ADDRESS_AGAIN_INSTRUCTIONS`] on a device that reaches a kernel's buffers at their
    /// addresses, and at most [`BOUND_AGAIN_INSTRUCTIONS`] on a device that binds them. Every
    /// counted dispatch goes by the last one's facts, and each piece's words end as its kernel
    /// writes them. Printed per dispatch, and held, in an optimised build where the kernel offers
    /// the counter (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_dispatches_again_over_moved_buffers_within_the_instruction_budget() {
        use crate::encoder::DISPATCHED_AGAIN;
        use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
        use metal2vulkan_devtools::llvm_assemble_text;
        const DISPATCHES: u32 = 512;
        /// The words of a piece, at most, and the bytes between two pieces' in the last buffer.
        const PIECE: u32 = 32;
        const APART: u64 = 4 * PIECE as u64;
        let threads = |k: u32| 2 + 7 * k % 31;
        let library =
            Library::from_air(&llvm_assemble_text(&slots_kernel(0, 3))).expect("the library");
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let length = u64::from(DISPATCHES + 1) * APART;
            let block = (device.take_block(MemoryClass::Shared, 4 * length))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffers: Vec<Buffer> = (0..4)
                .map(|k| {
                    (device.new_buffer(block.id, k * length, length, Some(0))).expect("a buffer")
                })
                .collect();
            let words = |buffer: &Buffer| {
                let contents = buffer.contents().expect("a Shared buffer").cast::<u32>();
                // SAFETY: the buffer is `length` bytes of words, alive, and no work uses it while
                // the slice is.
                unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), length as usize / 4) }
            };
            let first = [1_000_000u32, 2_000_000];
            for (buffer, first) in buffers.iter().zip(first) {
                words(buffer).fill(first);
            }
            for (at, word) in (0..).zip(words(&buffers[2])) {
                *word = at;
            }
            words(&buffers[3]).fill(0);
            let function = library.function("slots").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut least = u64::MAX;
            for _ in 0..4 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer
                    .compute_command_encoder(DispatchType::Concurrent))
                .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                let again = |encoder: &mut ComputeCommandEncoder, k: u32| {
                    let binds = [
                        (&buffers[(k % 2) as usize], 0),
                        (&buffers[2], 16 * u64::from(k % 64)),
                        (&buffers[3], u64::from(k) * APART),
                    ];
                    for (slot, (buffer, offset)) in (0..).zip(binds) {
                        (encoder.set_buffer(Some(buffer), offset, slot)).expect("a buffer");
                    }
                    let threads = [threads(k), 1, 1];
                    (encoder.dispatch_threads(threads, threads))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                };
                // One first, so the counted ones find their facts made.
                again(&mut encoder, 0);
                let before = DISPATCHED_AGAIN.get();
                let ((), counted) = (counter.measure(|| {
                    for k in 1..=DISPATCHES {
                        again(&mut encoder, k);
                    }
                }))
                .expect("a count");
                assert_eq!(
                    DISPATCHED_AGAIN.get() - before,
                    DISPATCHES as usize,
                    "{name}: the dispatches by the last one's facts"
                );
                encoder.end_encoding();
                ran(name, &command_buffer);
                least = least.min(counted / u64::from(DISPATCHES));
            }
            for (k, piece) in (0..).zip(words(&buffers[3]).chunks(PIECE as usize)) {
                let word = |at: u32| match at < threads(k) {
                    true => first[(k % 2) as usize] + 4 * (k % 64) + at,
                    false => 0,
                };
                assert_eq!(
                    piece,
                    (0..PIECE).map(word).collect::<Vec<_>>(),
                    "{name}: the words of dispatch {k}"
                );
            }
            let (form, bar) = if device.translator().profile().binds_kernel_buffers() {
                ("bound", BOUND_AGAIN_INSTRUCTIONS.of(&device))
            } else {
                ("address", ADDRESS_AGAIN_INSTRUCTIONS)
            };
            println!(
                "{name}: user-space instructions a dispatch over the last one's state with its \
                 three buffers bound before it, one another and two moved: {least} in the {form} \
                 form (the bar {bar})"
            );
            crate::tests::budget::measured(name);
            assert!(
                least <= bar,
                "{name}: a dispatch over moved buffers {least} instructions, over the {form} \
                 form's {bar}"
            );
            drop((queue, buffers));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A kernel written for this test, as AIR text (no MSL source): `out[index] = a[index] *
    /// FACTOR + b[index] + bias`, `a`, `b` and `out` device buffers at slots 0 to 2, `bias` a
    /// constant-space `uint` at slot 3.
    fn layer_kernel(factor: u32) -> String {
        format!(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @layer(ptr addrspace(1) noundef readonly "air-buffer-no-alias" %a, ptr addrspace(1) noundef readonly "air-buffer-no-alias" %b, ptr addrspace(1) noundef "air-buffer-no-alias" %out, ptr addrspace(2) noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %bias, i32 noundef %index) {{
entry:
  %w = zext i32 %index to i64
  %pa = getelementptr inbounds i32, ptr addrspace(1) %a, i64 %w
  %pb = getelementptr inbounds i32, ptr addrspace(1) %b, i64 %w
  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %w
  %va = load i32, ptr addrspace(1) %pa, align 4
  %vb = load i32, ptr addrspace(1) %pb, align 4
  %m = mul i32 %va, {factor}
  %s = add i32 %m, %vb
  %i = load i32, ptr addrspace(2) %bias, align 4
  %t = add i32 %s, %i
  store i32 %t, ptr addrspace(1) %po, align 4
  ret void
}}

!air.kernel = !{{!0}}
!air.version = !{{!1}}
!air.language_version = !{{!2}}
!0 = !{{ptr @layer, !3, !4}}
!1 = !{{i32 2, i32 8, i32 0}}
!2 = !{{!"Metal", i32 4, i32 0, i32 0}}
!3 = !{{}}
!4 = !{{!5, !6, !7, !8, !9}}
!5 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}}
!6 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b"}}
!7 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!8 = !{{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"bias"}}
!9 = !{{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"index"}}
"#
        )
    }

    /// The most user-space instructions a dispatch of [`layer_kernel`] with its own state, its own
    /// three buffers and its own `set_bytes` before it may retire on the encoding thread, the
    /// setters' and the dispatch's together, on a device that reaches a kernel's buffers at their
    /// addresses, opened without the validation layer, in an optimised build: lavapipe's 3 914
    /// in the lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4), plus a tenth,
    /// rounded up.
    const ADDRESS_LAYER_INSTRUCTIONS: u64 = 4_306;

    /// The same on a device that binds a kernel's buffers (`DeviceProfile::binds_kernel_buffers`),
    /// a bar for each driver, as the driver's own calls are most of the count on some: the count
    /// measured there, plus a tenth, rounded up. Measured: the Radeon 780M's 6 739 (RADV on Mesa
    /// 26.3.2); the Iris Xe's 10 601 (ANV on Mesa 26.2.6); the RTX 5080 Laptop's 14 595
    /// (NVIDIA 615.71.09).
    const BOUND_LAYER_INSTRUCTIONS: DriverBars = DriverBars {
        radv: 7_413,
        anv: 11_662,
        nvidia: 16_055,
    };

    /// The user-space instructions a dispatch retires on the encoding thread where all it takes
    /// changes before it, as a neural network's layers record: 512 dispatches in one serial
    /// encoder, each of the other of two states than the last, over the next three of eight
    /// Shared buffers, with a new four bytes. The count is the least of four such encoders', at
    /// most [`ADDRESS_LAYER_INSTRUCTIONS`] on a device that reaches a kernel's buffers at their
    /// addresses, and at most [`BOUND_LAYER_INSTRUCTIONS`] on a device that binds them. The words
    /// end as the layers leave them. Printed per dispatch, and held, in an optimised build where
    /// the kernel offers the counter (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_dispatches_a_network_s_layers_within_the_instruction_budget() {
        use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
        use metal2vulkan_devtools::llvm_assemble_text;
        const LAYERS: u32 = 512;
        const BUFFERS: usize = 8;
        const ENCODERS: u32 = 4;
        const FACTORS: [u32; 2] = [1_664_525, 22_695_477];
        let mut libraries = Vec::new();
        for factor in FACTORS {
            libraries.push(
                Library::from_air(&llvm_assemble_text(&layer_kernel(factor))).expect("the library"),
            );
        }
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let block = (device.take_block(MemoryClass::Shared, BUFFERS as u64 * 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffers: Vec<Buffer> = (0..BUFFERS as u64)
                .map(|k| (device.new_buffer(block.id, k * 256, 256, Some(0))).expect("a buffer"))
                .collect();
            let first = |buffer: usize, index: u32| buffer as u32 * 1_013 + index;
            for (k, buffer) in buffers.iter().enumerate() {
                write_words(buffer, |index| first(k, index));
            }
            let states: Vec<_> = (libraries.iter())
                .map(|library| {
                    let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                        FunctionDescriptor::new(library.function("layer").expect("the kernel")),
                    ));
                    (device.new_compute_pipeline_state(
                        &descriptor,
                        crate::tests::no_constexpr_samplers,
                    ))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                })
                .collect();
            // Layer `k`'s two inputs, output, factor and bias.
            let shape = |k: u32| {
                let at = k as usize;
                let buffers = [at % BUFFERS, (at + 1) % BUFFERS, (at + 2) % BUFFERS];
                (buffers, at % 2, k.wrapping_mul(1_013_904_223))
            };
            let layer = |encoder: &mut ComputeCommandEncoder, k: u32| {
                let (layered, state, bias) = shape(k);
                (encoder.set_compute_pipeline_state(&states[state])).expect("a state");
                for (slot, at) in (0..).zip(layered) {
                    (encoder.set_buffer(Some(&buffers[at]), 0, slot)).expect("a buffer");
                }
                (encoder.set_bytes(&bias.to_le_bytes(), 3)).expect("the bytes");
                (encoder.dispatch_threadgroups([1, 1, 1], [WORDS as u32, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let mut dispatched = Vec::new();
            let mut least = u64::MAX;
            for round in 0..ENCODERS {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("an encoder");
                let layers = round * (LAYERS + 2)..(round + 1) * (LAYERS + 2);
                dispatched.extend(layers.clone());
                // Two layers first, so the counted ones find both pipelines made.
                let mut layers = layers;
                for k in layers.by_ref().take(2) {
                    layer(&mut encoder, k);
                }
                let ((), counted) = (counter.measure(|| {
                    for k in layers {
                        layer(&mut encoder, k);
                    }
                }))
                .expect("a count");
                encoder.end_encoding();
                ran(name, &command_buffer);
                least = least.min(counted / u64::from(LAYERS));
            }
            let mut expected: Vec<Vec<u32>> = (0..BUFFERS)
                .map(|k| (0..WORDS as u32).map(|index| first(k, index)).collect())
                .collect();
            for k in dispatched {
                let ([a, b, out], state, bias) = shape(k);
                for word in 0..WORDS {
                    expected[out][word] = (expected[a][word].wrapping_mul(FACTORS[state]))
                        .wrapping_add(expected[b][word])
                        .wrapping_add(bias);
                }
            }
            for (k, buffer) in buffers.iter().enumerate() {
                assert_eq!(words(buffer), expected[k], "{name}: buffer {k}");
            }
            let (form, bar) = if device.translator().profile().binds_kernel_buffers() {
                ("bound", BOUND_LAYER_INSTRUCTIONS.of(&device))
            } else {
                ("address", ADDRESS_LAYER_INSTRUCTIONS)
            };
            println!(
                "{name}: user-space instructions a dispatch with its own state, buffers and \
                 set_bytes before it: {least} in the {form} form (the bar {bar})"
            );
            crate::tests::budget::measured(name);
            assert!(
                least <= bar,
                "{name}: a dispatch with its own state, buffers and set_bytes {least} \
                 instructions, over the {form} form's {bar}"
            );
            drop((queue, buffers));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// What the encoders of a command buffer count reaches the device's counters once, as the
    /// command buffer commits, or as it drops uncommitted: none of it while the command buffer
    /// takes encoders.
    #[test]
    fn every_device_adds_what_a_command_buffer_counts_as_it_commits_or_drops() {
        use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
        use metal2vulkan_devtools::llvm_assemble_text;
        let library =
            Library::from_air(&llvm_assemble_text(&slots_kernel(0, 1))).expect("the library");
        crate::tests::command::on_device::each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let function = library.function("slots").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let counted = || {
                let metrics = device.counters().metrics();
                [
                    metrics.passes,
                    metrics.address_dispatches + metrics.bound_dispatches,
                ]
            };
            for commits in [true, false] {
                let before = counted();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                for _ in 0..3 {
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    encoder.set_compute_pipeline_state(&state).expect("a state");
                    (encoder.set_buffer(Some(&buffer), 0, 0)).expect("a buffer");
                    (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                    assert_eq!(counted(), before, "{name}: counted before the commit");
                }
                match commits {
                    true => ran(name, &command_buffer),
                    false => drop(command_buffer),
                }
                assert_eq!(
                    counted(),
                    before.map(|count| count + 3),
                    "{name}: counted once it {}",
                    if commits { "commits" } else { "drops" }
                );
            }
        });
    }

    /// The most user-space instructions a compute encoder of one dispatch may retire on the
    /// encoding thread, open to end, on a device that reaches a kernel's buffers at their
    /// addresses, opened without the validation layer, its count the runtime's and the driver's, in
    /// an optimised build: lavapipe's 3 224 in the lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits,
    /// on an AMD Zen 4), plus a tenth, rounded up.
    const ENCODER_INSTRUCTIONS: u64 = 3_547;

    /// The user-space instructions a compute encoder of one dispatch retires on the encoding thread
    /// from its open to its end, as an image filter or a frame graph encodes one: a serial encoder
    /// that sets a state and a buffer of its own, dispatches once and ends, 128 of them in one
    /// command buffer after one uncounted, each reading and writing the buffer the last wrote. The
    /// count is the least of four such command buffers', at most [`ENCODER_INSTRUCTIONS`] where the
    /// device reaches a kernel's buffers at their addresses, and printed alone where it binds them.
    /// Printed per encoder, and held, in an optimised build where the kernel offers the counter
    /// (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_encodes_an_encoder_of_one_dispatch_within_the_instruction_budget() {
        use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
        use metal2vulkan_devtools::llvm_assemble_text;
        const ENCODERS: u32 = 128;
        let library =
            Library::from_air(&llvm_assemble_text(&slots_kernel(0, 1))).expect("the library");
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let function = library.function("slots").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let mut least = u64::MAX;
            for _ in 0..4 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encode = || {
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    encoder.set_compute_pipeline_state(&state).expect("a state");
                    (encoder.set_buffer(Some(&buffer), 0, 0)).expect("a buffer");
                    (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                };
                encode();
                let ((), counted) = (counter.measure(|| {
                    for _ in 0..ENCODERS {
                        encode();
                    }
                }))
                .expect("a count");
                ran(name, &command_buffer);
                least = least.min(counted / u64::from(ENCODERS));
            }
            let binds = device.translator().profile().binds_kernel_buffers();
            println!(
                "{name}: user-space instructions an encoder of one dispatch, open to end: {least} \
                 (the bar {ENCODER_INSTRUCTIONS}, held {})",
                !binds
            );
            crate::tests::budget::measured(name);
            assert!(
                binds || least <= ENCODER_INSTRUCTIONS,
                "{name}: an encoder of one dispatch {least} instructions, over \
                 {ENCODER_INSTRUCTIONS}"
            );
        });
    }

    /// The most user-space instructions a compute encoder of one dispatch with its own state and
    /// seven buffers may retire on the encoding thread, open to end, on a device that reaches a
    /// kernel's buffers at their addresses, as [`ENCODER_INSTRUCTIONS`]: lavapipe's 5 544 in the
    /// lavapipe image (llvmpipe, LLVM 23.1.1, 128 bits, on an AMD Zen 4), plus a tenth, rounded up.
    const OWN_ENCODER_INSTRUCTIONS: u64 = 6_099;

    /// The user-space instructions a compute encoder of one dispatch retires on the encoding thread
    /// from its open to its end, where each sets the other of two states than the last and seven
    /// buffers other than the last's, as a program encodes a frame's kernels or a network's layers:
    /// 512 serial encoders in one command buffer after two uncounted. The count is the least of
    /// four such command buffers', at most [`OWN_ENCODER_INSTRUCTIONS`] where the device reaches a
    /// kernel's buffers at their addresses, and printed alone where it binds them. Printed per
    /// encoder, and held, in an optimised build where the kernel offers the counter (Linux;
    /// `crate::tests::budget`).
    #[test]
    fn every_device_encodes_a_dispatch_of_its_own_state_and_buffers_within_the_instruction_budget()
    {
        use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
        use metal2vulkan_devtools::llvm_assemble_text;
        const ENCODERS: usize = 512;
        const BUFFERS: usize = 32;
        const SLOTS: usize = 7;
        let text = slots_kernel(0, SLOTS);
        let other = text.replace("%a0 = add i32 0, 0", "%a0 = add i32 1, 0");
        assert_ne!(text, other, "two kernels");
        let libraries = [text, other]
            .map(|text| Library::from_air(&llvm_assemble_text(&text)).expect("the library"));
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let block = (device.take_block(MemoryClass::Shared, BUFFERS as u64 * 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffers: Vec<Buffer> = (0..BUFFERS as u64)
                .map(|k| (device.new_buffer(block.id, k * 256, 256, Some(0))).expect("a buffer"))
                .collect();
            let states: Vec<_> = (libraries.iter())
                .map(|library| {
                    let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                        FunctionDescriptor::new(library.function("slots").expect("the kernel")),
                    ));
                    (device.new_compute_pipeline_state(
                        &descriptor,
                        crate::tests::no_constexpr_samplers,
                    ))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                })
                .collect();
            let queue = device.new_command_queue(4).expect("a queue");
            let mut least = u64::MAX;
            for _ in 0..4 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encode = |k: usize| {
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    (encoder.set_compute_pipeline_state(&states[k % 2])).expect("a state");
                    for slot in 0..SLOTS {
                        let buffer = &buffers[(k * SLOTS + slot) % BUFFERS];
                        (encoder.set_buffer(Some(buffer), 0, slot as u32)).expect("a buffer");
                    }
                    (encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1]))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                };
                (0..2).for_each(encode);
                let ((), counted) =
                    (counter.measure(|| (2..ENCODERS + 2).for_each(encode))).expect("a count");
                ran(name, &command_buffer);
                least = least.min(counted / ENCODERS as u64);
            }
            let binds = device.translator().profile().binds_kernel_buffers();
            println!(
                "{name}: user-space instructions an encoder of one dispatch with its own state and \
                 seven buffers: {least} in the {} form (the bar {OWN_ENCODER_INSTRUCTIONS}, held {})",
                if binds { "bound" } else { "address" },
                !binds
            );
            crate::tests::budget::measured(name);
            assert!(
                binds || least <= OWN_ENCODER_INSTRUCTIONS,
                "{name}: an encoder of one dispatch with its own state and seven buffers {least} \
                 instructions, over {OWN_ENCODER_INSTRUCTIONS}"
            );
            drop((queue, buffers));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// The most user-space instructions a command buffer's first dispatch may retire in a serial
    /// encoder past the same in a concurrent one, eight buffers bound, in an optimised build: fewer
    /// than a walk of the eight for what they depend on, which a serial encoder's dispatch takes
    /// once something was marked, and a concurrent one's never. The dispatch itself takes 22 more.
    /// The rest is room for the driver, whose count of one call moves from process to process, and
    /// between the two kinds within one, by up to 154.
    const FIRST_DISPATCH_ORDER_INSTRUCTIONS: u64 = 256;

    /// The user-space instructions a command buffer's one dispatch, of eight buffers, retires on
    /// the encoding thread in its call, the least of 64 after 16 uncounted, in a serial encoder and
    /// in a concurrent one, in turns: the hazard sets hold nothing the first dispatch could depend
    /// on, so its accesses are walked once in either, to mark them, and the serial one retires at
    /// most [`FIRST_DISPATCH_ORDER_INSTRUCTIONS`] more. The device is opened without the validation
    /// layer. Printed, and held, in an optimised build where the kernel offers the counter (Linux;
    /// `crate::tests::budget`).
    #[test]
    fn every_device_orders_a_command_buffer_s_first_dispatch_at_no_cost() {
        use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
        use metal2vulkan_devtools::llvm_assemble_text;
        let library =
            Library::from_air(&llvm_assemble_text(&slots_kernel(0, 8))).expect("the library");
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let block = (device.take_block(MemoryClass::Shared, 8 * 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffers: Vec<Buffer> = (0..8)
                .map(|k| (device.new_buffer(block.id, k * 256, 256, Some(0))).expect("a buffer"))
                .collect();
            let function = library.function("slots").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            // Each round holds both kinds, in the order of the Thue-Morse sequence: whatever the
            // runtime and the driver use again each second, fourth or eighth command buffer, both
            // kinds come to all of it, and the least of each is over the same.
            let mut least = [u64::MAX; 2];
            for round in 0..80u32 {
                for turn in 0..2 {
                    let at = ((2 * round + turn).count_ones() % 2) as usize;
                    let kind = [DispatchType::Serial, DispatchType::Concurrent][at];
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder =
                        (command_buffer.compute_command_encoder(kind)).expect("an encoder");
                    encoder.set_compute_pipeline_state(&state).expect("a state");
                    for (slot, buffer) in (0..).zip(&buffers) {
                        (encoder.set_buffer(Some(buffer), 0, slot)).expect("a buffer");
                    }
                    let (dispatched, counted) = (counter
                        .measure(|| encoder.dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])))
                    .expect("a count");
                    dispatched.unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    if round >= 16 {
                        least[at] = least[at].min(counted);
                    }
                }
            }
            let [serial, concurrent] = least;
            println!(
                "{name}: user-space instructions a command buffer's first dispatch, of eight \
                 buffers: {serial} in a serial encoder, {concurrent} in a concurrent one"
            );
            crate::tests::budget::measured(name);
            assert!(
                serial <= concurrent + FIRST_DISPATCH_ORDER_INSTRUCTIONS,
                "{name}: a serial encoder's first dispatch {serial} instructions, a concurrent \
                 one's {concurrent}"
            );
            drop((queue, buffers));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A threadgroup of 2^64 + 4 threads, which a 64-bit product counts as 4, is past Metal's
    /// maximum, as one of 1,025 is; one of the maximum is within it. No device is opened.
    #[test]
    fn a_threadgroup_whose_threads_pass_64_bits_is_past_metal_s_maximum() {
        let interface = interface(Vec::new(), Vec::new(), 0);
        let checked = |size| crate::encoder::size_checked(&interface, size);
        assert!(checked([32, 32, 1]).is_ok());
        for size in [[1_025, 1, 1], [769_546, 494_770, 48_448_661]] {
            let max = 1024;
            match checked(size) {
                Err(Error::Refused(refusal)) => {
                    assert_eq!(refusal, Refusal::ThreadgroupSize { size, max })
                }
                other => panic!("{size:?}: {other:?}"),
            }
        }
    }

    /// A dispatch whose kernel takes a bound buffer's address to be a multiple of an alignment
    /// (`FieldValue::BufferAddress`'s mask, `RuntimeFact::AddressAlignment` in a translated
    /// kernel) that the address, the buffer's `gpuAddress` plus the offset, is not is refused, as
    /// Metal's API validation refuses the bind offset (`Refusal::BufferOffsetAlignment`), and
    /// records nothing. At each alignment, 2, 4, 8 and 16, every bind 1, 3, 4, 8, 12 or 15 bytes
    /// past a multiple of 16 that is not a multiple of the alignment is refused (17 binds) and
    /// leaves every word as it was; the same buffer bound 16 bytes past one then runs, stepping
    /// the 16 words from its address. This kernel has no function to lower a variant from, as a
    /// kernel the consumer compiled has none, so its binds at a multiple of 4 under 8 and 16 are
    /// refused too (`PipelineInner::variant`).
    #[test]
    fn every_device_refuses_a_bound_address_off_its_alignment() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut refusals = 0;
            for align in [2u64, 4, 8, 16] {
                let fields = vec![
                    region(),
                    Field {
                        place: Place::Push(32),
                        value: FieldValue::BufferAddress {
                            slot: 0,
                            mask: align - 1,
                        },
                    },
                ];
                let buffers = vec![(0, Access::ReadWrite)];
                let state = ComputePipelineState::for_test(
                    &device,
                    &kernels::STEP,
                    interface(buffers, fields, 40),
                )
                .expect("the step kernel");
                let x = arena.buffer();
                assert_eq!(x.gpu_address() % 16, 0, "{name}: the buffer's address");
                write_words(&x, |index| index);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                for at in [1u64, 3, 4, 8, 12, 15] {
                    if at % align == 0 {
                        continue;
                    }
                    encoder.set_buffer(Some(&x), 32 + at, 0).expect("a buffer");
                    assert!(
                        matches!(
                            encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1]),
                            Err(Error::Refused(Refusal::BufferOffsetAlignment {
                                index: 0,
                                offset,
                                alignment,
                            })) if offset == 32 + at && alignment == align
                        ),
                        "{name}: alignment {align}, bound at 32 + {at}"
                    );
                    refusals += 1;
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let unchanged: Vec<u32> = (0..WORDS as u32).collect();
                assert_eq!(words(&x), unchanged, "{name}: alignment {align}, refused");
                dispatched_on(name, &queue, &state, |encoder| {
                    encoder.set_buffer(Some(&x), 48, 0)?;
                    encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])
                });
                let expected: Vec<u32> = (0..WORDS as u32)
                    .map(|index| match (12..28).contains(&index) {
                        true => index * 2 + 1,
                        false => index,
                    })
                    .collect();
                assert_eq!(
                    words(&x),
                    expected,
                    "{name}: alignment {align}, bound at 48"
                );
            }
            assert_eq!(refusals, 17, "{name}: the binds");
            println!("{name}: {refusals} binds off their alignment refused, each aligned bind run");
        });
    }

    /// Whether a kernel takes a buffer where it is bound is asked of the kernel a dispatch runs,
    /// whichever was set when the buffer was bound: one binding stands through kernels that take
    /// the slot's address at a multiple of 4 and of 16, set before it and after it. Each dispatch
    /// is refused where its own kernel does not take the binding, and steps the 16 words from it
    /// where it does.
    #[test]
    fn every_device_asks_a_bound_address_of_the_kernel_set_after_the_bind() {
        /// The kernel that takes any word's address, or the one that takes a multiple of 16.
        #[derive(Clone, Copy, Debug)]
        enum Step {
            Any,
            Sixteen,
            Bind(u64),
            Runs,
            Refused,
        }
        use Step::{Any, Bind, Refused, Runs, Sixteen};
        let encoders: [&[Step]; 4] = [
            // Bound before any kernel is set.
            &[Bind(4), Sixteen, Refused, Any, Runs],
            // Moved under the kernel that takes it, with that kernel's facts held.
            &[Any, Bind(0), Runs, Bind(4), Sixteen, Refused, Any, Runs],
            // Moved under the kernel that does not, which no dispatch runs again.
            &[Sixteen, Bind(16), Runs, Bind(4), Any, Runs, Runs],
            // There and back between two dispatches of one kernel.
            &[
                Sixteen,
                Bind(16),
                Runs,
                Bind(4),
                Any,
                Sixteen,
                Bind(32),
                Runs,
            ],
        ];
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let kernel = |mask| {
                let address = Field {
                    place: Place::Push(32),
                    value: FieldValue::BufferAddress { slot: 0, mask },
                };
                let interface =
                    interface(vec![(0, Access::ReadWrite)], vec![region(), address], 40);
                ComputePipelineState::for_test(&device, &kernels::STEP, interface)
                    .expect("the step kernel")
            };
            let (any, sixteen) = (kernel(3), kernel(15));
            for steps in encoders {
                let x = arena.buffer();
                write_words(&x, |index| index);
                let mut expected: Vec<u32> = (0..WORDS as u32).collect();
                let mut bound = 0;
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("an encoder");
                for step in steps {
                    match *step {
                        Any => encoder.set_compute_pipeline_state(&any).expect("a state"),
                        Sixteen => (encoder.set_compute_pipeline_state(&sixteen)).expect("a state"),
                        Bind(offset) => {
                            encoder.set_buffer(Some(&x), offset, 0).expect("a buffer");
                            bound = offset as usize / 4;
                        }
                        Runs => {
                            (encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1]))
                                .unwrap_or_else(|error| panic!("{name}, {steps:?}: {error}"));
                            for word in &mut expected[bound..bound + 16] {
                                *word = *word * 2 + 1;
                            }
                        }
                        Refused => {
                            let answer = encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1]);
                            assert!(
                                matches!(
                                    answer,
                                    Err(Error::Refused(Refusal::BufferOffsetAlignment {
                                        index: 0,
                                        alignment: 16,
                                        ..
                                    }))
                                ),
                                "{name}, {steps:?}: {answer:?}"
                            );
                        }
                    }
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                assert_eq!(words(&x), expected, "{name}, {steps:?}");
            }
        });
    }

    /// A serial encoder places a barrier at each hazard and none between independent dispatches;
    /// a concurrent encoder places one only on request. Each is a dispatch's hazard barrier
    /// (`Metrics::dispatch_hazard_barriers`), and the segment's end its own
    /// (`Metrics::segment_end_barriers`). The values show the order held.
    #[test]
    fn every_device_places_barriers_at_hazards_only() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let state = step(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let count = 8;

            // Dependent: every dispatch reads and writes one buffer.
            let x = arena.buffer();
            write_words(&x, |index| index);
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&x), 0, 0).expect("a buffer");
            for _ in 0..count {
                encoder
                    .dispatch_threadgroups([4, 1, 1], [16, 1, 1])
                    .expect("a dispatch");
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            // A barrier before each dispatch but the first, and the segment's end.
            assert_eq!(after.barriers - before.barriers, count, "{name}: dependent");
            let causes = |after: &crate::Metrics, before: &crate::Metrics| {
                [
                    after.dispatch_hazard_barriers - before.dispatch_hazard_barriers,
                    after.segment_end_barriers - before.segment_end_barriers,
                ]
            };
            assert_eq!(causes(&after, &before), [count - 1, 1], "{name}: dependent");
            // Each after the write of the dispatch before it.
            let split = sources(&after, &before);
            assert_eq!(split, only(0, count - 1), "{name}: dependent, by source");
            let chained = |start: u32| (0..count).fold(start, |x, _| x * 2 + 1);
            let expected: Vec<u32> = (0..WORDS as u32).map(chained).collect();
            assert_eq!(words(&x), expected, "{name}: dependent");

            // Independent: each dispatch has a buffer of its own.
            let buffers: Vec<Buffer> = (0..count).map(|_| arena.buffer()).collect();
            for buffer in &buffers {
                write_words(buffer, |index| index);
            }
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            for buffer in &buffers {
                encoder.set_buffer(Some(buffer), 0, 0).expect("a buffer");
                encoder
                    .dispatch_threadgroups([4, 1, 1], [16, 1, 1])
                    .expect("a dispatch");
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            assert_eq!(after.barriers - before.barriers, 1, "{name}: independent");
            assert_eq!(causes(&after, &before), [0, 1], "{name}: independent");
            assert_eq!(
                sources(&after, &before),
                [0; 9],
                "{name}: independent, by source"
            );
            let expected: Vec<u32> = (0..WORDS as u32).map(|x| x * 2 + 1).collect();
            for buffer in &buffers {
                assert_eq!(words(buffer), expected, "{name}: independent");
            }

            // Concurrent: barriers where asked for, and none at the hazards.
            write_words(&x, |index| index);
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Concurrent)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&x), 0, 0).expect("a buffer");
            for index in 0..count {
                if index > 0 {
                    encoder.memory_barrier();
                }
                encoder
                    .dispatch_threadgroups([4, 1, 1], [16, 1, 1])
                    .expect("a dispatch");
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            assert_eq!(
                after.barriers - before.barriers,
                count,
                "{name}: concurrent"
            );
            // Each memory barrier is owed, and paid by the dispatch after it, which reads the
            // write before it: counted as that dependency.
            assert_eq!(
                causes(&after, &before),
                [count - 1, 1],
                "{name}: concurrent"
            );
            let split = sources(&after, &before);
            assert_eq!(split, only(0, count - 1), "{name}: concurrent, by source");
            let expected: Vec<u32> = (0..WORDS as u32).map(chained).collect();
            assert_eq!(words(&x), expected, "{name}: concurrent");
        });
    }

    /// A heap's resources conflict in the hazard sets where their bytes meet: in a
    /// serial encoder, a dispatch that uses a heap's buffer after one that wrote another of the
    /// heap over the same bytes, or over some of them, gets a barrier, and the second sees the
    /// first's writes; one over bytes apart gets none, nor do two heaps' buffers. After 32
    /// buffers apart, the next takes one. Each barrier counts in the heap's source, one after a
    /// write of the same buffer too, whether or not a dispatch repeats the one before it. A buffer
    /// past its heap's end is refused, and the device's map of heaps stays bounded as heaps come
    /// and go.
    #[test]
    fn every_device_orders_a_heap_s_resources_whose_bytes_meet() {
        each_device(|name, _, device| {
            let state = step(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let block = (device.take_block(MemoryClass::Shared, 32768)).expect("a Shared block");
            let heap = |offset, len| HeapRange {
                block: block.id,
                offset,
                len,
            };
            let placed = |at: HeapRange, offset| {
                (device.new_heap_buffer(at, offset, WORDS as u64 * 4))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            // Dispatches of `step`, each over one buffer, set where it is not the last one's: the
            // barriers they take, the segment's end among them, and the dispatches' by source.
            let barriers = |buffers: &[&Buffer]| -> (u64, [u64; 9]) {
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                let mut last = None;
                for &buffer in buffers {
                    if !last
                        .replace(buffer)
                        .is_some_and(|last| std::ptr::eq(last, buffer))
                    {
                        encoder.set_buffer(Some(buffer), 0, 0).expect("a buffer");
                    }
                    encoder
                        .dispatch_threadgroups([4, 1, 1], [16, 1, 1])
                        .expect("a dispatch");
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let after = device.counters().metrics();
                (after.barriers - before.barriers, sources(&after, &before))
            };
            let (a, b) = (placed(heap(0, 1024), 0), placed(heap(0, 1024), 0));
            let apart = placed(heap(0, 1024), 512);
            let other = placed(heap(4096, 1024), 0);

            // Over the same bytes: the second step reads the first's words.
            let heap_source = (2, only(7, 1));
            write_words(&a, |index| index);
            assert_eq!(
                barriers(&[&a, &b]),
                heap_source,
                "{name}: one heap, the same bytes"
            );
            let twice: Vec<u32> = (0..WORDS as u32).map(|x| (x * 2 + 1) * 2 + 1).collect();
            assert_eq!(words(&b), twice, "{name}: one heap, the same bytes");

            // Apart in one heap: nothing to order, side by side too, until one is used again.
            assert_eq!(
                barriers(&[&a, &apart]),
                (1, [0; 9]),
                "{name}: one heap, apart"
            );
            let across = (device.new_heap_buffer(heap(0, 1024), 256, WORDS as u64 * 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                barriers(&[&a, &across, &apart, &across, &a]),
                heap_source,
                "{name}: three buffers side by side, then the second and the first again"
            );
            let inner = (device.new_heap_buffer(heap(1024, 1024), 0, 512)).expect("a buffer");
            let part = placed(heap(1024, 1024), 256);
            write_words(&part, |index| index);
            let first = barriers(&[&inner, &part]);
            assert_eq!(first, heap_source, "{name}: one within the other's bytes");
            // Past the accesses whose bytes the sets hold, a heap's resources are one again.
            let row: Vec<Buffer> = (0..SPANS as u64 + 2)
                .map(|at| placed(heap(8192, 16384), at * 256))
                .collect();
            let row: Vec<&Buffer> = row.iter().collect();
            assert_eq!(
                barriers(&row[..SPANS]),
                (1, [0; 9]),
                "{name}: {SPANS} buffers apart"
            );
            assert_eq!(
                barriers(&row),
                heap_source,
                "{name}: two past the {SPANS} buffers' bytes held"
            );
            // One buffer of a heap by dispatches that repeat the first.
            assert_eq!(
                barriers(&[&a, &a, &a]),
                (3, only(7, 2)),
                "{name}: one heap's buffer"
            );
            // Two heaps of one block: two resources.
            assert_eq!(
                barriers(&[&apart, &other]),
                (1, [0; 9]),
                "{name}: two heaps"
            );

            match device.new_heap_buffer(heap(0, 1024), 1000, 256) {
                Err(Error::Refused(refusal)) => assert_eq!(
                    refusal,
                    Refusal::HeapBufferPlace {
                        offset: 1000,
                        length: 256,
                        heap_len: 1024
                    },
                    "{name}: a buffer past its heap's end"
                ),
                other => panic!("{name}: a buffer past its heap's end: {:?}", other.err()),
            }

            // Heaps that come and go: the map drops the gone ones.
            for at in 0..200 {
                drop(placed(heap(at * 32, 32 + WORDS as u64 * 4), 0));
            }
            let entries = device.core().heap_ids.entries();
            assert!(
                entries <= 64 + 4,
                "{name}: {entries} heaps mapped after 200 came and went"
            );
        });
    }

    /// Each of the dispatches' barriers counts in one source, the sources summing to
    /// `Metrics::dispatch_hazard_barriers`: a write of a buffer the dispatch before only read; an
    /// encoder's end before a dispatch of another buffer, and before one of the buffer the
    /// encoder before wrote, which counts as that dependency; a render pass's end that moved
    /// nothing home; an indirect dispatch whose arguments a dispatch wrote, past a barrier that did
    /// not reach their read, where one whose arguments nothing wrote has none; a read outside every
    /// resource after a write; and a memory barrier in a concurrent encoder before a dispatch of
    /// another buffer. A barrier with several causes counts once.
    #[test]
    fn every_device_counts_each_dispatch_barrier_in_one_source() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (add, step) = (add(&device), step(&device));
            let wild = step_reading_unbound(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            // The sources the commands `record` encodes into one command buffer add, and every
            // barrier they and the segment's end add.
            let grown = |record: &dyn Fn(&CommandBuffer)| -> ([u64; 9], u64) {
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                record(&command_buffer);
                ran(name, &command_buffer);
                let after = counters.metrics();
                (sources(&after, &before), after.barriers - before.barriers)
            };
            let serial = |command_buffer: &CommandBuffer| {
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder")
            };
            let [a, b, c, d, o, x, y, args] = std::array::from_fn(|_| arena.buffer());
            for buffer in [&a, &b, &c, &d, &o, &x, &y] {
                write_words(buffer, |index| index);
            }
            write_words(&args, |index| u32::from(index < 3));

            // A write of a buffer the dispatch before only read, and the segment's end.
            let split = grown(&|command_buffer| {
                let mut encoder = serial(command_buffer);
                dispatch(&mut encoder, &add, &[&a, &b, &o]);
                dispatch(&mut encoder, &add, &[&c, &d, &a]);
                encoder.end_encoding();
            });
            assert_eq!(split, (only(1, 1), 2), "{name}: a write after a read");

            // Three encoders that write: the second's dispatch pays the first's end, the third's
            // the second's and reads the second's write.
            let split = grown(&|command_buffer| {
                for buffer in [&x, &y, &y] {
                    let mut encoder = serial(command_buffer);
                    dispatch(&mut encoder, &step, &[buffer]);
                    encoder.end_encoding();
                }
            });
            let mut ends = only(2, 1);
            ends[0] = 1;
            assert_eq!(split, (ends, 3), "{name}: encoders' ends");

            // A render pass whose attachment renders at home owes its barrier to the dispatch
            // after it: its start's barrier, the dispatch's and the segment's end.
            let mut described =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            described.usage = TextureUsage::RENDER_TARGET;
            let target = device.new_texture_for_views(&described).expect("a texture");
            let mut pass = RenderPassDescriptor::default();
            let color = &mut pass.color_attachments[0];
            color.texture = Some(target.clone());
            color.load_action = LoadAction::Clear;
            color.store_action = StoreAction::Store;
            let homes = counters.metrics().pass_home_barriers;
            let split = grown(&|command_buffer| {
                (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                    .end_encoding();
                let mut encoder = serial(command_buffer);
                dispatch(&mut encoder, &step, &[&y]);
                encoder.end_encoding();
            });
            let moved = counters.metrics().pass_home_barriers - homes;
            assert_eq!(moved, 0, "{name}: the pass moves nothing home");
            assert_eq!(split.0, only(3, 1), "{name}: a render pass's end");

            // An indirect dispatch over another buffer after a write of neither it nor the
            // arguments, and one whose arguments a dispatch before the last barrier wrote, which
            // reached the direct dispatch that reads them alone.
            let indirect = |encoder: &mut ComputeCommandEncoder, args: &Buffer| {
                encoder.set_compute_pipeline_state(&step).expect("a state");
                encoder.set_buffer(Some(&y), 0, 0).expect("a buffer");
                (encoder.dispatch_threadgroups_with_indirect_buffer(args, 0, [16, 1, 1]))
                    .expect("an indirect dispatch");
            };
            let split = grown(&|command_buffer| {
                let mut encoder = serial(command_buffer);
                dispatch(&mut encoder, &step, &[&x]);
                indirect(&mut encoder, &args);
                encoder.end_encoding();
            });
            assert_eq!(split, (only(9, 0), 1), "{name}: an indirect dispatch");
            write_words(&c, |_| 0);
            let split = grown(&|command_buffer| {
                let mut encoder = serial(command_buffer);
                dispatch(&mut encoder, &step, &[&c]);
                dispatch(&mut encoder, &add, &[&c, &d, &o]);
                indirect(&mut encoder, &c);
                encoder.end_encoding();
            });
            let mut written = only(0, 1);
            written[4] = 1;
            assert_eq!(split, (written, 3), "{name}: indirect arguments written");

            // A read outside every resource after a write of another buffer.
            let split = grown(&|command_buffer| {
                let mut encoder = serial(command_buffer);
                dispatch(&mut encoder, &step, &[&x]);
                dispatch(&mut encoder, &wild, &[&y]);
                encoder.end_encoding();
            });
            assert_eq!(
                split,
                (only(5, 1), 2),
                "{name}: a read outside every resource"
            );

            // A memory barrier in a concurrent encoder, before a dispatch of another buffer.
            let split = grown(&|command_buffer| {
                let mut encoder = (command_buffer
                    .compute_command_encoder(DispatchType::Concurrent))
                .expect("an encoder");
                dispatch(&mut encoder, &step, &[&x]);
                encoder.memory_barrier();
                dispatch(&mut encoder, &step, &[&y]);
                encoder.end_encoding();
            });
            assert_eq!(split, (only(8, 1), 2), "{name}: a memory barrier");
            drop((target, add, step, wild));
        });
    }

    /// A dispatch that writes through an address outside its resources owes a barrier to the
    /// dispatch after it in a serial encoder, recorded between the two: here the next dispatch
    /// reads and writes the buffer the first wrote, so that barrier counts as its dependency on
    /// the write (`Metrics::dispatch_after_write_barriers`), the segment's end the only other.
    /// Recorded before the writing dispatch instead, it would count among the unbound ones and
    /// leave the second dispatch after the write with no barrier. Lavapipe runs dispatches one
    /// after another, so the values cannot show the order; the count by source does.
    #[test]
    fn every_device_records_an_unbound_write_s_barrier_after_it() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let step = step(&device);
            let fields = vec![region(), address(0, Place::Push(32))];
            let mut wild = interface(vec![(0, Access::ReadWrite)], fields, 40);
            wild.writes_unbound = true;
            let wild = (ComputePipelineState::for_test(&device, &kernels::STEP, wild))
                .expect("the step kernel, writing outside its resources");
            let queue = device.new_command_queue(4).expect("a queue");
            let x = arena.buffer();
            write_words(&x, |index| index);
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            dispatch(&mut encoder, &wild, &[&x]);
            dispatch(&mut encoder, &step, &[&x]);
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            let split = sources(&after, &before);
            assert_eq!(
                split,
                only(0, 1),
                "{name}: the barrier between the unbound write and the dispatch after it"
            );
            let barriers = after.barriers - before.barriers;
            assert_eq!(barriers, 2, "{name}: that barrier and the segment's end");
            let twice: Vec<u32> = (0..WORDS as u32).map(|x| (x * 2 + 1) * 2 + 1).collect();
            assert_eq!(words(&x), twice, "{name}: both steps");
        });
    }

    /// A dispatch that writes a resource after a dispatch that read through an address outside
    /// its resources takes a barrier in a serial encoder: the read may have been of the resource
    /// the write reaches, and Metal runs a serial encoder's dispatches in their order, so the read
    /// sees the bytes from before the write. Here the second dispatch writes a buffer the first
    /// did not bind, so that barrier counts among the unbound ones, the segment's end the only
    /// other. Lavapipe runs dispatches one after another, so the values cannot show the order;
    /// the count by source does.
    #[test]
    fn every_device_orders_a_write_after_an_unbound_read() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let step = step(&device);
            let wild = step_reading_unbound(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let [x, y] = std::array::from_fn(|_| arena.buffer());
            for buffer in [&x, &y] {
                write_words(buffer, |index| index);
            }
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            dispatch(&mut encoder, &wild, &[&y]);
            dispatch(&mut encoder, &step, &[&x]);
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            let split = sources(&after, &before);
            assert_eq!(
                split,
                only(5, 1),
                "{name}: the barrier between the unbound read and the write after it"
            );
            let barriers = after.barriers - before.barriers;
            assert_eq!(barriers, 2, "{name}: that barrier and the segment's end");
            let once: Vec<u32> = (0..WORDS as u32).map(|x| x * 2 + 1).collect();
            assert_eq!(words(&x), once, "{name}: the step of x");
            assert_eq!(words(&y), once, "{name}: the step of y");
        });
    }

    /// A dispatch that writes no resource after a dispatch that read through an address outside
    /// its resources takes no barrier in a serial encoder: the read cannot have been of anything
    /// it writes. Its interface reads its one buffer (the step kernel's words stand in, as for the
    /// unbound reader: the interface alone decides the barrier), so only the segment's end is a
    /// barrier, and no dispatch barrier counts in any source.
    #[test]
    fn every_device_takes_no_barrier_for_a_read_only_dispatch_after_an_unbound_read() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let fields = || vec![region(), address(0, Place::Push(32))];
            let mut wild = interface(vec![(0, Access::ReadWrite)], fields(), 40);
            wild.reads_unbound = true;
            let wild = (ComputePipelineState::for_test(&device, &kernels::STEP, wild))
                .expect("the step kernel, reading outside its resources");
            let reader = interface(vec![(0, Access::Read)], fields(), 40);
            let reader = (ComputePipelineState::for_test(&device, &kernels::STEP, reader))
                .expect("the step kernel, reading its buffer");
            let queue = device.new_command_queue(4).expect("a queue");
            let [x, y] = std::array::from_fn(|_| arena.buffer());
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            dispatch(&mut encoder, &wild, &[&y]);
            dispatch(&mut encoder, &reader, &[&x]);
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            assert_eq!(
                sources(&after, &before),
                [0; 9],
                "{name}: the dispatch barriers between the unbound read and the read after it"
            );
            let barriers = after.barriers - before.barriers;
            assert_eq!(barriers, 1, "{name}: the segment's end alone");
        });
    }

    /// What an encoder's commands count reaches the device's counters once, with its command
    /// buffer: 2,000 dispatches that each read the one before's writes and the encoder's end move
    /// none of them, and what the command buffer adds holds the pass, the 1,999 barriers between
    /// them, the push and the 1,999 pushes held.
    #[test]
    fn every_device_counts_an_encoders_dispatches_once() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let state = step(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let count = 2_000;
            let x = arena.buffer();
            write_words(&x, |index| index);
            let counters = device.counters();
            let counted =
                |m: &crate::Metrics| (m.passes, m.barriers, m.pushes, m.pushes_held, m.ring_writes);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&x), 0, 0).expect("a buffer");
            for _ in 0..count {
                encoder
                    .dispatch_threadgroups([4, 1, 1], [16, 1, 1])
                    .expect("a dispatch");
            }
            let open = counters.metrics();
            assert_eq!(
                counted(&open),
                counted(&before),
                "{name}: passes, barriers, pushes, pushes held and ring writes while it is open"
            );
            encoder.end_encoding();
            assert_eq!(
                counted(&counters.metrics()),
                counted(&before),
                "{name}: the same once it ended"
            );
            let ended = command_buffer.metrics_for_test();
            assert_eq!(
                (
                    ended.passes - before.passes,
                    ended.barriers - before.barriers,
                    ended.pushes - before.pushes,
                    ended.pushes_held - before.pushes_held,
                ),
                (1, count - 1, 1, count - 1),
                "{name}: passes, barriers, pushes and pushes held of the encoder"
            );
            ran(name, &command_buffer);
            let chained = |start: u32| (0..count).fold(start, |x, _| x.wrapping_mul(2) + 1);
            let expected: Vec<u32> = (0..WORDS as u32).map(chained).collect();
            assert_eq!(words(&x), expected, "{name}");
            println!("{name}: 2,000 dispatches counted once");
        });
    }

    /// The lock budget of dispatches (`crate::tests::locks`): a recording of 4,000 dispatches,
    /// each reading the one before's writes, executes no more locked instructions than one of
    /// 2,000.
    #[test]
    #[cfg(m2v_gpu)]
    fn every_gpu_adds_no_locked_instruction_per_dispatch() {
        use crate::tests::locks::Locks;
        let Some(locks) = Locks::open("dispatch") else {
            return;
        };
        locks.each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let state = step(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let x = arena.buffer();
            locks.per_added(name, ("dispatch", "dispatch"), 2_000, |count| {
                dispatched_on(name, &queue, &state, |encoder| {
                    encoder.set_buffer(Some(&x), 0, 0)?;
                    for _ in 0..count {
                        encoder.dispatch_threadgroups([4, 1, 1], [16, 1, 1])?;
                    }
                    Ok(())
                });
            });
        });
    }

    /// Eleven buffer addresses fill the push window after the region and the block's address;
    /// five more go in a block in the parameter ring.
    #[test]
    fn every_device_reads_parameters_past_the_push_window_from_the_ring() {
        each_device(|name, _, device| {
            let mut fields = vec![region()];
            for slot in 0..11 {
                fields.push(address(slot, Place::Push(40 + 8 * slot)));
            }
            for slot in 11..16 {
                fields.push(address(slot, Place::Block(8 * (slot - 11))));
            }
            let mut buffers: Vec<(u32, Access)> =
                (0..15).map(|slot| (slot, Access::Read)).collect();
            buffers.push((15, Access::Write));
            let mut wide = interface(buffers, fields, 128);
            wide.block_len = 48;
            wide.block_address = 32;
            let state = ComputePipelineState::for_test(&device, &kernels::WIDE, wide)
                .expect("the wide kernel");
            let mut arena = Arena::new(&device);
            let inputs: Vec<Buffer> = (0..15).map(|_| arena.buffer()).collect();
            for (k, buffer) in inputs.iter().enumerate() {
                write_words(buffer, |index| index * (k as u32 + 1));
            }
            let out = arena.buffer();
            dispatched(name, &device, &state, |encoder| {
                for (slot, buffer) in inputs.iter().chain([&out]).enumerate() {
                    encoder.set_buffer(Some(buffer), 0, slot as u32)?;
                }
                encoder.dispatch_threads([WORDS as u32, 1, 1], [32, 1, 1])
            });
            // The sum of index * k for k in 1..=15.
            let expected: Vec<u32> = (0..WORDS as u32).map(|index| index * 120).collect();
            assert_eq!(words(&out), expected, "{name}");
        });
    }

    /// A segment's end barrier reaches the host only where the segment wrote Shared memory or
    /// signals an event, and the host reads the bytes once the command buffer completes or it sees
    /// the event. A segment that wrote only Private memory leaves the host out, and a later command
    /// buffer still reads its writes.
    #[test]
    fn every_device_reaches_the_host_only_after_shared_writes_and_signals() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let counters = device.counters();
            let (add, step) = (add(&device), step(&device));
            let queue = device.new_command_queue(4).expect("a queue");
            let block = device
                .take_block(MemoryClass::Private, 1)
                .expect("a Private block");
            let private = device
                .new_buffer(block.id, 0, 256, Some(0))
                .expect("a Private buffer");
            let bytes: Vec<u8> = (0..WORDS as u32)
                .flat_map(|index| (100 + index).to_le_bytes())
                .collect();
            let encode_step = |command_buffer: &CommandBuffer, buffer: &Buffer| {
                let mut encoder = command_buffer
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&step).expect("a state");
                encoder.set_buffer(Some(buffer), 0, 0).expect("a buffer");
                encoder
                    .dispatch_threadgroups([4, 1, 1], [16, 1, 1])
                    .expect("a dispatch");
                encoder.end_encoding();
            };
            // `o = private + 100 + index`, into Shared memory.
            let encode_add = |command_buffer: &CommandBuffer, o: &Buffer| {
                let mut encoder = command_buffer
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&add).expect("a state");
                encoder.set_buffer(Some(&private), 0, 0).expect("a buffer");
                encoder.set_bytes(&bytes, 1).expect("bytes");
                encoder.set_buffer(Some(o), 0, 2).expect("a buffer");
                encoder
                    .dispatch_threads([WORDS as u32, 1, 1], [16, 1, 1])
                    .expect("a dispatch");
                encoder.end_encoding();
            };

            // Private only: the end barrier leaves the host out.
            let before = counters.host_reaches();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode_step(&command_buffer, &private);
            ran(name, &command_buffer);
            assert_eq!(counters.host_reaches(), before, "{name}: Private only");

            // A later command buffer adds the Private words into Shared memory: the host reads
            // them once it completes.
            let o = arena.buffer();
            let before = counters.host_reaches();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode_add(&command_buffer, &o);
            ran(name, &command_buffer);
            assert_eq!(counters.host_reaches(), before + 1, "{name}: Shared write");
            let expected: Vec<u32> = (0..WORDS as u32).map(|index| 101 + index).collect();
            assert_eq!(words(&o), expected, "{name}: after Private only");

            // A Private write before a signal reaches the host; the add after it reads 3.
            let signaled = shared_event(&device);
            let o = arena.buffer();
            let before = counters.host_reaches();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode_step(&command_buffer, &private);
            command_buffer
                .encode_signal_event(signaled.as_event(), 1)
                .expect("a signal");
            encode_add(&command_buffer, &o);
            ran(name, &command_buffer);
            assert!(
                signaled
                    .wait_until_signaled_value(1, PATIENCE)
                    .expect("a wait outside a scheduled handler"),
                "{name}"
            );
            assert_eq!(counters.host_reaches(), before + 2, "{name}: signal");
            let expected: Vec<u32> = (0..WORDS as u32).map(|index| 103 + index).collect();
            assert_eq!(words(&o), expected, "{name}: after a signal");

            // A Shared write before a signal: the host reads it once it sees the event, while the
            // command buffer waits on the host behind it.
            let x = arena.buffer();
            write_words(&x, |index| index);
            let (signaled, release) = (shared_event(&device), shared_event(&device));
            let before = counters.host_reaches();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            encode_step(&command_buffer, &x);
            command_buffer
                .encode_signal_event(signaled.as_event(), 1)
                .expect("a signal");
            command_buffer
                .encode_wait_for_event(release.as_event(), 1)
                .expect("a wait");
            command_buffer.commit().expect("a commit");
            assert!(
                signaled
                    .wait_until_signaled_value(1, PATIENCE)
                    .expect("a wait outside a scheduled handler"),
                "{name}"
            );
            let expected: Vec<u32> = (0..WORDS as u32).map(|index| 2 * index + 1).collect();
            assert_eq!(words(&x), expected, "{name}: at the signal");
            release.set_signaled_value(1);
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(
                counters.host_reaches(),
                before + 1,
                "{name}: Shared write and signal"
            );
        });
    }

    /// Vulkan reads indirect arguments only at a multiple of 4 of the `VkBuffer`, which spans
    /// the block's allocation: in a buffer the consumer placed 2 bytes into its block, arguments
    /// at offsets Metal takes are refused (`Refusal::ArgumentPlace`, at their byte of the
    /// allocation), and arguments in a buffer placed at byte 4100, a multiple of 4 no Metal buffer
    /// starts at, are read where they lie.
    #[test]
    fn every_device_reads_indirect_arguments_only_at_a_multiple_of_4_of_their_block() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b, o) = (arena.buffer(), arena.buffer(), arena.buffer());
            write_words(&a, |index| index);
            write_words(&b, |index| 1000 * index);
            let block = (device.take_block(MemoryClass::Shared, 8192)).expect("a Shared block");
            let placed = |at| (device.new_buffer(block.id, at, 256, Some(0))).expect("a buffer");
            let (off, on) = (placed(2), placed(4100));
            write_words(&on, |index| match index {
                4 => 4,
                5 | 6 => 1,
                _ => 0,
            });
            let state = add(&device);
            dispatched(name, &device, &state, |encoder| {
                for (slot, buffer) in [&a, &b, &o].into_iter().enumerate() {
                    encoder.set_buffer(Some(buffer), 0, slot as u32)?;
                }
                for offset in [0, 16] {
                    match encoder.dispatch_threadgroups_with_indirect_buffer(
                        &off,
                        offset,
                        [16, 1, 1],
                    ) {
                        Err(Error::Refused(Refusal::ArgumentPlace { place, alignment })) => {
                            assert_eq!(
                                (place, alignment),
                                (block.offset + 2 + offset, 4),
                                "{name}: at {offset}"
                            );
                        }
                        other => panic!("{name}: arguments at {offset}: {other:?}"),
                    }
                }
                encoder.dispatch_threadgroups_with_indirect_buffer(&on, 16, [16, 1, 1])
            });
            let expected: Vec<u32> = (0..WORDS as u32).map(|index| 1001 * index).collect();
            assert_eq!(words(&o), expected, "{name}");
        });
    }

    /// An indirect dispatch's offset that is not a multiple of 4 is Metal's documented refusal,
    /// `Refusal::IndirectOffset`, which is checked first: at 2, and at 246, whose 12 bytes would
    /// also run past the 256-byte buffer's end. Arguments at a multiple of 4 that run past the end
    /// are the runtime's own refusal, `Refusal::IndirectArgumentsPastEnd`: at 248, and at an
    /// offset whose end overflows. The arguments in the buffer's last 12 bytes, at 244, dispatch.
    #[test]
    fn every_device_refuses_an_indirect_dispatch_off_4_or_past_the_buffer_s_end() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b, o, arguments) = (
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
            );
            write_words(&a, |index| index);
            write_words(&b, |index| 1000 * index);
            write_words(&arguments, |index| match index {
                61 => 4,
                62 | 63 => 1,
                _ => 0,
            });
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            for (slot, buffer) in [&a, &b, &o].into_iter().enumerate() {
                encoder
                    .set_buffer(Some(buffer), 0, slot as u32)
                    .expect("a buffer");
            }
            let mut refused = |offset: u64| {
                let result = encoder.dispatch_threadgroups_with_indirect_buffer(
                    &arguments,
                    offset,
                    [16, 1, 1],
                );
                match result {
                    Err(Error::Refused(refusal)) => (refusal, refusal.basis()),
                    other => panic!("{name}: arguments at {offset}: {other:?}"),
                }
            };
            let length = 256;
            for offset in [2, 246] {
                let off_4 = Refusal::IndirectOffset { offset, length };
                let want = (off_4, RefusalBasis::MetalDocumented);
                assert_eq!(refused(offset), want, "{name}: at {offset}");
            }
            for offset in [248, u64::MAX - 3] {
                let needed = 12;
                let past = Refusal::IndirectArgumentsPastEnd {
                    offset,
                    length,
                    needed,
                };
                assert_eq!(
                    refused(offset),
                    (past, RefusalBasis::Ours),
                    "{name}: at {offset}"
                );
            }
            encoder
                .dispatch_threadgroups_with_indirect_buffer(&arguments, 244, [16, 1, 1])
                .expect("an indirect dispatch of the buffer's last 12 bytes");
            encoder.end_encoding();
            ran(name, &command_buffer);
            let expected: Vec<u32> = (0..WORDS as u32).map(|index| 1001 * index).collect();
            assert_eq!(words(&o), expected, "{name}");
            println!(
                "{name}: indirect dispatches off 4 and past the end refused; the last 12 bytes ran"
            );
        });
    }

    /// A dispatch of a kernel that writes no memory (`Interface::has_effects` false, from the
    /// translator's `PipelineInterface::writes_memory`) records nothing: given the step kernel's
    /// words under such an interface, a direct and an indirect dispatch leave its buffer as it was,
    /// a third with no buffer bound owes no bind, and each is counted.
    #[test]
    fn every_device_records_nothing_for_a_dispatch_of_a_kernel_without_effects() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (x, arguments) = (arena.buffer(), arena.buffer());
            write_words(&x, |index| index);
            write_words(&arguments, |index| match index {
                0..=2 => 1,
                _ => 0,
            });
            let state = quiet_step(&device);
            let before = device.counters().metrics().dispatches_without_effects;
            dispatched(name, &device, &state, |encoder| {
                encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])?;
                encoder.set_buffer(Some(&x), 0, 0)?;
                encoder.dispatch_threadgroups([4, 1, 1], [16, 1, 1])?;
                encoder.dispatch_threadgroups_with_indirect_buffer(&arguments, 0, [16, 1, 1])
            });
            let expected: Vec<u32> = (0..WORDS as u32).collect();
            assert_eq!(words(&x), expected, "{name}: the words");
            assert_eq!(
                device.counters().metrics().dispatches_without_effects - before,
                3,
                "{name}: the dispatches counted"
            );
        });
    }

    /// An indirect dispatch after a write that no barrier since has ordered before indirect
    /// argument reads gets a barrier that does: a dispatch writes the arguments, a direct
    /// dispatch that reads them follows (its barrier reaches shader accesses alone), and the
    /// indirect dispatch, which conflicts with neither, reads them.
    #[test]
    fn every_device_orders_an_indirect_dispatch_after_the_write_of_its_arguments() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let (a, b, arguments, c, o) = (
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
                arena.buffer(),
            );
            write_words(&a, |index| if index == 4 { 3 } else { index * 10 });
            write_words(&b, |index| match index {
                4..=6 => 1,
                _ => 0,
            });
            for buffer in [&arguments, &c, &o] {
                write_words(buffer, |_| 0);
            }
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let before = device.counters().metrics();
            dispatched_on(name, &queue, &state, |encoder| {
                let bind = |encoder: &mut ComputeCommandEncoder, buffers: [&Buffer; 3]| {
                    for (slot, buffer) in buffers.into_iter().enumerate() {
                        encoder
                            .set_buffer(Some(buffer), 0, slot as u32)
                            .expect("a buffer");
                    }
                };
                // The arguments, a + b: (4, 1, 1) threadgroups at words 4 to 6.
                bind(encoder, [&a, &b, &arguments]);
                encoder.dispatch_threadgroups([4, 1, 1], [16, 1, 1])?;
                // A direct dispatch that reads them, after a barrier for shader accesses alone.
                bind(encoder, [&arguments, &b, &c]);
                encoder.dispatch_threadgroups([4, 1, 1], [16, 1, 1])?;
                // The indirect dispatch: a barrier that reaches its argument read.
                bind(encoder, [&a, &b, &o]);
                encoder.dispatch_threadgroups_with_indirect_buffer(&arguments, 16, [16, 1, 1])
            });
            let after = device.counters().metrics();
            // The direct dispatch's, the indirect dispatch's, and the segment's end.
            assert_eq!(after.barriers - before.barriers, 3, "{name}");
            let sum = |index: u32| {
                if index == 4 {
                    4
                } else {
                    index * 10 + u32::from((4..=6).contains(&index))
                }
            };
            let expected: Vec<u32> = (0..WORDS as u32).map(sum).collect();
            assert_eq!(words(&o), expected, "{name}");
        });
    }

    /// An encoder's indirect dispatches past [`INDIRECT_DISPATCHES`] go on in a second Vulkan
    /// command buffer, and past twice as many in a third, alone and behind a direct dispatch: each
    /// dispatch adds to what the one before it wrote, over the seam too, with the state and the
    /// buffers the encoder set before it. A command buffer of several Vulkan ones has GPU times. The
    /// last counts end the process on Intel's driver for Windows in one Vulkan command buffer.
    #[test]
    fn every_device_goes_on_in_another_command_buffer_past_its_most_indirect_dispatches() {
        const MOST: u32 = INDIRECT_DISPATCHES;
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let [each, x, y, arguments] = std::array::from_fn(|_| arena.buffer());
            write_words(&each, |index| index + 1);
            write_words(&arguments, |index| if index == 0 { 4 } else { 1 });
            let state = add(&device);
            let queue = device.new_command_queue(1).expect("a queue");
            let counts = [(MOST - 1, 1), (MOST, 1), (MOST + 1, 2), (2 * MOST + 1, 3)];
            let alone = counts.into_iter().chain([(3_000, 3_000u32.div_ceil(MOST))]);
            let cases = (alone.map(|of| (0, of))).chain(counts.map(|of| (1, of)));
            for (direct, (indirect, buffers)) in cases {
                let what = format!("{name}: {indirect} indirect dispatches behind {direct}");
                for sum in [&x, &y] {
                    write_words(sum, |_| 0);
                }
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                (encoder.set_compute_pipeline_state(&state)).expect("the state");
                (encoder.set_buffer(Some(&each), 0, 1)).expect("a buffer");
                let mut sums = [&x, &y];
                for at in 0..direct + indirect {
                    (encoder.set_buffer(Some(sums[0]), 0, 0)).expect("a buffer");
                    (encoder.set_buffer(Some(sums[1]), 0, 2)).expect("a buffer");
                    match at < direct {
                        true => encoder.dispatch_threadgroups([4, 1, 1], [16, 1, 1]),
                        false => encoder.dispatch_threadgroups_with_indirect_buffer(
                            &arguments,
                            0,
                            [16, 1, 1],
                        ),
                    }
                    .expect("a dispatch");
                    sums.swap(0, 1);
                }
                encoder.end_encoding();
                let held = command_buffer.vulkan_command_buffers_for_test();
                assert_eq!(held, buffers as usize, "{what}: the Vulkan command buffers");
                ran(name, &command_buffer);
                let sum: Vec<u32> = (1..=WORDS as u32)
                    .map(|each| each * (direct + indirect))
                    .collect();
                assert_eq!(words(sums[0]), sum, "{what}");
                let times = [
                    command_buffer.gpu_start_time(),
                    command_buffer.gpu_end_time(),
                ];
                assert!(times[0] <= times[1], "{what}: {times:?}");
            }
            println!("{name}: 3,000 indirect dispatches in an encoder");
        });
    }

    /// Indirect dispatches that write buffers of their own order none of each other: a dispatch
    /// writes the arguments of four, a memory barrier follows in the concurrent encoder, and the
    /// four, whose arguments nothing writes since, record the one barrier it asked for.
    #[test]
    fn every_device_orders_no_indirect_dispatch_after_one_that_wrote_no_arguments() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let [a, b, arguments, o0, o1, o2, o3] = std::array::from_fn(|_| arena.buffer());
            write_words(&a, |index| index);
            // The sums are 4, 1 and 1 at each of the four's arguments, 12 bytes from word 16 on.
            let at = |index: u32| index.wrapping_sub(16);
            let argument = |index: u32| if at(index) % 3 == 0 { 4u32 } else { 1 };
            write_words(&b, |index| match at(index) < 12 {
                true => argument(index).wrapping_sub(index),
                false => 1,
            });
            for buffer in [&arguments, &o0, &o1, &o2, &o3] {
                write_words(buffer, |_| 0);
            }
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Concurrent))
                .expect("an encoder");
            dispatch(&mut encoder, &state, &[&a, &b, &arguments]);
            encoder.memory_barrier();
            for (set, o) in (0..).zip([&o0, &o1, &o2, &o3]) {
                encoder.set_buffer(Some(o), 0, 2).expect("a buffer");
                (encoder.dispatch_threadgroups_with_indirect_buffer(
                    &arguments,
                    64 + 12 * set,
                    [16, 1, 1],
                ))
                .expect("an indirect dispatch");
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            let sum = |index: u32| match at(index) < 12 {
                true => argument(index),
                false => index + 1,
            };
            let expected: Vec<u32> = (0..WORDS as u32).map(sum).collect();
            for buffer in [&arguments, &o0, &o1, &o2, &o3] {
                assert_eq!(words(buffer), expected, "{name}");
            }
            // The first's, which reads the arguments written.
            assert_eq!(sources(&after, &before), only(0, 1), "{name}: the barriers");
        });
    }

    /// What a program states between a dispatch and the next.
    #[derive(Clone, Copy)]
    enum Then {
        Nothing,
        MemoryBarrier,
        EncoderEnd,
    }

    /// An indirect dispatch whose arguments no dispatch names as written waits for them all the
    /// same, in a serial encoder whose barrier since the write reached a direct dispatch alone:
    /// where a kernel wrote them through an address outside its slots, and where a kernel wrote
    /// another buffer of their heap, which Metal tracks as one with them; and where the write went
    /// through another buffer over the arguments' own bytes, and the program's memory barrier, or
    /// the end of the encoder that wrote them, is paid by the direct dispatch.
    #[test]
    fn every_device_orders_an_indirect_dispatch_after_a_write_that_names_no_arguments() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let [a, b, c, o, unheaped] = std::array::from_fn(|_| arena.buffer());
            let block = (device.take_block(MemoryClass::Shared, 1 << 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: 1 << 16,
            };
            let [heaped, beside] = [0, 1 << 15].map(|offset| {
                (device.new_heap_buffer(heap, offset, 256))
                    .unwrap_or_else(|error| panic!("{name}: at {offset}: {error}"))
            });
            // The sums' words 4 to 6 are the arguments (4, 1, 1).
            write_words(&a, |index| if index == 4 { 3 } else { 0 });
            write_words(&b, |index| u32::from((4..=6).contains(&index)));
            let sum: Vec<u32> = (0..WORDS as u32)
                .map(|index| match index {
                    4 => 4,
                    5 | 6 => 1,
                    _ => 0,
                })
                .collect();
            let state = add(&device);
            // It reads two slots and writes at the address of a third it does not name.
            let unnamed = add_with(&device, |interface| {
                interface.buffers.pop();
                interface.writes_unbound = true;
            });
            let queue = device.new_command_queue(4).expect("a queue");
            // `writer` writes `into`, a direct dispatch reads `read`, and an indirect one follows
            // whose arguments are `arguments`' words 4 to 6; `cause` counts the direct one's
            // barrier.
            let check = |what: &str,
                         (writer, into): (&ComputePipelineState, &Buffer),
                         read: &Buffer,
                         arguments: &Buffer,
                         (after_write, cause): (Then, usize)| {
                for buffer in [&c, &o] {
                    write_words(buffer, |_| 0);
                }
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let kind = match after_write {
                    Then::MemoryBarrier => DispatchType::Concurrent,
                    _ => DispatchType::Serial,
                };
                let begin =
                    |kind| (command_buffer.compute_command_encoder(kind)).expect("an encoder");
                let mut encoder = begin(kind);
                dispatch(&mut encoder, writer, &[&a, &b, into]);
                match after_write {
                    Then::Nothing => {}
                    Then::MemoryBarrier => encoder.memory_barrier(),
                    Then::EncoderEnd => {
                        encoder.end_encoding();
                        encoder = begin(kind);
                    }
                }
                dispatch(&mut encoder, &state, &[read, &b, &c]);
                encoder.set_buffer(Some(&a), 0, 0).expect("a buffer");
                encoder.set_buffer(Some(&o), 0, 2).expect("a buffer");
                (encoder.dispatch_threadgroups_with_indirect_buffer(arguments, 16, [16, 1, 1]))
                    .expect("an indirect dispatch");
                encoder.end_encoding();
                ran(name, &command_buffer);
                let after = device.counters().metrics();
                assert_eq!(words(&o), sum, "{name}: {what}");
                let mut split = only(cause, 1);
                split[4] = 1;
                assert_eq!(sources(&after, &before), split, "{name}: {what}");
            };
            write_words(&unheaped, |_| 0);
            check(
                "an unnamed write",
                (&unnamed, &unheaped),
                &a,
                &unheaped,
                (Then::Nothing, 5),
            );
            // The heap's arguments, as the host writes them, and a write of the buffer beside.
            write_words(&heaped, |index| sum[index as usize]);
            write_words(&beside, |_| 0);
            check(
                "a write of the heap",
                (&state, &beside),
                &beside,
                &heaped,
                (Then::Nothing, 7),
            );
            // Two buffers over the same bytes, each a resource of its own.
            let [written, read] = [(); 2].map(|()| {
                (device.new_buffer(block.id, 1 << 14, 256, None))
                    .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
            });
            for (what, then) in [
                (
                    "another buffer's write, a memory barrier",
                    (Then::MemoryBarrier, 8),
                ),
                (
                    "another buffer's write, its encoder's end",
                    (Then::EncoderEnd, 2),
                ),
            ] {
                write_words(&written, |_| 0);
                check(what, (&state, &written), &a, &read, then);
            }
            drop((heaped, beside, written, read));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// In a serial encoder a dispatch waits for what an earlier one did to its bytes through
    /// another buffer over them, whichever of the two was made first, bound or declared; and two
    /// buffers that share no byte wait for nothing, though a third covers both. The same where one
    /// of the two lies in a heap, and where both dispatches read a heap's buffer beside them.
    #[test]
    fn every_device_orders_dispatches_through_two_buffers_over_the_same_bytes() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let [a, b, c, o] = std::array::from_fn(|_| arena.buffer());
            let [block, heaps] = [(); 2].map(|()| {
                (device.take_block(MemoryClass::Shared, 1 << 16))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            // Three heaps, a buffer of each, and one in no heap over the bytes of two of those.
            let [beside, early, late] = [0, 4096, 8192].map(|offset| {
                let heap = HeapRange {
                    block: heaps.id,
                    offset,
                    len: 4096,
                };
                (device.new_heap_buffer(heap, 0, 256))
                    .unwrap_or_else(|error| panic!("{name}: a heap's buffer: {error}"))
            });
            let [over_early, over_late] = [4096, 8192].map(|offset| {
                (device.new_buffer(heaps.id, offset, 256, None))
                    .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
            });
            let [whole, left, right, twin] =
                [(0, 1 << 16), (0, 256), (4096, 256), (0, 256)].map(|(offset, length)| {
                    (device.new_buffer(block.id, offset, length, None))
                        .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
                });
            write_words(&a, |index| index);
            for sevens in [&b, &beside] {
                write_words(sevens, |_| 7);
            }
            // The buffer of sevens that every dispatch adds.
            let added = std::cell::Cell::new(&b);
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            // What two dispatches of one serial encoder read and write, the first with `declared`
            // declared written; the barriers after a write and those of a write after a read; and
            // the buffer that shows the order, with the times its words hold `b`'s added.
            let check = |what: &str,
                         declared: Option<&Buffer>,
                         [first, second]: [(&Buffer, &Buffer); 2],
                         barriers: [u64; 2],
                         (shown, times): (&Buffer, u32)| {
                for buffer in [&left, &right, &early, &late, &c, &o] {
                    write_words(buffer, |index| index);
                }
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                if let Some(buffer) = declared {
                    (encoder.use_resource(Resource::Buffer(buffer), ResourceUsage::WRITE))
                        .expect("a declaration");
                }
                for (read, written) in [first, second] {
                    dispatch(&mut encoder, &state, &[read, added.get(), written]);
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let after = device.counters().metrics();
                let mut split = only(0, barriers[0]);
                split[1] = barriers[1];
                assert_eq!(sources(&after, &before), split, "{name}: {what}");
                let sum: Vec<u32> = (0..WORDS as u32).map(|index| index + 7 * times).collect();
                assert_eq!(words(shown), sum, "{name}: {what}");
            };
            let pairs = [
                (
                    "the covering buffer's write, a later one's read",
                    &whole,
                    &left,
                ),
                (
                    "a later buffer's write, the covering one's read",
                    &left,
                    &whole,
                ),
                ("a buffer's write, its twin's read", &left, &twin),
                ("the twin's write, the buffer's read", &twin, &left),
                (
                    "a heap's buffer's write, a later one's read",
                    &early,
                    &over_early,
                ),
                (
                    "a later buffer's write, the heap's one's read",
                    &over_early,
                    &early,
                ),
                (
                    "a buffer's write, a heap's later one's read",
                    &over_late,
                    &late,
                ),
                (
                    "a heap's later buffer's write, the one's read",
                    &late,
                    &over_late,
                ),
            ];
            let twice = [&b, &beside].map(|sevens| pairs.map(|pair| (sevens, pair)));
            for (sevens, (what, written, read)) in twice.into_iter().flatten() {
                added.set(sevens);
                let both = [(&a, written), (read, &o)];
                check(what, None, both, [1, 0], (&o, 2));
                let after_read = [(read, &o), (&c, written)];
                check(what, None, after_read, [0, 1], (&o, 1));
            }
            added.set(&b);
            for (what, declared, read) in [
                (
                    "a declared write of a buffer, its twin's read",
                    &left,
                    &twin,
                ),
                (
                    "a declared write of the twin, the buffer's read",
                    &twin,
                    &left,
                ),
            ] {
                let both = [(&a, &c), (read, &o)];
                check(what, Some(declared), both, [1, 0], (&o, 1));
            }
            let apart = [(&a, &left), (&right, &o)];
            check("two that share no byte", None, apart, [0, 0], (&o, 1));
            drop((whole, left, right, twin));
            drop((beside, early, late, over_early, over_late));
            for block in [block, heaps] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// A dispatch waits for what was done to its bytes through a buffer that no dispatch had used
    /// when its own was first used, bound or declared: of two buffers over the same bytes the
    /// first used is used again after the other. And so do the dispatches of two command buffers
    /// recorded on two threads at once, each of which uses the two in another order: each finds its
    /// own dependencies, whichever thread used which buffer first, and whichever commits second
    /// reads what the other wrote.
    #[test]
    fn every_device_orders_a_dispatch_after_one_through_a_buffer_used_later() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let [a, b, c, o, p, q] = std::array::from_fn(|_| arena.buffer());
            let block = (device.take_block(MemoryClass::Shared, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Two buffers over the same bytes that no dispatch used yet.
            let pair = || -> [Buffer; 2] {
                std::array::from_fn(|_| {
                    (device.new_buffer(block.id, 0, 256, None))
                        .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
                })
            };
            write_words(&a, |index| index);
            write_words(&b, |_| 7);
            write_words(&c, |index| 1000 + index);
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let begin = || {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                (command_buffer, encoder)
            };
            let sum = |of: u32, times: u32| -> Vec<u32> {
                (0..WORDS as u32)
                    .map(|index| of + index + 7 * times)
                    .collect()
            };
            // The barriers after a write and after a read alone since `before`.
            let since = |before: &crate::Metrics| {
                let found = sources(&device.counters().metrics(), before);
                assert_eq!(found[2..], [0; 7], "{name}: barriers of other causes");
                [found[0], found[1]]
            };

            let [first, second] = pair();
            let before = device.counters().metrics();
            let (command_buffer, mut encoder) = begin();
            dispatch(&mut encoder, &state, &[&a, &b, &first]);
            dispatch(&mut encoder, &state, &[&c, &b, &second]);
            dispatch(&mut encoder, &state, &[&first, &b, &o]);
            encoder.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(since(&before), [2, 0], "{name}: bound");
            assert_eq!(words(&o), sum(1000, 2), "{name}: bound");
            drop((first, second));

            // Each dispatch reads the declared one: the second waits for the first's read, the
            // third for the second's write.
            let [first, second] = pair();
            let before = device.counters().metrics();
            let (command_buffer, mut encoder) = begin();
            (encoder.use_resource(Resource::Buffer(&first), ResourceUsage::READ))
                .expect("a declaration");
            dispatch(&mut encoder, &state, &[&a, &b, &p]);
            dispatch(&mut encoder, &state, &[&c, &b, &second]);
            dispatch(&mut encoder, &state, &[&a, &b, &q]);
            encoder.end_encoding();
            ran(name, &command_buffer);
            assert_eq!(since(&before), [1, 1], "{name}: declared");
            drop((first, second));

            for round in 0..32 {
                let [first, second] = pair();
                write_words(&first, |index| index);
                let before = device.counters().metrics();
                let together = std::sync::Barrier::new(2);
                let record = |dispatches: &[[&Buffer; 2]]| {
                    let (command_buffer, mut encoder) = begin();
                    together.wait();
                    for &[read, written] in dispatches {
                        dispatch(&mut encoder, &state, &[read, &b, written]);
                    }
                    encoder.end_encoding();
                    command_buffer
                };
                let [writes, reads] = std::thread::scope(|scope| {
                    let writes = scope.spawn(|| record(&[[&a, &first], [&second, &o]]));
                    let reads =
                        scope.spawn(|| record(&[[&second, &p], [&c, &second], [&first, &q]]));
                    [writes, reads].map(|thread| thread.join().expect("a recording"))
                });
                // Either commits first, the other without a wait between.
                let writes_first = round % 2 == 0;
                let [one, other] = match writes_first {
                    true => [&writes, &reads],
                    false => [&reads, &writes],
                };
                one.commit()
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                ran(name, other);
                assert_eq!(since(&before), [2, 1], "{name}: round {round}");
                let what = format!("{name}: round {round}, the writer first: {writes_first}");
                assert_eq!(words(&o), sum(0, 2), "{what}");
                assert_eq!(words(&p), sum(0, 1 + u32::from(writes_first)), "{what}");
                assert_eq!(words(&q), sum(1000, 2), "{what}");
            }
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A declared buffer's older one is found however many resources were declared before it: after
    /// twenty others, two buffers over the bytes of one a dispatch used before are declared read,
    /// each twice, and the dispatch after one that writes the older waits for it.
    #[test]
    fn every_device_orders_a_dispatch_after_a_write_under_a_buffer_declared_past_many() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let [a, b, o] = std::array::from_fn(|_| arena.buffer());
            let block = (device.take_block(MemoryClass::Shared, 1 << 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = |offset| {
                (device.new_buffer(block.id, offset, 256, None))
                    .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
            };
            let [old, near, nearer] = [(); 3].map(|()| buffer(0));
            let others: Vec<Buffer> = (1..=20).map(|at| buffer(at * 256)).collect();
            write_words(&a, |index| index);
            write_words(&b, |_| 7);
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let serial = |command_buffer: &crate::CommandBuffer| {
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder")
            };
            let first = queue.command_buffer().expect("a command buffer");
            let mut encoder = serial(&first);
            dispatch(&mut encoder, &state, &[&a, &b, &old]);
            encoder.end_encoding();
            ran(name, &first);
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = serial(&command_buffer);
            for buffer in others.iter().chain([&near, &nearer, &near, &nearer]) {
                (encoder.use_resource(Resource::Buffer(buffer), ResourceUsage::READ))
                    .expect("a declaration");
            }
            dispatch(&mut encoder, &state, &[&a, &b, &old]);
            dispatch(&mut encoder, &state, &[&a, &b, &o]);
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            assert_eq!(sources(&after, &before), only(0, 1), "{name}: the barriers");
            drop((old, near, nearer, others));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// What Metal refuses in an encoder, and the limits the device sets.
    #[test]
    fn every_device_refuses_what_metal_refuses_in_an_encoder() {
        each_device(|name, _, device| {
            let mut arena = Arena::new(&device);
            let buffer = arena.buffer();
            let state = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            let refused = |result: Result<(), Error>| match result {
                Err(Error::Refused(refusal)) => refusal,
                other => panic!("{name}: {other:?}"),
            };
            assert_eq!(
                refused(encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1])),
                Refusal::NoPipeline
            );
            assert_eq!(
                refused(encoder.set_buffer(Some(&buffer), 0, 1027)),
                Refusal::BufferIndex { index: 1027 }
            );
            assert_eq!(
                refused(encoder.set_buffer_offset(4, 3)),
                Refusal::NoBufferAtIndex { index: 3 }
            );
            encoder.set_compute_pipeline_state(&state).expect("a state");
            assert_eq!(
                refused(encoder.dispatch_threadgroups([1, 1, 1], [0, 1, 1])),
                Refusal::ThreadgroupSize {
                    size: [0, 1, 1],
                    max: 1024
                }
            );
            assert_eq!(
                refused(encoder.dispatch_threadgroups([1, 1, 1], [64, 32, 1])),
                Refusal::ThreadgroupSize {
                    size: [64, 32, 1],
                    max: 1024
                }
            );
            // Within Metal's limit for the kernel and past the state's on this device, the
            // threadgroup is the device's limit, not Metal's refusal.
            let capped = add_capped(&device, 256);
            encoder
                .set_compute_pipeline_state(&capped)
                .expect("a capped state");
            assert!(matches!(
                encoder.dispatch_threadgroups([1, 1, 1], [32, 16, 1]),
                Err(Error::Limit(Limit::ThreadgroupThreads {
                    size: [32, 16, 1],
                    max: 256
                }))
            ));
            encoder.set_compute_pipeline_state(&state).expect("a state");
            // A kernel without a partial-threadgroups variant runs no partial threadgroup.
            assert!(matches!(
                encoder.dispatch_threads([60, 1, 1], [16, 1, 1]),
                Err(Error::Unsupported(Gap::PartialThreadgroups { .. }))
            ));
            // While the encoder is open, the command buffer takes no other call.
            assert!(matches!(
                command_buffer.compute_command_encoder(DispatchType::Serial),
                Err(Error::Refused(Refusal::EncoderOpen))
            ));
            assert_eq!(refused(command_buffer.commit()), Refusal::EncoderOpen);
            // A grid with no threadgroups records nothing.
            encoder
                .dispatch_threadgroups([0, 4, 1], [16, 1, 1])
                .expect("an empty dispatch");
            drop(encoder);
            ran(name, &command_buffer);
        });
    }
}
