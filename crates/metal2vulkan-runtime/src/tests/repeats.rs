//! What a compute encoder keeps from one dispatch for the next (`crate::command`'s `Again`, the
//! hazard sets, the writes over buffers and the descriptors its last dispatch left, and its
//! parameters), under a device cfg on every device of the cfg's kind: random encoder calls,
//! dispatches among them, on three kernels (two textures and four buffers, two buffers, and one
//! buffer read and written, whose push also holds two samplers, a texture, a slot's stride and the
//! stage-in region), with buffers of their own, two of one heap, one Managed and one under a
//! texture in an image of its own, bound at offsets, as bytes and to nothing, textures, samplers,
//! resources declared, memory barriers and stage-in regions, whole and partial grids at
//! threadgroups of several sizes and indirect dispatches, in the form of a Managed buffer the
//! device has and in the two-copy one, and with that texture and its buffer among them and without:
//! in each, some dispatches go by their last one's facts alone
//! (`ComputeCommandEncoder::dispatch_again`). Each sequence runs twice: as an encoder runs it, and
//! with everything the encoder kept forgotten before each dispatch, so that each finds its facts,
//! walks its resources and fills its parameters anew. Both take the same barriers for the same
//! causes and the same copies over buffers, write as many descriptor sets, push as often, hold the
//! same push bytes at each dispatch of the third kernel, count the same blocks as written
//! ([`crate::CommandBuffer::wrote_block`]) and the host as reached at each dispatch, and leave the
//! same words. In an unoptimised build each kept state is also checked where it is used, against
//! the walk or the fill it stands for, in every test that dispatches or draws.
//!
//! `llvm-as` assembles two of the kernels.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::buffer::BufferObject;
    use crate::encoder::DISPATCHED_AGAIN;
    use crate::hazard::Access;
    use crate::pipeline::{Field, FieldValue, Place};
    use crate::tests::command::on_device::{each_device_in_both_forms, ran, Arena};
    use crate::tests::compute::on_device::{interface, slots_kernel, sources};
    use crate::tests::copy_over::on_device::copied;
    use crate::tests::kernels;
    use crate::tests::managed::on_device::new_managed;
    use crate::{
        BlockId, Buffer, ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType,
        FunctionDescriptor, HeapRange, IndexClass, Library, MemoryClass, PixelFormat, Region,
        Resource, ResourceUsage, SamplerDescriptor, SamplerState, StageSource, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    /// The calls of a sequence.
    const CALLS: usize = 400;
    /// The sequences for each kind of encoder.
    const SEEDS: u64 = 24;
    /// The bytes of a buffer the kernels read, write and are compared by.
    const BYTES: usize = 256;

    /// A pseudo-random sequence (xorshift64).
    struct Random(u64);

    impl Random {
        /// The next number below `n`.
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as usize % n
        }
    }

    /// What a sequence binds.
    struct Objects {
        states: [ComputePipelineState; 3],
        buffers: Vec<Buffer>,
        /// The blocks they lie in.
        blocks: Vec<BlockId>,
        textures: Vec<Texture>,
        samplers: [SamplerState; 2],
        arguments: Buffer,
    }

    /// The third kernel: the words of slot 0 stepped, under an interface whose push holds, past the
    /// region and the slot's address, what the encoder changes with no other fact of a dispatch:
    /// samplers, a slot's stride and the stage-in region's address, and a texture.
    fn stepped(device: &Device) -> ComputePipelineState {
        let field = |at, value| Field {
            place: Place::Push(at),
            value,
        };
        let fields = vec![
            field(0, FieldValue::DispatchRegion),
            field(32, FieldValue::BufferAddress { slot: 0, mask: 0 }),
            field(40, FieldValue::SamplerId(0)),
            field(48, FieldValue::SamplerId(1)),
            field(56, FieldValue::TextureId(0)),
            field(64, FieldValue::StageInRegion),
            field(72, FieldValue::StageInStride(0)),
        ];
        let interface = interface(vec![(0, Access::ReadWrite)], fields, 76);
        ComputePipelineState::for_test(device, &kernels::STEP, interface).expect("the step kernel")
    }

    /// What a sequence did: the dispatches' barriers by source, the copies over buffers, the pushes
    /// recorded, the descriptor sets written and those bound again as they were, and the push bytes
    /// of each dispatch of the third kernel, its stage-in region's address in the ring as how many
    /// of them came before it, whether a write of each dispatch or of one before it in its segment
    /// is one the host may read, with which blocks are written by then, and the bytes each buffer
    /// holds at its end.
    #[derive(Debug, PartialEq)]
    struct Did {
        barriers: [u64; 9],
        copies: [u64; 2],
        bound: [u64; 3],
        pushed: Vec<Vec<u8>>,
        written: Vec<(bool, Vec<bool>)>,
        words: Vec<Vec<u8>>,
    }

    fn contents(buffer: &Buffer) -> *mut u8 {
        buffer.contents().expect("a Shared buffer").as_ptr().cast()
    }

    /// The calls of `seed`'s sequence in one encoder of `kind`, all kept forgotten before each
    /// dispatch where `forget`, and how many dispatches found something kept, and how many went by
    /// the last one's facts alone.
    fn sequence(
        name: &str,
        device: &Device,
        objects: &Objects,
        (kind, seed, forget): (DispatchType, u64, bool),
    ) -> (Did, [usize; 2]) {
        for (k, buffer) in objects.buffers.iter().enumerate() {
            for at in 0..BYTES {
                // SAFETY: the buffer is alive, at least `BYTES` long, and no work uses it.
                unsafe { contents(buffer).add(at).write((at * 7 + k * 31) as u8) };
            }
            if buffer.managed() {
                (buffer.did_modify_range(0, BYTES as u64)).expect("a Managed buffer's range");
            }
        }
        let ok = |result: Result<(), crate::Error>| {
            result.unwrap_or_else(|error| panic!("{name}, seed {seed}: {error}"));
        };
        let mut random = Random(0x9e37_79b9_7f4a_7c15 ^ (seed + 1).wrapping_mul(0x2545_f491));
        let queue = device.new_command_queue(4).expect("a queue");
        let before = device.counters().metrics();
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer
            .compute_command_encoder(kind)
            .expect("an encoder");
        ok(encoder.set_compute_pipeline_state(&objects.states[0]));
        let (mut kept, mut state, mut pushed) = (0, 0, Vec::new());
        let again = DISPATCHED_AGAIN.get();
        let mut regions: Vec<[u8; 8]> = Vec::new();
        let mut written = Vec::new();
        // The buffer and offset each slot was last given a stride with.
        let mut strided = [(None, 0); 4];
        for _ in 0..CALLS {
            let buffer = random.below(objects.buffers.len() + 1);
            let buffer = objects.buffers.get(buffer);
            let slot = random.below(4) as u32;
            let offset = 16 * random.below(5) as u64;
            match random.below(28) {
                0 => {
                    state = random.below(3);
                    ok(encoder.set_compute_pipeline_state(&objects.states[state]));
                }
                1 | 2 => ok(encoder.set_buffer(buffer, offset, slot)),
                3 | 24 | 25 => {
                    // Half of them of slot 0, whose stride the third kernel pushes.
                    let slot = slot * random.below(2) as u32;
                    // As often as not the same again, so that the stride alone changes.
                    let last = &mut strided[slot as usize];
                    if random.below(2) == 0 {
                        *last = (buffer, offset);
                    }
                    let stride = random.below(3) as u64;
                    ok(encoder.set_buffer_with_attribute_stride(last.0, last.1, stride, slot));
                }
                // The slot may hold bytes or nothing, which take no offset.
                4 => drop(encoder.set_buffer_offset(offset, slot)),
                // Slot 2, which no kernel writes.
                5 | 26 | 27 => {
                    let bytes = [random.below(256) as u8; 64];
                    ok(encoder.set_bytes(&bytes[..4 + 4 * random.below(16)], 2));
                }
                6 => {
                    let texture = random.below(objects.textures.len() + 1);
                    let texture = objects.textures.get(texture);
                    ok(encoder.set_texture(texture, random.below(2) as u32));
                }
                7 => {
                    let sampler = objects.samplers.get(random.below(3));
                    ok(encoder.set_sampler_state(sampler, random.below(2) as u32));
                }
                8 if random.below(8) == 0 => {
                    let usage = [
                        ResourceUsage::READ,
                        ResourceUsage::WRITE,
                        ResourceUsage::READ | ResourceUsage::WRITE,
                    ][random.below(3)];
                    if let Some(buffer) = buffer {
                        ok(encoder.use_resource(Resource::Buffer(buffer), usage));
                    } else {
                        let texture = &objects.textures[random.below(objects.textures.len())];
                        ok(encoder.use_resource(Resource::Texture(texture), ResourceUsage::READ));
                    }
                }
                9 => encoder.memory_barrier(),
                10 => encoder.set_stage_in_region(Region {
                    origin: [random.below(9) as u32, 0, 0],
                    size: [4, 1, 1],
                }),
                at => {
                    if forget {
                        encoder.forget();
                    }
                    kept += usize::from(encoder.keeps());
                    match at {
                        11 => ok(encoder.dispatch_threadgroups_with_indirect_buffer(
                            &objects.arguments,
                            0,
                            [16, 1, 1],
                        )),
                        // The last state's kernel, made for this test, runs whole grids alone.
                        12 | 13 if state < 2 => {
                            ok(encoder.dispatch_threads([20, 1, 1], [16, 1, 1]))
                        }
                        // One group, and several with the last one partial, of none to 64 threads.
                        14..=19 if state < 2 => {
                            let threads = random.below(9) as u32 * 8;
                            let group = [threads.max(1), 16, 5][random.below(3)];
                            ok(encoder.dispatch_threads([threads, 1, 1], [group, 1, 1]));
                        }
                        _ => ok(encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])),
                    }
                    let building = encoder.building();
                    let blocks = objects
                        .blocks
                        .iter()
                        .map(|id| building.wrote_block_for_test(*id));
                    written.push((building.wrote_host_for_test(), blocks.collect()));
                    if state == 2 {
                        let mut push = encoder.pushed().to_vec();
                        let region: [u8; 8] = push[64..72].try_into().expect("an address");
                        let nth = (regions.iter().position(|&seen| seen == region)).unwrap_or_else(
                            || {
                                regions.push(region);
                                regions.len() - 1
                            },
                        );
                        push[64..72].copy_from_slice(&(nth as u64).to_le_bytes());
                        pushed.push(push);
                    }
                }
            }
        }
        encoder.end_encoding();
        ran(&format!("{name}, seed {seed}"), &command_buffer);
        let after = device.counters().metrics();
        let words = (objects.buffers.iter())
            .map(|buffer| {
                (0..BYTES)
                    // SAFETY: the buffer is alive, at least `BYTES` long, and its work completed.
                    .map(|at| unsafe { contents(buffer).add(at).read_volatile() })
                    .collect()
            })
            .collect();
        let did = Did {
            barriers: sources(&after, &before),
            copies: [
                after.over_copies - before.over_copies,
                after.over_copy_bytes - before.over_copy_bytes,
            ],
            bound: [
                after.pushes - before.pushes,
                after.buffer_sets_written - before.buffer_sets_written,
                after.buffer_sets_held - before.buffer_sets_held,
            ],
            pushed,
            written,
            words,
        };
        (did, [kept, DISPATCHED_AGAIN.get() - again])
    }

    #[test]
    fn every_device_dispatches_alike_with_what_the_last_dispatch_left_and_without() {
        let mut libraries = Vec::new();
        for (textures, buffers) in [(2, 4), (0, 2)] {
            let bitcode = llvm_assemble_text(&slots_kernel(textures, buffers));
            libraries.push(Library::from_air(&bitcode).expect("the library"));
        }
        each_device_in_both_forms(|name, _, device| {
            let state = |library: &Library| {
                let function = library.function("slots").expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            // A block for each buffer, and one for the arguments.
            let mut arenas: Vec<_> = (0..4).map(|_| Arena::new(&device)).collect();
            let block = (device.take_block(MemoryClass::Shared, 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: 4096,
            };
            let mut buffers: Vec<_> = arenas[1..].iter_mut().map(Arena::buffer).collect();
            for offset in [0, 256] {
                buffers.push(
                    (device.new_heap_buffer(heap, offset, BYTES as u64))
                        .unwrap_or_else(|error| panic!("{name}: {error}")),
                );
            }
            let bytes = (device.take_block(MemoryClass::Shared, 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            buffers.push(
                new_managed(&device, bytes.id, 0, BYTES as u64, BYTES as u64)
                    .unwrap_or_else(|error| panic!("{name}: {error}")),
            );
            let _textures = device
                .grant_indices(IndexClass::Texture, 1, 1)
                .expect("a grant");
            let _samplers = device
                .grant_indices(IndexClass::Sampler, 1, 2)
                .expect("a grant");
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 1, 1);
            d.usage = TextureUsage::SHADER_READ;
            let plain = device.new_texture(&d, Some(1)).expect("a texture");
            let sampler = |index| {
                (device.new_sampler_state(&SamplerDescriptor::new(), index))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let arguments = arenas[0].buffer();
            for (at, word) in [1u32; 3].into_iter().enumerate() {
                // SAFETY: the buffer is alive, 256 bytes long, and no work uses it.
                unsafe { contents(&arguments).cast::<u32>().add(at).write(word) };
            }
            let mut objects = Objects {
                states: [state(&libraries[0]), state(&libraries[1]), stepped(&device)],
                blocks: buffers.iter().map(|b| b.held().0.memory.id).collect(),
                buffers,
                textures: vec![plain],
                samplers: [sampler(1), sampler(2)],
                arguments,
            };
            let mut cpu = None;
            for (kind, overs) in [
                (DispatchType::Serial, false),
                (DispatchType::Concurrent, false),
                (DispatchType::Serial, true),
                (DispatchType::Concurrent, true),
            ] {
                if overs && cpu.is_none() {
                    let (block, under, over) = copied(name, &device, TextureUsage::SHADER_READ);
                    objects.blocks.push(under.held().0.memory.id);
                    objects.buffers.push(under);
                    objects.textures.push(over);
                    cpu = Some(block);
                }
                let mut by_facts = 0;
                for seed in 0..SEEDS {
                    let run = |forget| sequence(name, &device, &objects, (kind, seed, forget));
                    let ((anew, none), (mut kept, [found, again])) = (run(true), run(false));
                    assert_eq!(
                        none,
                        [0, 0],
                        "{name}, {kind:?}, seed {seed}: kept though forgotten"
                    );
                    assert!(found > 0, "{name}, {kind:?}, seed {seed}: nothing kept");
                    by_facts += again;
                    if kind == DispatchType::Concurrent {
                        // Its dispatches race where the program asks for no barrier.
                        kept.words.clone_from(&anew.words);
                    }
                    assert_eq!(kept, anew, "{name}, {kind:?}, seed {seed}");
                    println!(
                        "{name}, {kind:?}, seed {seed}: {found} dispatches after one of the same, \
                         {again} by its facts alone, barriers {:?}, copies {:?}, bound {:?}",
                        kept.barriers, kept.copies, kept.bound
                    );
                }
                assert!(
                    by_facts > 0,
                    "{name}, {kind:?}, a texture over a buffer {overs}: none by its last one's facts"
                );
            }
            drop((objects, arenas));
            for block in [block, cpu.expect("a texture over a buffer's block"), bytes] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// Another buffer of the same memory at a slot leaves the encoder the facts its last dispatch
    /// found, as they say nothing of the one buffer: whether a buffer of the slot's has a device
    /// copy and whether the host reads what is written there, which is the same of both. What is a
    /// buffer's own is taken at each dispatch: its block, which counts as written
    /// ([`crate::CommandBuffer::wrote_block`]) from the dispatch that writes it and not before; its
    /// identity in the hazard sets, so a write after one of the same buffer takes a barrier, one after
    /// another buffer's none, and one after a heap's other buffer, which shares the heap's identity,
    /// none where their bytes lie apart; and its address, so each buffer's words are stepped as often
    /// as it was bound.
    #[test]
    fn every_device_takes_another_buffer_s_own_block_and_hazards_with_the_facts_kept() {
        each_device_in_both_forms(|name, _, device| {
            let state = stepped(&device);
            let mut arenas = [Arena::new(&device), Arena::new(&device)];
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: 4096,
            };
            let placed = |at| (device.new_heap_buffer(heap, at, BYTES as u64)).expect("a buffer");
            let buffers = [
                arenas[0].buffer(),
                arenas[1].buffer(),
                placed(0),
                placed(256),
            ];
            let blocks = buffers.each_ref().map(|b| b.held().0.memory.id);
            assert_eq!(blocks[2], blocks[3], "a heap's buffers lie in its block");
            // The buffers bound one after another, a dispatch each, and the barriers they take.
            let orders: [(&[usize], u64); 8] = [
                (&[0, 1], 0),
                (&[0, 1, 0], 1),
                (&[0, 1, 0, 1], 1),
                (&[2, 3], 0),
                (&[2, 3, 2], 1),
                (&[0, 2, 1, 3], 0),
                (&[0, 2, 0, 2, 3], 1),
                (&[1, 2, 0, 2], 1),
            ];
            let queue = device.new_command_queue(4).expect("a queue");
            for (order, barriers) in orders {
                for buffer in &buffers {
                    // SAFETY: the buffer is alive, `BYTES` long, and no work uses it.
                    unsafe { contents(buffer).write_bytes(0, BYTES) };
                }
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                let mut written: Vec<BlockId> = Vec::new();
                for (at, &buffer) in order.iter().enumerate() {
                    encoder
                        .set_buffer(Some(&buffers[buffer]), 0, 0)
                        .expect("a buffer");
                    assert_eq!(
                        encoder.facts_held(),
                        at > 0,
                        "{name}, {order:?}: the facts at dispatch {at}"
                    );
                    let counted = |encoder: &mut crate::ComputeCommandEncoder| {
                        blocks.map(|id| encoder.building().wrote_block_for_test(id))
                    };
                    let want = |written: &[BlockId]| blocks.map(|id| written.contains(&id));
                    assert_eq!(
                        counted(&mut encoder),
                        want(&written),
                        "{name}, {order:?}: the blocks written before dispatch {at}"
                    );
                    encoder
                        .dispatch_threadgroups([1, 1, 1], [16, 1, 1])
                        .expect("a dispatch");
                    written.push(blocks[buffer]);
                    assert_eq!(
                        counted(&mut encoder),
                        want(&written),
                        "{name}, {order:?}: the blocks written by dispatch {at}"
                    );
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let taken = sources(&device.counters().metrics(), &before);
                assert_eq!(
                    taken.iter().sum::<u64>(),
                    barriers,
                    "{name}, {order:?}: the barriers, by source {taken:?}"
                );
                for (at, buffer) in buffers.iter().enumerate() {
                    let times = order.iter().filter(|&&bound| bound == at).count();
                    // SAFETY: the buffer is alive and its work completed.
                    let word = unsafe { contents(buffer).cast::<u32>().read_volatile() };
                    assert_eq!(
                        word,
                        (1 << times) - 1,
                        "{name}, {order:?}: buffer {at}'s word"
                    );
                }
            }
            drop((buffers, arenas, state));
            device.release_block(block).expect("the block back");
        });
    }

    /// What a sequence of two slots does: a dispatch that reads the first buffer and writes the
    /// second, a barrier of the program's, or an indirect dispatch, of the buffers bound, by the
    /// arguments in buffer 4.
    #[derive(Clone, Copy, Debug)]
    enum Step {
        Copy(usize, usize),
        Barrier,
        Indirect,
    }

    /// A dispatch that holds another buffer at one slot adds that buffer alone to the hazard sets,
    /// which hold the rest since the dispatch before it. What it depends on is asked of both: an
    /// unchanged slot depends on a write made by it before, and on one made through the slot that
    /// changed. A barrier empties the sets, its own included, and after it the unchanged slots are
    /// in them again. In a concurrent encoder a write the program does not order shows where the
    /// buffer written then holds an indirect dispatch's arguments.
    #[test]
    fn every_device_orders_a_dispatch_with_another_buffer_beside_those_that_stay() {
        use Step::{Barrier, Copy, Indirect};
        const WORDS: usize = 16;
        let bitcode = llvm_assemble_text(&slots_kernel(0, 2));
        let library = Library::from_air(&bitcode).expect("the library");
        each_device_in_both_forms(|name, _, device| {
            let function = library.function("slots").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut arenas: [Arena; 5] = std::array::from_fn(|_| Arena::new(&device));
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: 4096,
            };
            // Buffers 5 and 6 are a heap's, apart in it.
            let placed = |at| (device.new_heap_buffer(heap, at, BYTES as u64)).expect("a buffer");
            let [a, b, c, d, e] = arenas.each_mut().map(Arena::buffer);
            let buffers = [a, b, c, d, e, placed(0), placed(256)];
            let serial = DispatchType::Serial;
            let concurrent = DispatchType::Concurrent;
            let orders: [(DispatchType, &[Step], u64); 16] = [
                (serial, &[Copy(0, 1), Copy(0, 2), Copy(0, 3)], 0),
                // A slot that stays writes what it wrote.
                (serial, &[Copy(0, 1), Copy(2, 1)], 1),
                // One that stays reads what the slot that changed wrote.
                (serial, &[Copy(1, 1), Copy(1, 2)], 1),
                (serial, &[Copy(0, 1), Copy(1, 2), Copy(1, 3)], 1),
                // Behind the second's own barrier the sets hold the write of the slot that stays.
                (serial, &[Copy(0, 1), Copy(2, 1), Copy(1, 3)], 2),
                // And the read of one.
                (serial, &[Copy(3, 1), Copy(3, 2), Copy(2, 3)], 1),
                (serial, &[Copy(3, 1), Copy(1, 2), Copy(1, 3), Copy(0, 1)], 2),
                // The first dispatch's write, two dispatches later.
                (serial, &[Copy(0, 1), Copy(0, 2), Copy(0, 3), Copy(1, 3)], 1),
                (
                    serial,
                    &[Copy(0, 1), Barrier, Copy(0, 2), Copy(0, 3), Copy(2, 3)],
                    2,
                ),
                (concurrent, &[Copy(0, 1), Copy(0, 2), Copy(0, 3)], 0),
                (
                    concurrent,
                    &[Copy(0, 1), Barrier, Copy(1, 2), Copy(1, 3)],
                    1,
                ),
                (concurrent, &[Copy(0, 1), Copy(0, 4), Indirect], 1),
                (concurrent, &[Copy(0, 4), Copy(0, 1), Indirect], 1),
                (concurrent, &[Copy(0, 1), Copy(0, 2), Indirect], 0),
                // A read of one of a heap's buffers, which take one identity, by its bytes.
                (serial, &[Copy(0, 1), Copy(5, 2), Copy(3, 5)], 1),
                (serial, &[Copy(0, 1), Copy(5, 2), Copy(3, 6)], 0),
            ];
            let queue = device.new_command_queue(4).expect("a queue");
            for (kind, steps, barriers) in orders {
                // Buffers 0 and 4 hold the arguments of a dispatch of one threadgroup.
                let mut held: [[u32; WORDS]; 7] = std::array::from_fn(|k| {
                    std::array::from_fn(|at| if k % 4 == 0 { 1 } else { (k * 100 + at) as u32 })
                });
                for (buffer, words) in buffers.iter().zip(&held) {
                    // SAFETY: the buffer is alive, 256 bytes long, and no work uses it.
                    unsafe { contents(buffer).cast::<[u32; WORDS]>().write(*words) };
                }
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder =
                    (command_buffer.compute_command_encoder(kind)).expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                let mut bound = [usize::MAX; 2];
                for step in steps {
                    match *step {
                        Barrier => {
                            encoder.memory_barrier();
                            continue;
                        }
                        Copy(from, to) => {
                            for (slot, buffer) in [from, to].into_iter().enumerate() {
                                if bound[slot] != buffer {
                                    let bound = Some(&buffers[buffer]);
                                    (encoder.set_buffer(bound, 0, slot as u32)).expect("a buffer");
                                }
                            }
                            bound = [from, to];
                            (encoder.dispatch_threadgroups([1, 1, 1], [WORDS as u32, 1, 1]))
                                .expect("a dispatch");
                        }
                        Indirect => encoder
                            .dispatch_threadgroups_with_indirect_buffer(
                                &buffers[4],
                                0,
                                [WORDS as u32, 1, 1],
                            )
                            .expect("an indirect dispatch"),
                    }
                    held[bound[1]] = held[bound[0]];
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                let taken = sources(&device.counters().metrics(), &before);
                assert_eq!(
                    taken.iter().sum::<u64>(),
                    barriers,
                    "{name}, {kind:?}, {steps:?}: the barriers, by source {taken:?}"
                );
                for (at, (buffer, words)) in buffers.iter().zip(&held).enumerate() {
                    // SAFETY: the buffer is alive, 256 bytes long, and its work completed.
                    let found = unsafe { contents(buffer).cast::<[u32; WORDS]>().read_volatile() };
                    assert_eq!(found, *words, "{name}, {kind:?}, {steps:?}: buffer {at}");
                }
            }
            drop((buffers, arenas));
            device.release_block(block).expect("the block back");
        });
    }

    /// A dispatch refused for a buffer bound off the alignment its kernel takes, whichever of
    /// several changed slots holds it, leaves nothing of the others behind: neither a block
    /// counted as written, nor a mark in the hazard sets, nor a word. The dispatch behind it, with
    /// the buffer bound right, does what one does that finds everything anew. Where the
    /// threadgroup's size is wrong too, the refusal names that, with the last dispatch's facts and
    /// without them.
    #[test]
    fn every_device_leaves_nothing_of_the_slots_changed_beside_one_off_its_place() {
        use crate::{Error, Refusal};
        const WORDS: usize = 16;
        /// What a dispatch answers: it runs, or the refusal of the buffer at a slot, or of its size.
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Answer {
            Runs,
            Off(u32),
            Size,
        }
        use Answer::{Off, Runs, Size};
        // The buffer and offset of each slot, the last of which the kernel writes.
        let steps: [([(usize, usize); 3], Answer); 11] = [
            ([(0, 0), (1, 0), (2, 0)], Runs),
            ([(1, 0), (0, 0), (2, 0)], Runs),
            ([(1, 16), (0, 16), (3, 2)], Off(2)),
            ([(0, 16), (0, 32), (3, 2)], Size),
            ([(1, 16), (0, 16), (3, 16)], Runs),
            ([(0, 0), (1, 32), (3, 16)], Runs),
            ([(1, 32), (0, 2), (2, 0)], Off(1)),
            ([(1, 32), (0, 32), (2, 0)], Runs),
            ([(3, 2), (2, 0), (4, 0)], Off(0)),
            ([(3, 16), (2, 0), (4, 0)], Runs),
            ([(4, 0), (3, 16), (2, 64)], Runs),
        ];
        let library = Library::from_air(&llvm_assemble_text(&slots_kernel(0, 3)));
        let library = library.expect("the library");
        each_device_in_both_forms(|name, _, device| {
            let function = library.function("slots").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut arenas: [Arena; 5] = std::array::from_fn(|_| Arena::new(&device));
            let buffers = arenas.each_mut().map(Arena::buffer);
            let blocks = buffers.each_ref().map(|b| b.held().0.memory.id);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut did = Vec::new();
            for forget in [true, false] {
                let mut held: [[u32; BYTES / 4]; 5] =
                    std::array::from_fn(|k| std::array::from_fn(|at| (k * 1000 + at) as u32));
                for (buffer, words) in buffers.iter().zip(&held) {
                    // SAFETY: the buffer is alive, 256 bytes long, and no work uses it.
                    unsafe { contents(buffer).cast::<[u32; BYTES / 4]>().write(*words) };
                }
                let before = device.counters().metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                let again = DISPATCHED_AGAIN.get();
                let (mut taken, mut written) = (Vec::new(), [false; 5]);
                for (slots, answer) in steps {
                    for (slot, (buffer, offset)) in (0..).zip(slots) {
                        (encoder.set_buffer(Some(&buffers[buffer]), offset as u64, slot))
                            .expect("a buffer");
                    }
                    if forget {
                        encoder.forget();
                    }
                    let threads = if answer == Size { 2048 } else { WORDS as u32 };
                    let answered = encoder.dispatch_threadgroups([1, 1, 1], [threads, 1, 1]);
                    let found = match answered {
                        Ok(()) => Runs,
                        Err(Error::Refused(Refusal::BufferOffsetAlignment { index, .. })) => {
                            Off(index)
                        }
                        Err(Error::Refused(Refusal::ThreadgroupSize { .. })) => Size,
                        Err(error) => panic!("{name}, {slots:?}: {error}"),
                    };
                    assert_eq!(found, answer, "{name}, {slots:?}, forgotten {forget}");
                    let [a, b, (out, to)] = slots;
                    if answer == Runs {
                        let read =
                            |(buffer, offset): (usize, usize), at| held[buffer][offset / 4 + at];
                        let sums: [u32; WORDS] =
                            std::array::from_fn(|at| read(a, at).wrapping_add(read(b, at)));
                        held[out][to / 4..][..WORDS].copy_from_slice(&sums);
                        written[out] = true;
                    }
                    let building = encoder.building();
                    assert_eq!(
                        blocks.map(|id| building.wrote_block_for_test(id)),
                        written,
                        "{name}, {slots:?}, forgotten {forget}: the blocks written"
                    );
                    let now = device.counters().metrics();
                    taken.push((
                        sources(&now, &before),
                        now.pushes - before.pushes,
                        now.buffer_sets_written - before.buffer_sets_written,
                        now.buffer_sets_held - before.buffer_sets_held,
                    ));
                }
                encoder.end_encoding();
                ran(name, &command_buffer);
                for (at, (buffer, words)) in buffers.iter().zip(&held).enumerate() {
                    // SAFETY: the buffer is alive, 256 bytes long, and its work completed.
                    let found =
                        unsafe { contents(buffer).cast::<[u32; BYTES / 4]>().read_volatile() };
                    assert_eq!(found, *words, "{name}, forgotten {forget}: buffer {at}");
                }
                // The second, the sixth and the last follow one that ran.
                let by_facts = DISPATCHED_AGAIN.get() - again;
                assert_eq!(by_facts, if forget { 0 } else { 3 }, "{name}: by facts");
                did.push(taken);
            }
            assert_eq!(did[0], did[1], "{name}: barriers, pushes and sets");
        });
    }

    /// A copy over a buffer comes between two dispatches with a barrier of its own, which empties the
    /// hazard sets, so the second adds the buffers of all its slots though it holds another at one
    /// alone: the third writes what the second read through the slot that stayed, behind a barrier.
    #[test]
    fn every_device_marks_the_slots_that_stay_again_behind_a_copy_over_a_buffer() {
        const WORDS: usize = 16;
        let library = Library::from_air(&llvm_assemble_text(&slots_kernel(0, 2)));
        let library = library.expect("the library");
        each_device_in_both_forms(|name, _, device| {
            let function = library.function("slots").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (cpu, under, over) = copied(name, &device, TextureUsage::SHADER_READ);
            let mut arenas: [Arena; 3] = std::array::from_fn(|_| Arena::new(&device));
            let [stays, other, added] = arenas.each_mut().map(Arena::buffer);
            for buffer in [&under, &stays, &other] {
                // SAFETY: the buffer is alive, at least `BYTES` long, and no work uses it.
                unsafe { contents(buffer).write_bytes(0, BYTES) };
            }
            let words: [u32; WORDS] = std::array::from_fn(|at| at as u32 + 1);
            // SAFETY: the buffer is alive, 256 bytes long, and no work uses it.
            unsafe { contents(&added).cast::<[u32; WORDS]>().write(words) };
            let queue = device.new_command_queue(4).expect("a queue");
            let before = device.counters().metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            (encoder.use_resource(Resource::Texture(&over), ResourceUsage::READ))
                .expect("a declaration");
            // The first writes under the texture they all declare, whose image the second takes.
            for slots in [[&stays, &under], [&stays, &other], [&added, &stays]] {
                for (slot, buffer) in slots.into_iter().enumerate() {
                    (encoder.set_buffer(Some(buffer), 0, slot as u32)).expect("a buffer");
                }
                (encoder.dispatch_threadgroups([1, 1, 1], [WORDS as u32, 1, 1]))
                    .expect("a dispatch");
            }
            encoder.end_encoding();
            ran(name, &command_buffer);
            let after = device.counters().metrics();
            assert_eq!(after.over_copies - before.over_copies, 2, "{name}: copies");
            let taken = sources(&after, &before);
            assert_eq!(taken.iter().sum::<u64>(), 1, "{name}: barriers {taken:?}");
            for (buffer, held) in [(&stays, words), (&other, [0; WORDS])] {
                // SAFETY: the buffer is alive, 256 bytes long, and its work completed.
                let found = unsafe { contents(buffer).cast::<[u32; WORDS]>().read_volatile() };
                assert_eq!(found, held, "{name}");
            }
            drop((over, under, stays, other, added, arenas));
            device.release_block(cpu).expect("the block back");
        });
    }
}
