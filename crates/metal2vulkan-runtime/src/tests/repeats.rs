//! What a compute encoder keeps from one dispatch for the next (`crate::command`'s `Again`, the
//! hazard sets, the writes over buffers and the descriptors its last dispatch left, and its
//! parameters), under a device cfg on every device of the cfg's kind: random encoder calls,
//! dispatches among them, on three kernels (two textures and four buffers, two buffers, and one
//! buffer read and written, whose push also holds two samplers, a texture, a slot's stride and the
//! stage-in region), with buffers of their own, two of one heap and one under a texture in
//! an image of its own, bound at offsets, as bytes and to nothing, textures, samplers, resources
//! declared, memory barriers and stage-in regions, whole and partial grids and indirect
//! dispatches. Each sequence runs twice: as an encoder runs it, and with everything the encoder
//! kept forgotten before each dispatch, so that each finds its facts, walks its resources and
//! fills its parameters anew. Both take the same barriers for the same causes and the same copies
//! over buffers, hold the same push bytes at each dispatch of the third kernel, and leave the same
//! words. In an unoptimised build each kept state is also checked where it is used, against the
//! walk or the fill it stands for, in every test that dispatches or draws.
//!
//! `llvm-as` assembles two of the kernels.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::hazard::Access;
    use crate::pipeline::{Field, FieldValue, Place};
    use crate::tests::command::on_device::{each_device, ran, Arena};
    use crate::tests::compute::on_device::{interface, slots_kernel, sources};
    use crate::tests::copy_over::on_device::copied;
    use crate::tests::kernels;
    use crate::{
        Buffer, ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType,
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

    /// What a sequence did: the dispatches' barriers by source, the copies over buffers and the
    /// push bytes of each dispatch of the third kernel, its stage-in region's address in the ring as
    /// how many of them came before it, and the bytes each buffer holds at its end.
    #[derive(Debug, PartialEq)]
    struct Did {
        barriers: [u64; 9],
        copies: [u64; 2],
        pushed: Vec<Vec<u8>>,
        words: Vec<Vec<u8>>,
    }

    fn contents(buffer: &Buffer) -> *mut u8 {
        buffer.contents().expect("a Shared buffer").as_ptr().cast()
    }

    /// The calls of `seed`'s sequence in one encoder of `kind`, all kept forgotten before each
    /// dispatch where `forget`, and how many dispatches found something kept.
    fn sequence(
        name: &str,
        device: &Device,
        objects: &Objects,
        (kind, seed, forget): (DispatchType, u64, bool),
    ) -> (Did, usize) {
        for (k, buffer) in objects.buffers.iter().enumerate() {
            for at in 0..BYTES {
                // SAFETY: the buffer is alive, at least `BYTES` long, and no work uses it.
                unsafe { contents(buffer).add(at).write((at * 7 + k * 31) as u8) };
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
        let mut regions: Vec<[u8; 8]> = Vec::new();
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
                        _ => ok(encoder.dispatch_threadgroups([1, 1, 1], [16, 1, 1])),
                    }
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
            pushed,
            words,
        };
        (did, kept)
    }

    #[test]
    fn every_device_dispatches_alike_with_what_the_last_dispatch_left_and_without() {
        let mut libraries = Vec::new();
        for (textures, buffers) in [(2, 4), (0, 2)] {
            let bitcode = llvm_assemble_text(&slots_kernel(textures, buffers));
            libraries.push(Library::from_air(&bitcode).expect("the library"));
        }
        each_device(|name, _, device| {
            let state = |library: &Library| {
                let function = library.function("slots").expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let mut arena = Arena::new(&device);
            let block = (device.take_block(MemoryClass::Shared, 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: 4096,
            };
            let mut buffers = vec![arena.buffer(), arena.buffer(), arena.buffer()];
            for offset in [0, 256] {
                buffers.push(
                    (device.new_heap_buffer(heap, offset, BYTES as u64))
                        .unwrap_or_else(|error| panic!("{name}: {error}")),
                );
            }
            let (cpu, under, over) = copied(name, &device, TextureUsage::SHADER_READ);
            buffers.push(under);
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
            let arguments = arena.buffer();
            for (at, word) in [1u32; 3].into_iter().enumerate() {
                // SAFETY: the buffer is alive, 256 bytes long, and no work uses it.
                unsafe { contents(&arguments).cast::<u32>().add(at).write(word) };
            }
            let objects = Objects {
                states: [state(&libraries[0]), state(&libraries[1]), stepped(&device)],
                buffers,
                textures: vec![plain, over],
                samplers: [sampler(1), sampler(2)],
                arguments,
            };
            for kind in [DispatchType::Serial, DispatchType::Concurrent] {
                for seed in 0..SEEDS {
                    let run = |forget| sequence(name, &device, &objects, (kind, seed, forget));
                    let ((anew, none), (mut kept, found)) = (run(true), run(false));
                    assert_eq!(
                        none, 0,
                        "{name}, {kind:?}, seed {seed}: kept though forgotten"
                    );
                    assert!(found > 0, "{name}, {kind:?}, seed {seed}: nothing kept");
                    if kind == DispatchType::Concurrent {
                        // Its dispatches race where the program asks for no barrier.
                        kept.words.clone_from(&anew.words);
                    }
                    assert_eq!(kept, anew, "{name}, {kind:?}, seed {seed}");
                    println!(
                        "{name}, {kind:?}, seed {seed}: {found} dispatches after one of the same, \
                         barriers {:?}, copies {:?}",
                        kept.barriers, kept.copies
                    );
                }
            }
            drop((objects, arena));
            for block in [block, cpu] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }
}
