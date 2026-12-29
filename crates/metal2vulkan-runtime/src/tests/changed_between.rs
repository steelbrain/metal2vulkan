//! What happens between two dispatches of one encoder that are alike but for the offsets of their
//! buffers, under a device cfg on every device of the cfg's kind: every call an encoder takes
//! there, and what a program does elsewhere meanwhile (a texture made over a bound buffer, a
//! resource placed over a bound one in its heap). A dispatch that goes by the last one's facts
//! (`ComputeCommandEncoder::dispatch_again`) looks at what a call of the encoder changed only
//! through the facts, which the call clears, and at what changed elsewhere by asking the device. So
//! each event runs twice: as an encoder runs it, where the dispatches before it go by their facts,
//! and with all the encoder keeps forgotten before each dispatch. Both take the same barriers for
//! the same causes, the same copies over buffers, pushes and descriptor sets, refuse the same
//! calls, count the same blocks as written, and leave the same words. `tests::repeats` runs calls
//! drawn at random the same way.
//!
//! Dispatches beside a texture over a buffer in an image of its own that was there before them run
//! so too: where one writes the buffer, where its image is ahead of the buffer one reads, and where
//! they read the texture whose buffer they write.
//!
//! `llvm-as` assembles the kernels.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::encoder::DISPATCHED_AGAIN;
    use crate::tests::command::on_device::{each_device, each_device_in_both_forms, ran};
    use crate::tests::compute::on_device::{slots_kernel, sources};
    use crate::tests::copy_over::on_device::{
        blit, copied_at, descriptor, image, pitch, plain, texels, HEIGHT, LEN, WIDTH,
    };
    use crate::tests::managed::on_device::new_managed;
    use crate::texture::TextureObject;
    use crate::{
        Block, Buffer, BufferLayout, ComputeCommandEncoder, ComputePipelineDescriptor,
        ComputePipelineState, Device, DispatchType, Error, FunctionDescriptor, HeapRange,
        IndexClass, Library, MemoryClass, PixelFormat, Region, Resource, ResourceUsage,
        StageSource, StorageMode, Texture, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    /// The first texture index the events take, and how many the device grants them: one each, as
    /// an index comes back only once its texture's work retired.
    const FIRST: u32 = 5000;
    const GRANTED: u32 = 1024;

    /// What a run binds, and what an event makes, which lives until the run's work completed.
    struct Objects {
        /// The state of a kernel that writes slot 1's words from slot 0's, and one that zeroes
        /// slot 0's.
        states: [ComputePipelineState; 2],
        /// The buffer read, the one written, one more, and the one an indirect dispatch reads.
        buffers: [Buffer; 4],
        /// Where the first two are a heap's, their heap.
        heap: Option<HeapRange>,
        made: (Vec<Buffer>, Vec<Texture>, Vec<Block>),
        next: u32,
    }

    impl Objects {
        /// A texture over the start of `buffer` in an image of its own, kept with the rest.
        fn over(&mut self, device: &Device, buffer: usize) -> Result<Texture, Error> {
            let mut d = descriptor();
            d.usage = TextureUsage::SHADER_READ;
            self.next += 1;
            let texture =
                self.buffers[buffer].new_texture(&d, Some(self.next), 0, pitch(device))?;
            assert!(texture.copied_over().is_some(), "an image of its own");
            self.made.1.push(texture.clone());
            Ok(texture)
        }
    }

    type Event = fn(&mut ComputeCommandEncoder, &Device, &mut Objects) -> Result<(), Error>;

    /// Each event, by what it is.
    const EVENTS: [(&str, Event); 26] = [
        ("nothing", |_, _, _| Ok(())),
        ("a barrier", |e, _, _| {
            e.memory_barrier();
            Ok(())
        }),
        ("a fence updated and waited for", |e, device, _| {
            let fence = device.new_fence();
            e.update_fence(&fence)?;
            e.wait_for_fence(&fence)
        }),
        ("a texture made over the buffer read", |_, device, o| {
            o.over(device, 0).map(drop)
        }),
        ("a texture made over the buffer written", |_, device, o| {
            o.over(device, 1).map(drop)
        }),
        (
            "a texture made over the buffer read, declared",
            |e, device, o| {
                let texture = o.over(device, 0)?;
                e.use_resource(Resource::Texture(&texture), ResourceUsage::READ)
            },
        ),
        (
            "a texture made over the buffer written, bound",
            |e, device, o| {
                let texture = o.over(device, 1)?;
                e.set_texture(Some(&texture), 0)
            },
        ),
        ("a texture made over another buffer", |_, device, o| {
            o.over(device, 2).map(drop)
        }),
        ("a buffer placed over the heap's", |_, device, o| {
            let Some(heap) = o.heap else { return Ok(()) };
            o.made.0.push(device.new_heap_buffer(heap, LEN / 2, LEN)?);
            Ok(())
        }),
        ("a buffer placed over the heap's, read", |e, device, o| {
            let Some(heap) = o.heap else { return Ok(()) };
            o.made.0.push(device.new_heap_buffer(heap, LEN / 2, LEN)?);
            e.set_buffer(o.made.0.last(), 0, 0)
        }),
        ("a texture placed over the heap's", |_, device, o| {
            let Some(heap) = o.heap else { return Ok(()) };
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Shared;
            o.next += 1;
            let texture = device.new_heap_texture(&d, Some(o.next), heap, 0)?;
            o.made.1.push(texture);
            Ok(())
        }),
        ("the buffer written declared read", |e, _, o| {
            e.use_resource(Resource::Buffer(&o.buffers[1]), ResourceUsage::READ)
        }),
        ("another buffer declared written", |e, _, o| {
            e.use_resource(Resource::Buffer(&o.buffers[2]), ResourceUsage::WRITE)
        }),
        ("the heap declared", |e, _, o| match o.heap {
            Some(heap) => e.use_heap(heap.block),
            None => Ok(()),
        }),
        (
            "a texture made over the heap's buffer read, the heap declared",
            |e, device, o| {
                let Some(heap) = o.heap else { return Ok(()) };
                o.over(device, 0)?;
                e.use_heap(heap.block)
            },
        ),
        (
            "a texture made over the heap's buffer written, the heap declared",
            |e, device, o| {
                let Some(heap) = o.heap else { return Ok(()) };
                o.over(device, 1)?;
                e.use_heap(heap.block)
            },
        ),
        ("a Managed buffer read", |e, device, o| {
            let block = device.take_block(MemoryClass::Shared, LEN)?;
            o.made.0.push(new_managed(device, block.id, 0, LEN, LEN)?);
            o.made.2.push(block);
            e.set_buffer(o.made.0.last(), 0, 0)
        }),
        ("bytes read", |e, _, _| e.set_bytes(&[7; 512], 0)),
        ("nothing read", |e, _, _| e.set_buffer(None, 0, 0)),
        ("another state and back", |e, _, o| {
            e.memory_barrier();
            e.set_compute_pipeline_state(&o.states[1])?;
            e.dispatch_threads([4, 1, 1], [4, 1, 1])?;
            e.memory_barrier();
            e.set_compute_pipeline_state(&o.states[0])
        }),
        ("an indirect dispatch", |e, _, o| {
            e.dispatch_threadgroups_with_indirect_buffer(&o.buffers[3], 0, [16, 1, 1])
        }),
        ("a grid of no threads", |e, _, _| {
            e.dispatch_threads([0, 1, 1], [8, 1, 1])
        }),
        ("a threadgroup past Metal's", |e, _, _| {
            e.dispatch_threads([4096, 1, 1], [4096, 1, 1])
        }),
        ("an offset off the argument's alignment", |e, _, _| {
            e.set_buffer_offset(2, 0)?;
            e.dispatch_threads([8, 1, 1], [8, 1, 1])
        }),
        (
            "a threadgroup memory length and an imageblock",
            |e, _, _| {
                e.set_threadgroup_memory_length(64, 0)?;
                e.set_imageblock_size(2, 2)
            },
        ),
        ("a stage-in region and a sampler", |e, _, _| {
            e.set_stage_in_region(Region {
                origin: [1, 0, 0],
                size: [4, 1, 1],
            });
            e.set_sampler_state(None, 0)
        }),
    ];

    /// What a run did: the dispatches' barriers by source; the copies over buffers, the pushes, and
    /// the descriptor sets written and bound again; the calls refused; which blocks were written
    /// after each dispatch; and the bytes its buffers hold.
    #[derive(Debug, PartialEq)]
    struct Did {
        barriers: [u64; 9],
        counts: [u64; 5],
        refused: Vec<String>,
        written: Vec<Vec<bool>>,
        bytes: Vec<Vec<u8>>,
    }

    /// Four dispatches, `event`, and four more, in an encoder of `kind`, all it keeps forgotten
    /// before each where `forget`; and how many went by the last one's facts before the event and
    /// after it.
    fn run(
        device: &Device,
        objects: &mut Objects,
        (kind, event, forget): (DispatchType, Event, bool),
    ) -> (Did, [usize; 2]) {
        for (k, buffer) in objects.buffers[..3].iter().enumerate() {
            let bytes = buffer.contents().expect("a Shared buffer").cast::<u8>();
            for at in 0..LEN as usize {
                // SAFETY: the buffer is alive, `LEN` bytes long, and no work uses it.
                unsafe {
                    bytes
                        .as_ptr()
                        .add(at)
                        .write((at * 7 + at / 256 + k * 31) as u8)
                };
            }
        }
        let blocks = [0, 1, 2].map(|k| objects.buffers[k].block());
        let queue = device.new_command_queue(4).expect("a queue");
        let before = device.counters().metrics();
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.compute_command_encoder(kind)).expect("an encoder");
        let (mut refused, mut written) = (Vec::new(), Vec::new());
        (encoder.set_compute_pipeline_state(&objects.states[0])).expect("a state");
        for (slot, buffer) in (0..2).zip(&objects.buffers) {
            (encoder.set_buffer(Some(buffer), 0, slot)).expect("a buffer");
        }
        let mut again = [0; 2];
        for k in 0..8u32 {
            if k == 4 {
                if forget {
                    encoder.forget();
                }
                if let Err(error) = event(&mut encoder, device, objects) {
                    refused.push(format!("the event: {error}"));
                }
            }
            for (slot, step) in [(0, 16), (1, 256)] {
                // The event may leave nothing at the slot, or bytes, which take no offset.
                if let Err(error) = encoder.set_buffer_offset(step * u64::from(k), slot) {
                    refused.push(format!("offset {k}: {error}"));
                }
            }
            if forget {
                encoder.forget();
            }
            let threads = [[8, 1, 1], [20, 1, 1], [64, 1, 1]][k as usize % 3];
            let group = [threads[0].min(16 + 48 * (k / 4)), 1, 1];
            let went = DISPATCHED_AGAIN.get();
            if let Err(error) = encoder.dispatch_threads(threads, group) {
                refused.push(format!("dispatch {k}: {error}"));
            }
            again[k as usize / 4] += DISPATCHED_AGAIN.get() - went;
            let building = encoder.building();
            written.push(blocks.map(|id| building.wrote_block_for_test(id)).to_vec());
        }
        encoder.end_encoding();
        // What the textures made over the buffers hold behind the dispatches.
        let texels: Vec<Buffer> = (objects.made.1.iter())
            .filter(|texture| texture.copied_over().is_some())
            .map(|texture| {
                let block = device
                    .take_block(MemoryClass::Shared, LEN)
                    .expect("a block");
                let to = (device.new_buffer(block.id, 0, LEN, Some(0))).expect("a buffer");
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: pitch(device),
                    bytes_per_image: 0,
                };
                (blit.copy_from_texture_to_buffer(
                    texture,
                    TexturePlace::default(),
                    [WIDTH, HEIGHT, 1],
                    &to,
                    layout,
                ))
                .expect("a copy");
                blit.end_encoding();
                objects.made.2.push(block);
                to
            })
            .collect();
        ran("a run", &command_buffer);
        let after = device.counters().metrics();
        let bytes = (objects.buffers[..3].iter().chain(&texels)).map(|buffer| {
            let bytes = buffer.contents().expect("a Shared buffer").cast::<u8>();
            // SAFETY: the buffer is alive, `LEN` bytes long, and its work completed.
            unsafe { std::slice::from_raw_parts(bytes.as_ptr(), LEN as usize) }.to_vec()
        });
        let did = Did {
            barriers: sources(&after, &before),
            counts: [
                after.over_copies - before.over_copies,
                after.over_copy_bytes - before.over_copy_bytes,
                after.pushes - before.pushes,
                after.buffer_sets_written - before.buffer_sets_written,
                after.buffer_sets_held - before.buffer_sets_held,
            ],
            refused,
            written,
            bytes: bytes.collect(),
        };
        (did, again)
    }

    #[test]
    fn every_device_dispatches_alike_whatever_happens_between_two_dispatches() {
        let libraries = [2, 1].map(|buffers| {
            Library::from_air(&llvm_assemble_text(&slots_kernel(0, buffers))).expect("the library")
        });
        each_device_in_both_forms(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, FIRST, GRANTED)).expect("a grant");
            let state = |library: &Library| {
                let function = library.function("slots").expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let states = libraries.each_ref().map(state);
            let mut next = FIRST;
            for (what, event) in EVENTS {
                for kind in [DispatchType::Serial, DispatchType::Concurrent] {
                    for in_heap in [false, true] {
                        let at = format!("{name}, {kind:?}, in a heap {in_heap}: {what}");
                        let mut one = |forget: bool| {
                            let take = |len| {
                                (device.take_block(MemoryClass::Shared, len))
                                    .unwrap_or_else(|error| panic!("{at}: {error}"))
                            };
                            let blocks = [LEN * 2, LEN, LEN, 256].map(take);
                            let buffer = |k: usize| {
                                let len = blocks[k].len.min(LEN);
                                (device.new_buffer(blocks[k].id, 0, len, Some(0)))
                                    .unwrap_or_else(|error| panic!("{at}: {error}"))
                            };
                            let heap = in_heap.then_some(HeapRange {
                                block: blocks[0].id,
                                offset: 0,
                                len: LEN * 2,
                            });
                            let placed = |place: u64, heap| {
                                (device.new_heap_buffer(heap, place * LEN, LEN))
                                    .unwrap_or_else(|error| panic!("{at}: {error}"))
                            };
                            let (read, wrote) = match heap {
                                Some(heap) => (placed(0, heap), placed(1, heap)),
                                None => (buffer(0), buffer(1)),
                            };
                            let mut objects = Objects {
                                states: states.clone(),
                                buffers: [read, wrote, buffer(2), buffer(3)],
                                heap,
                                made: Default::default(),
                                next,
                            };
                            let arguments = objects.buffers[3].contents().expect("a Shared buffer");
                            // SAFETY: the buffer is alive, 256 bytes long, and no work uses it.
                            unsafe { arguments.cast::<[u32; 3]>().write([1, 1, 1]) };
                            let did = run(&device, &mut objects, (kind, event, forget));
                            next = objects.next;
                            let Objects { buffers, made, .. } = objects;
                            drop((buffers, made.0, made.1));
                            for block in blocks.into_iter().chain(made.2) {
                                (device.release_block(block))
                                    .unwrap_or_else(|error| panic!("{at}: {error}"));
                            }
                            did
                        };
                        let ((whole, none), (kept, again)) = (one(true), one(false));
                        assert_eq!(none, [0, 0], "{at}: by facts forgotten");
                        assert!(again[0] >= 2, "{at}: {again:?} by the last one's facts");
                        assert_eq!(kept, whole, "{at}");
                        println!(
                            "{at}: {again:?} dispatches by the last one's facts, barriers {:?}, \
                             counts {:?}, refused {:?}",
                            kept.barriers, kept.counts, kept.refused
                        );
                    }
                }
            }
        });
    }

    /// Where a texture over a buffer in an image of its own stands ahead of the dispatches, and what
    /// they do with the two.
    #[derive(Clone, Copy, Debug)]
    enum Beside {
        /// The image holds the buffer's bytes, and the last three dispatches write the buffer.
        Written,
        /// The image is ahead of the buffer, which the last three dispatches read.
        Ahead,
        /// Every dispatch reads the texture and writes the buffer.
        Read,
    }

    /// Six dispatches of the state of `states` for `beside`, alike but for their first buffer's
    /// offset and the buffer that comes to a slot at the fourth, beside a texture at `index` over a
    /// buffer in an image of its own, all the encoder keeps forgotten before each where `forget`;
    /// then a blit out of the texture. The copies over buffers they took, how many went by the last
    /// one's facts, and what the texture and the two buffers written hold.
    fn beside_a_texture(
        name: &str,
        device: &Device,
        states: &[ComputePipelineState; 2],
        (beside, index, forget): (Beside, u32, bool),
    ) -> (u64, usize, [Vec<u8>; 3]) {
        let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let of = (TextureUsage::SHADER_READ, false);
        let (under_block, under, over) = copied_at(name, device, of, index);
        let block = (device.take_block(MemoryClass::Shared, 2 * LEN)).expect("a block");
        let buffer = |k: u64| (device.new_buffer(block.id, k * LEN, LEN, Some(0))).expect("one");
        let (read, wrote) = (buffer(0), buffer(1));
        let bytes = |buffer: &Buffer| {
            let bytes = buffer.contents().expect("a Shared buffer").cast::<u8>();
            // SAFETY: the buffer is alive, `LEN` bytes long, and no work uses it while the slice is.
            unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr(), LEN as usize) }
        };
        for (seed, buffer) in [(1u8, &under), (2, &read), (3, &wrote)] {
            for (at, byte) in bytes(buffer).iter_mut().enumerate() {
                *byte = (at as u8).wrapping_mul(5) ^ seed;
            }
        }
        let [source, target] = [9, 0].map(|seed| plain(name, device, &texels(seed)));
        let queue = device.new_command_queue(1).expect("a queue");
        let before = device.counters().metrics().over_copies;
        let command_buffer = queue.command_buffer().expect("a command buffer");
        match beside {
            Beside::Ahead => blit(&command_buffer, &source, &over),
            Beside::Written | Beside::Read => blit(&command_buffer, &over, &target),
        }
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        let reads = matches!(beside, Beside::Read);
        ok(encoder.set_compute_pipeline_state(&states[usize::from(reads)]));
        if reads {
            ok(encoder.set_texture(Some(&over), 0));
        }
        ok(encoder.set_buffer(Some(&read), 0, 0));
        ok(encoder.set_buffer(Some(if reads { &under } else { &wrote }), 0, 1));
        let went = DISPATCHED_AGAIN.get();
        for k in 0..6 {
            match beside {
                Beside::Written if k == 3 => ok(encoder.set_buffer(Some(&under), 0, 1)),
                Beside::Ahead if k == 3 => ok(encoder.set_buffer(Some(&under), 0, 0)),
                _ => {}
            }
            ok(encoder.set_buffer_offset(16 * k, 0));
            if forget {
                encoder.forget();
            }
            ok(encoder.dispatch_threads([64, 1, 1], [64, 1, 1]));
        }
        let again = DISPATCHED_AGAIN.get() - went;
        encoder.end_encoding();
        blit(&command_buffer, &over, &target);
        ran(name, &command_buffer);
        let copies = device.counters().metrics().over_copies - before;
        let held = [
            image(name, &target),
            bytes(&under).to_vec(),
            bytes(&wrote).to_vec(),
        ];
        drop((over, under, read, wrote));
        for block in [under_block, block] {
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
        (copies, again, held)
    }

    /// [`slots_kernel`]'s of one texture and two buffers with the texel sampled, through a
    /// constant sampler (nearest, clamp to edge): a sample takes the texture's image, never its
    /// rows (`crate::texture::TexelRows`).
    fn sampling_kernel() -> String {
        let read = "@air.read_texture_2d.v4f32(ptr addrspace(1) %t0, ptr addrspace(2) %s, \
                    <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)";
        let sample = "@air.sample_texture_2d.v4f32(ptr addrspace(1) %t0, \
                      ptr addrspace(2) @__air_sampler_state, <2 x float> zeroinitializer, i1 true, \
                      <2 x i32> zeroinitializer, i1 false, float 0.000000e+00, \
                      float 0.000000e+00, i32 0)";
        let declared = "@air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), \
                        <2 x i32>, <2 x i32>, i32, i32)";
        let samples = "@air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), \
                       <2 x float>, i1, <2 x i32>, i1, float, float, i32)";
        let mut text = slots_kernel(1, 2);
        for (from, to) in [
            (read, sample),
            (declared, samples),
            (
                "!\"air.read\", !\"air.arg_type_name\", !\"texture2d<float, read>\"",
                "!\"air.sample\", !\"air.arg_type_name\", !\"texture2d<float, sample>\"",
            ),
            (
                "define void @slots(",
                "@__air_sampler_state = internal addrspace(2) constant [2 x i64] \
              [i64 34901797601017929, i64 0], align 8\n\ndefine void @slots(",
            ),
        ] {
            assert_eq!(text.matches(from).count(), 1, "{from}");
            text = text.replace(from, to);
        }
        text.push_str(
            "!air.sampler_states = !{!90}\n\
             !90 = !{!\"air.sampler_state\", ptr addrspace(2) @__air_sampler_state}\n",
        );
        text
    }

    /// A dispatch that goes by the last one's facts beside a texture over a buffer in an image of
    /// its own keeps what it writes of the buffer for the texture's next reader; one that may owe a
    /// copy, the image ahead of its buffer or the texture bound, goes the whole way and takes it.
    #[test]
    fn every_device_dispatches_alike_beside_a_texture_over_a_buffer() {
        let libraries = [slots_kernel(0, 2), sampling_kernel()]
            .map(|text| Library::from_air(&llvm_assemble_text(&text)).expect("the library"));
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, FIRST, GRANTED)).expect("a grant");
            // The constant sampler's index.
            (device.grant_indices(IndexClass::Sampler, 1, 1)).expect("a grant");
            let states = libraries.each_ref().map(|library| {
                let function = library.function("slots").expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                device
                    .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![1; samplers.len()]))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            // The copies: into the image for each reader after a write, and out of it once.
            let cases = [
                (Beside::Written, 2, 5),
                (Beside::Ahead, 1, 2),
                (Beside::Read, 7, 0),
            ];
            for (at, (beside, copies, again)) in (0..).zip(cases) {
                let one = |forget: bool| {
                    let index = FIRST + 2 * at + u32::from(forget);
                    beside_a_texture(name, &device, &states, (beside, index, forget))
                };
                let (whole, kept) = (one(true), one(false));
                println!(
                    "{name}, {beside:?}: {} copies, {} dispatches by the last one's facts",
                    kept.0, kept.1
                );
                assert_eq!(
                    (whole.0, whole.1),
                    (copies, 0),
                    "{name}, {beside:?}: forgotten"
                );
                assert_eq!((kept.0, kept.1), (copies, again), "{name}, {beside:?}");
                assert_eq!(kept.2, whole.2, "{name}, {beside:?}: what they hold");
            }
        });
    }
}
