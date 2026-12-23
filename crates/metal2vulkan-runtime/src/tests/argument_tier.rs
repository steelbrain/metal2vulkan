//! What Metal's argument buffers tier 2 adds over tier 1, under a device cfg on every device of the
//! cfg's kind, one test a piece (Apple's "Improving CPU performance by using argument buffers",
//! read against its tier 1 limits):
//!
//! - writable textures in an argument buffer: `a8r_buffers`' `a8r_held` reads a `read_write`
//!   member's texels, then writes it and a `write` member;
//! - an argument buffer the GPU writes: `ab_tier2`'s `ab_copy` copies a texture member from one
//!   argument buffer to another, and `ab_read` reads through the copy;
//! - an argument buffer the CPU cannot reach: a Private buffer a blit filled, which `ab_read`
//!   reads through;
//! - pointer indexing, and an argument buffer that points at others: `ab_indexed`'s thread `g`
//!   reads the texture of element `g` of an array of argument buffers a pointer member reaches;
//! - a texture view an argument buffer holds, made again as a view of another texture
//!   (`Texture::retarget_views`), which `ab_read` reads through the ID the buffer held before;
//! - buffers behind device addresses (`ab_pointers`): `ab_sum` adds two buffers an argument
//!   buffer's two pointer members reach, `ab_address` reads a buffer through a `gpuAddress` the
//!   CPU wrote into a constant buffer, and `ab_slot_address` stores a slot pointer converted to an
//!   integer, which is the slot's `gpuAddress` plus its offsets.
//!
//! A buffer read by address alone stays readable past its block's release until the read retires
//! (a GPU hazard), and a release under work committed before it waits for that work, which the
//! gauges of command buffers held unsubmitted and of the releases behind them count meanwhile.
//!
//! The program writes each texture member itself, as the texture's `gpuResourceID`, and each
//! pointer member as the buffer's `gpu_address` plus the offset an encoder's `setBuffer:offset:`
//! names, as tier 2's layout lets it. The floor holds every feature tier 2 rests on (buffer device addresses, and the
//! set-1 arrays' runtime descriptor arrays, partial binding and update-after-bind of sampled and
//! storage images), so the tier is a floor fact.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::{
        ArgumentBuffersTier, Block, Buffer, CommandBuffer, CommandBufferStatus, CommandQueue,
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, FunctionDescriptor,
        IndexClass, Library, MemoryClass, PixelFormat, Region, Resource, ResourceUsage,
        SharedEvent, StageSource, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{engine_dir, llvm_assemble, AssembleError};

    /// The fixture `name`'s library, or None where `llvm-as` is missing.
    pub(crate) fn library(name: &str) -> Option<Library> {
        match llvm_assemble(&engine_dir().join(format!("{name}.ll"))) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{name}.ll: {error:?}"),
        }
    }

    /// The state of `entry`, each texture read's sampler at index 0.
    pub(crate) fn state(
        name: &str,
        device: &Device,
        library: &Library,
        entry: &str,
    ) -> ComputePipelineState {
        let function = library.function(entry).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"))
    }

    /// Shared buffers in one block, 256 bytes apart.
    struct Shared {
        block: Block,
        next: u64,
    }

    impl Shared {
        fn new(device: &Device) -> Shared {
            Shared {
                block: (device.take_block(MemoryClass::Shared, 65_536)).expect("a Shared block"),
                next: 0,
            }
        }

        /// A buffer holding `bytes`.
        fn of(&mut self, device: &Device, bytes: &[u8]) -> Buffer {
            let len = bytes.len() as u64;
            let buffer =
                (device.new_buffer(self.block.id, self.next, len, Some(0))).expect("a buffer");
            self.next += len.next_multiple_of(256);
            let contents = buffer.contents().expect("a Shared buffer");
            // SAFETY: the range lies in the buffer, which is alive, and no GPU work uses it.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len())
            };
            buffer
        }
    }

    /// The `count` float4s at the start of `buffer`, read once its writer completed.
    fn float4s(buffer: &Buffer, count: usize) -> Vec<[f32; 4]> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the work that wrote the buffer completed, and its writes reach the host; the
        // buffer holds at least `count` float4s.
        let floats =
            unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 4 * count) };
        floats.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
    }

    /// The bytes of `values`.
    fn bytes(values: &[[f32; 4]]) -> Vec<u8> {
        values
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }

    /// A 2D `RGBA32Float` texture of `side` texels a side at texture index `index`, its texels
    /// `texels` row by row.
    fn texture(name: &str, device: &Device, side: u32, index: u32, texels: &[[f32; 4]]) -> Texture {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Float, side, side);
        d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let texture =
            (device.new_texture(&d, Some(index))).unwrap_or_else(|error| panic!("{name}: {error}"));
        let row = u64::from(side) * 16;
        (texture.replace_region(
            whole(side),
            0,
            0,
            crate::HostBytes::from(&bytes(texels)[..]),
            row,
            row * u64::from(side),
        ))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        texture
    }

    /// The region of a `side` by `side` texture.
    fn whole(side: u32) -> Region {
        Region {
            origin: [0; 3],
            size: [side, side, 1],
        }
    }

    /// The texels of a `side` by `side` `RGBA32Float` texture.
    fn texels(name: &str, texture: &Texture, side: u32) -> Vec<[f32; 4]> {
        let row = u64::from(side) * 16;
        let mut read = vec![0u8; (row * u64::from(side)) as usize];
        (texture.get_bytes(&mut read, row, row * u64::from(side), whole(side), 0, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (read.chunks(16))
            .map(|t| {
                let f = |at: usize| f32::from_le_bytes(t[at..at + 4].try_into().expect("4 bytes"));
                [f(0), f(4), f(8), f(12)]
            })
            .collect()
    }

    /// One texel's value per texture of the tests, each channel a different exact float.
    const TEXELS: [[f32; 4]; 4] = [
        [0.25, 0.5, 0.75, 1.0],
        [1.5, 2.5, 3.5, 4.5],
        [-1.0, -2.0, -4.0, -8.0],
        [0.125, 16.0, 0.0625, 32.0],
    ];

    /// A `read_write` and a `write` texture held in an argument buffer: the kernel reads the
    /// former's texels, then writes `color[0]` into it and `color[1]` into the latter.
    #[test]
    fn every_device_reads_and_writes_the_writable_textures_an_argument_buffer_holds() {
        let Some(library) = library("a8r_buffers") else {
            return;
        };
        each_device(Label::ArgumentTierWritable, |name, _, device| {
            assert_eq!(
                device.argument_buffers_support(),
                ArgumentBuffersTier::Tier2,
                "{name}"
            );
            let state = state(name, &device, &library, "a8r_held");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let rw = texture(name, &device, 2, 1, &TEXELS);
            let w = texture(name, &device, 2, 2, &[[0.0; 4]; 4]);
            let mut shared = Shared::new(&device);
            let color = [[0.5, 0.25, 0.125, 1.0], [8.0, 4.0, 2.0, 1.0]];
            let colors = shared.of(&device, &bytes(&color));
            let ids: Vec<u8> = [&rw, &w]
                .iter()
                .flat_map(|t| t.gpu_resource_id().to_bits().to_le_bytes())
                .collect();
            let held = shared.of(&device, &ids);
            let out = shared.of(&device, &[0; 160]);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&colors), 0, 0).expect("color");
            encoder.set_buffer(Some(&out), 0, 1).expect("out");
            encoder.set_buffer(Some(&held), 0, 2).expect("held");
            let usage = ResourceUsage::READ | ResourceUsage::WRITE;
            for texture in [&rw, &w] {
                (encoder.use_resource(Resource::Texture(texture), usage)).expect("a texture");
            }
            (encoder.dispatch_threadgroups([1, 1, 1], [2, 2, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let read = float4s(&out, 10);
            for (texel, want) in TEXELS.iter().enumerate() {
                let (x, y) = (texel % 2, texel / 2);
                assert_eq!(
                    &read[y * 8 + x],
                    want,
                    "{name}: the read of texel ({x}, {y})"
                );
            }
            assert_eq!(
                texels(name, &rw, 2),
                [color[0]; 4],
                "{name}: the read_write member"
            );
            assert_eq!(
                texels(name, &w, 2),
                [color[1]; 4],
                "{name}: the write member"
            );
            drop((rw, w, command_buffer));
            println!("{name}: an argument buffer's read_write and write textures read and wrote");
        });
    }

    /// A kernel copies a texture member from one argument buffer to another, and the next
    /// dispatch reads the texture through the copy.
    #[test]
    fn every_device_reads_through_an_argument_buffer_the_gpu_wrote() {
        let Some(library) = library("ab_tier2") else {
            return;
        };
        each_device(Label::ArgumentTierGpuWritten, |name, _, device| {
            let copy = state(name, &device, &library, "ab_copy");
            let read = state(name, &device, &library, "ab_read");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = texture(name, &device, 1, 1, &TEXELS[..1]);
            let mut shared = Shared::new(&device);
            let from = shared.of(&device, &texture.gpu_resource_id().to_bits().to_le_bytes());
            let to = shared.of(&device, &[0; 8]);
            let out = shared.of(&device, &[0; 16]);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&copy).expect("a state");
            encoder.set_buffer(Some(&from), 0, 0).expect("from");
            encoder.set_buffer(Some(&to), 0, 1).expect("to");
            (encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: the copy: {error}"));
            encoder.set_compute_pipeline_state(&read).expect("a state");
            encoder.set_buffer(Some(&to), 0, 0).expect("held");
            encoder.set_buffer(Some(&out), 0, 1).expect("out");
            (encoder.use_resource(Resource::Texture(&texture), ResourceUsage::READ))
                .expect("a texture");
            (encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(float4s(&out, 1), [TEXELS[0]], "{name}");
            drop((texture, command_buffer));
            println!("{name}: a texture read through an argument buffer a kernel wrote");
        });
    }

    /// An argument buffer holds the resource ID of a texture view, and a kernel reads the view's
    /// texture through it. Once that has retired the view is made again as one of another texture:
    /// it has the ID the buffer holds, and the same dispatch reads the other texture's texel.
    #[test]
    fn every_device_reads_another_texture_through_the_held_id_of_a_retargeted_view() {
        let Some(library) = library("ab_tier2") else {
            return;
        };
        each_device(Label::ArgumentTierRetargeted, |name, _, device| {
            let read = state(name, &device, &library, "ab_read");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let from = texture(name, &device, 1, 1, &TEXELS[..1]);
            let onto = texture(name, &device, 1, 2, &TEXELS[1..2]);
            let (format, kind) = (PixelFormat::RGBA32Float, TextureType::Type2D);
            let view = (from.new_texture_view(format, kind, 0..1, 0..1, Some(3)))
                .unwrap_or_else(|error| panic!("{name}: a view: {error}"));
            let mut shared = Shared::new(&device);
            let held = shared.of(&device, &view.gpu_resource_id().to_bits().to_le_bytes());
            let out = shared.of(&device, &[0; 16]);
            let queue = device.new_command_queue(1).expect("a queue");
            let texel = |view: &Texture| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&read).expect("a state");
                encoder.set_buffer(Some(&held), 0, 0).expect("held");
                encoder.set_buffer(Some(&out), 0, 1).expect("out");
                (encoder.use_resource(Resource::Texture(view), ResourceUsage::READ))
                    .expect("a texture");
                (encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
                float4s(&out, 1)
            };
            assert_eq!(texel(&view), [TEXELS[0]], "{name}: the view as made");
            let again = (Texture::retarget_views(&[&view], &onto))
                .unwrap_or_else(|error| panic!("{name}: the view made again: {error}"));
            assert_eq!(
                again[0].gpu_resource_id().to_bits(),
                view.gpu_resource_id().to_bits(),
                "{name}: the ID"
            );
            drop((view, from));
            assert_eq!(texel(&again[0]), [TEXELS[1]], "{name}: the other's texel");
            println!("{name}: a held ID read another texture once its view was retargeted");
        });
    }

    /// An argument buffer in Private memory, which a blit filled from a Shared one: the kernel
    /// reads the texture through it.
    #[test]
    fn every_device_reads_through_a_private_argument_buffer() {
        let Some(library) = library("ab_tier2") else {
            return;
        };
        each_device(Label::ArgumentTierPrivate, |name, _, device| {
            let read = state(name, &device, &library, "ab_read");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = texture(name, &device, 1, 1, &TEXELS[1..2]);
            let mut shared = Shared::new(&device);
            let staged = shared.of(&device, &texture.gpu_resource_id().to_bits().to_le_bytes());
            let out = shared.of(&device, &[0; 16]);
            let private_block =
                (device.take_block(MemoryClass::Private, 256)).expect("a Private block");
            let held = (device.new_buffer(private_block.id, 0, 8, Some(0))).expect("a buffer");
            assert!(
                held.contents().is_none(),
                "{name}: a Private buffer the host reaches"
            );
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer
                .blit_command_encoder()
                .expect("a blit encoder");
            (blit.copy_from_buffer_to_buffer(&staged, 0, &held, 0, 8))
                .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            blit.end_encoding();
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&read).expect("a state");
            encoder.set_buffer(Some(&held), 0, 0).expect("held");
            encoder.set_buffer(Some(&out), 0, 1).expect("out");
            (encoder.use_resource(Resource::Texture(&texture), ResourceUsage::READ))
                .expect("a texture");
            (encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(float4s(&out, 1), [TEXELS[1]], "{name}");
            drop((texture, held, command_buffer));
            println!("{name}: a texture read through a Private argument buffer");
        });
    }

    /// The bound argument buffer holds the address of an array of four argument buffers, each
    /// holding a texture, and thread `g` reads texel (0, 0) of the texture of element `g`
    /// (`ab_indexed`).
    #[test]
    fn every_device_reads_the_texture_an_argument_buffer_a_pointer_member_reaches_holds() {
        let Some(library) = library("ab_tier2") else {
            return;
        };
        each_device(Label::ArgumentTierIndexed, |name, _, device| {
            let read = state(name, &device, &library, "ab_indexed");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let textures: Vec<Texture> = (TEXELS.iter().zip(1..))
                .map(|(texel, index)| texture(name, &device, 1, index, std::slice::from_ref(texel)))
                .collect();
            let mut shared = Shared::new(&device);
            let ids: Vec<u8> = (textures.iter())
                .flat_map(|t| t.gpu_resource_id().to_bits().to_le_bytes())
                .collect();
            let held = shared.of(&device, &ids);
            let table = shared.of(&device, &held.gpu_address().to_le_bytes());
            let out = shared.of(&device, &[0; 64]);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&read).expect("a state");
            encoder.set_buffer(Some(&table), 0, 0).expect("table");
            encoder.set_buffer(Some(&out), 0, 1).expect("out");
            (encoder.use_resource(Resource::Buffer(&held), ResourceUsage::READ))
                .expect("the held argument buffers");
            for texture in &textures {
                (encoder.use_resource(Resource::Texture(texture), ResourceUsage::READ))
                    .expect("a texture");
            }
            (encoder.dispatch_threadgroups([1, 1, 1], [4, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            assert_eq!(float4s(&out, 4), TEXELS, "{name}");
            drop((textures, command_buffer));
            println!("{name}: the textures argument buffers a pointer member reaches hold, read");
        });
    }

    /// Threads of `ab_pointers`' kernels, in two threadgroups.
    const THREADS: u32 = 64;

    /// The `count` words at the start of `buffer`, read once its writer completed.
    fn words<T: Copy>(buffer: &Buffer, count: usize) -> Vec<T> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the work that wrote the buffer completed, and its writes reach the host; the
        // buffer holds at least `count` words of `T`, at its start, which is 256-byte aligned.
        unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<T>(), count) }.to_vec()
    }

    /// The bytes of `values`.
    fn u32_bytes(values: impl IntoIterator<Item = u32>) -> Vec<u8> {
        values.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    /// One dispatch of `state` over [`THREADS`] threads, with `bound` at buffer indices 0 and 1
    /// and `used` made resident (`useResource`, read).
    fn dispatch(
        name: &str,
        device: &Device,
        state: &ComputePipelineState,
        bound: [&Buffer; 2],
        used: &[&Buffer],
    ) {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(state).expect("a state");
        for (index, buffer) in (0..).zip(bound) {
            encoder
                .set_buffer(Some(buffer), 0, index)
                .expect("a buffer");
        }
        for buffer in used {
            (encoder.use_resource(Resource::Buffer(buffer), ResourceUsage::READ))
                .expect("a buffer");
        }
        (encoder.dispatch_threadgroups([2, 1, 1], [THREADS / 2, 1, 1]))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// An argument buffer whose two pointer members, as an argument encoder writes them at index
    /// 0, hold the addresses of two buffers, the second 16 bytes past its buffer's start: thread
    /// `i` stores `a[i] + b[i]` (`ab_sum`).
    #[test]
    fn every_device_sums_the_buffers_an_argument_buffers_pointer_members_reach() {
        let Some(library) = library("ab_pointers") else {
            return;
        };
        each_device(Label::ArgumentTierPointerMembers, |name, _, device| {
            let sum = state(name, &device, &library, "ab_sum");
            let mut shared = Shared::new(&device);
            let a = shared.of(&device, &u32_bytes((0..THREADS).map(|k| 0x1000 + k)));
            let b = shared.of(
                &device,
                &u32_bytes((0..THREADS + 4).map(|k| 0x7000_0000 + 3 * k)),
            );
            let members: Vec<u8> = [a.gpu_address(), b.gpu_address() + 16]
                .iter()
                .flat_map(|address| address.to_le_bytes())
                .collect();
            let args = shared.of(&device, &members);
            let out = shared.of(&device, &u32_bytes((0..THREADS).map(|_| 0)));
            dispatch(name, &device, &sum, [&args, &out], &[&a, &b]);
            let want: Vec<u32> = (0..THREADS)
                .map(|i| (0x1000 + i) + (0x7000_0000 + 3 * (4 + i)))
                .collect();
            assert_eq!(words::<u32>(&out, THREADS as usize), want, "{name}");
            println!("{name}: two buffers summed through an argument buffer's pointer members");
        });
    }

    /// A constant buffer whose bytes hold a buffer's `gpuAddress` plus 8, as the CPU wrote it:
    /// thread `i` stores the word `i` past that address (`ab_address`).
    #[test]
    fn every_device_reads_a_buffer_through_a_gpu_address_the_cpu_wrote() {
        let Some(library) = library("ab_pointers") else {
            return;
        };
        each_device(Label::ArgumentTierStoredAddress, |name, _, device| {
            let read = state(name, &device, &library, "ab_address");
            let mut shared = Shared::new(&device);
            let read_from = shared.of(
                &device,
                &u32_bytes((0..THREADS + 2).map(|k| 0xA000_0000 | k)),
            );
            let held = shared.of(&device, &(read_from.gpu_address() + 8).to_le_bytes());
            let out = shared.of(&device, &u32_bytes((0..THREADS).map(|_| 0)));
            dispatch(name, &device, &read, [&held, &out], &[&read_from]);
            let want: Vec<u32> = (0..THREADS).map(|i| 0xA000_0000 | (2 + i)).collect();
            assert_eq!(words::<u32>(&out, THREADS as usize), want, "{name}");
            println!("{name}: a buffer read through a gpuAddress the CPU wrote");
        });
    }

    /// A GPU hazard (`m2v_gpu_hazards`, docs/VALIDATION.md; a CPU device runs it always): a read
    /// of freed memory where the runtime frees an idle allocation under work in flight. A Shared
    /// buffer of 17 MiB, in an allocation of its own, is read only by address, through a constant
    /// buffer whose bytes the CPU wrote (`ab_address`), by a command buffer that waits on an event
    /// first and names nothing of it. Its block's last handle drops right after the commit, and
    /// the event is set past twice the idle age. The allocation's free waits for that command
    /// buffer (`crate::reaching`): it completes with no error, and the read sees the bytes the
    /// buffer held.
    #[cfg(any(m2v_cpu_icd, all(m2v_gpu, m2v_gpu_hazards)))]
    #[test]
    fn every_device_keeps_memory_read_by_address_alone_past_its_release_until_the_read_retires() {
        use crate::tests::command::on_device::shared_event;
        use crate::tests::labels::Label;
        const LEN: u64 = 17 << 20;
        let Some(library) = library("ab_pointers") else {
            return;
        };
        each_device(Label::ArgumentTierIdleFree, |name, _, device| {
            let read = state(name, &device, &library, "ab_address");
            let block = (device.take_block(MemoryClass::Shared, LEN)).expect("a block of its own");
            let far = (device.new_buffer(block.id, 0, LEN, Some(0))).expect("its buffer");
            let bytes = u32_bytes((0..THREADS + 2).map(|k| 0xA000_0000 | k));
            let contents = far.contents().expect("a Shared buffer");
            // SAFETY: the range lies in the buffer, which is alive, and no GPU work uses it.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len())
            };
            let start = far.gpu_address();
            let mut shared = Shared::new(&device);
            let held = shared.of(&device, &(start + 8).to_le_bytes());
            let out = shared.of(&device, &u32_bytes((0..THREADS).map(|_| 0)));
            let event = shared_event(&device);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&read).expect("a state");
            encoder.set_buffer(Some(&held), 0, 0).expect("held");
            encoder.set_buffer(Some(&out), 0, 1).expect("out");
            (encoder.dispatch_threadgroups([2, 1, 1], [THREADS / 2, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            drop((far, block));
            println!(
                "{name}: the buffer at {start:#x}..{:#x} released",
                start + LEN
            );
            std::thread::sleep(std::time::Duration::from_nanos(
                2 * crate::memory::IDLE_AGE_NANOS,
            ));
            crate::tests::command::on_device::pass_events(&device, crate::memory::IDLE_EVENTS);
            event.set_signaled_value(1);
            finished(name, &command_buffer);
            assert_eq!(device.loss(), None, "{name}: the device");
            assert_eq!(
                command_buffer.error(),
                None,
                "{name}: the reading command buffer"
            );
            let want: Vec<u32> = (0..THREADS).map(|i| 0xA000_0000 | (2 + i)).collect();
            assert_eq!(
                words::<u32>(&out, THREADS as usize),
                want,
                "{name}: the bytes it held"
            );
        });
    }

    /// Records on `queue`, uncommitted, a command buffer that may reach past what it keeps
    /// (`crate::command::Gpu::unbound`): it waits for `event` to reach 1, then
    /// [`reach_by_address`], whose buffer it returns beside it.
    fn reaching(
        name: &str,
        device: &Device,
        read: &ComputePipelineState,
        queue: &CommandQueue,
        event: &SharedEvent,
    ) -> (CommandBuffer, Buffer) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
        let out = reach_by_address(name, device, read, &command_buffer);
        (command_buffer, out)
    }

    /// Encodes in `command_buffer` a dispatch of `read`, `ab_address`'s state, that reads a buffer
    /// through a `gpuAddress` the CPU wrote, which no encoder call names, so the command buffer
    /// may reach past what it keeps (`crate::command::Gpu::unbound`). Returns the buffer it
    /// writes, `ab_address`'s answer once it completes ([`read_by_address`]).
    pub(crate) fn reach_by_address(
        name: &str,
        device: &Device,
        read: &ComputePipelineState,
        command_buffer: &CommandBuffer,
    ) -> Buffer {
        let mut shared = Shared::new(device);
        let read_from = shared.of(
            device,
            &u32_bytes((0..THREADS + 2).map(|k| 0xA000_0000 | k)),
        );
        read_at(
            name,
            device,
            read,
            command_buffer,
            &mut shared,
            read_from.gpu_address() + 8,
        )
    }

    /// Encodes in `command_buffer` a dispatch of `read`, `ab_address`'s state, that reads the
    /// [`THREADS`] words at device address `address`, which the program wrote into a buffer and no
    /// encoder call names, so the command buffer may reach past what it keeps
    /// (`crate::command::Gpu::unbound`). Returns the buffer it writes the words to.
    pub(crate) fn read_through(
        name: &str,
        device: &Device,
        read: &ComputePipelineState,
        command_buffer: &CommandBuffer,
        address: u64,
    ) -> Buffer {
        let mut shared = Shared::new(device);
        read_at(name, device, read, command_buffer, &mut shared, address)
    }

    /// [`read_through`], its two buffers placed in `shared`.
    fn read_at(
        name: &str,
        device: &Device,
        read: &ComputePipelineState,
        command_buffer: &CommandBuffer,
        shared: &mut Shared,
        address: u64,
    ) -> Buffer {
        let held = shared.of(device, &address.to_le_bytes());
        let out = shared.of(device, &u32_bytes((0..THREADS).map(|_| 0)));
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(read).expect("a state");
        encoder.set_buffer(Some(&held), 0, 0).expect("held");
        encoder.set_buffer(Some(&out), 0, 1).expect("out");
        (encoder.dispatch_threadgroups([2, 1, 1], [THREADS / 2, 1, 1]))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
        out
    }

    /// Encodes in `command_buffer` a dispatch of `read`, `ab_tier2`'s `ab_read` state, that reads
    /// texel (0, 0) of the texture whose resource ID's bits are `id`, which the program wrote into
    /// an argument buffer and no encoder call names, so the command buffer may reach past what it
    /// keeps (`crate::command::Gpu::unbound`). Returns the buffer it writes the texel to.
    pub(crate) fn read_texture_through(
        name: &str,
        device: &Device,
        read: &ComputePipelineState,
        command_buffer: &CommandBuffer,
        id: u64,
    ) -> Buffer {
        let mut shared = Shared::new(device);
        let held = shared.of(device, &id.to_le_bytes());
        let out = shared.of(device, &[0; 16]);
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(read).expect("a state");
        encoder.set_buffer(Some(&held), 0, 0).expect("held");
        encoder.set_buffer(Some(&out), 0, 1).expect("out");
        (encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1]))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
        out
    }

    /// What [`reaching`]'s command buffer writes, once it completed.
    fn read_by_address(name: &str, command_buffer: &CommandBuffer, out: &Buffer) {
        assert_eq!(
            command_buffer.error(),
            None,
            "{name}: the reading command buffer"
        );
        let want: Vec<u32> = (0..THREADS).map(|i| 0xA000_0000 | (2 + i)).collect();
        assert_eq!(
            words::<u32>(out, THREADS as usize),
            want,
            "{name}: the read"
        );
    }

    /// Sets an event to 1 as it drops, at a test's end or in its panic, so a command buffer held
    /// at a wait for that value completes and the device's teardown does not wait for it.
    struct Unblock<'a>(&'a SharedEvent);

    impl Drop for Unblock<'_> {
        fn drop(&mut self) {
            self.0.set_signaled_value(1);
        }
    }

    /// A texture at index 1 and a 17 MiB Shared block, an allocation of its own, with that
    /// allocation's number and length; a command buffer completed after them carries and retires
    /// what their making left in flight.
    fn released(name: &str, device: &Device, queue: &CommandQueue) -> (Texture, Block, u64, u64) {
        const LEN: u64 = 17 << 20;
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 2, 2);
        d.usage = TextureUsage::SHADER_READ;
        let texture =
            (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
        let block = (device.take_block(MemoryClass::Shared, LEN)).expect("a block of its own");
        let allocation = block.allocation;
        let len = (device
            .core()
            .pool
            .allocations(MemoryClass::Shared)
            .into_iter())
        .find(|&(id, ..)| id == allocation)
        .map(|(_, len, ..)| len)
        .expect("the block's allocation");
        let settle = queue.command_buffer().expect("a command buffer");
        settle.commit().expect("a commit");
        finished(name, &settle);
        (texture, block, allocation.get(), len)
    }

    /// Whether the pool still holds Shared allocation `allocation`, once the block-maker thread
    /// was asked to free every idle allocation whose wait is over and answered.
    fn kept(name: &str, device: &Device, allocation: u64) -> bool {
        use crate::tests::command::on_device::PATIENCE;
        let pool = &device.core().pool;
        assert!(
            pool.free_idle_now(std::time::Instant::now() + PATIENCE),
            "{name}: the block-maker thread's answer"
        );
        (pool.allocations(MemoryClass::Shared).iter()).any(|&(id, ..)| id.get() == allocation)
    }

    /// A release under work committed before it that may reach past what it keeps waits for that
    /// work (`crate::reaching`): a command buffer that waits on an event and then reads a
    /// buffer through a stored address ([`reaching`]), committed before the last handles of a
    /// 17 MiB Shared block (an allocation of its own) and of a texture at an index drop, holds
    /// both, though it names neither. Past twice the idle age and the idle events the allocation is
    /// not freed, the
    /// descriptor-slot gauge counts the index and `releases_waiting` counts what waits; once the
    /// event is set and the command buffer retires, the allocation is freed and the gauge no
    /// longer counts the index. The reaper thread is held from before the releases until then, so
    /// the index's vacating waits on the block-maker thread alone; the texture's image, handed to
    /// the held reaper, still counts in `releases_waiting`, which falls once the reaper goes on
    /// and frees it.
    #[test]
    fn every_device_holds_a_release_until_the_work_committed_before_it_retires() {
        use crate::tests::command::on_device::{shared_event, within};
        let Some(library) = library("ab_pointers") else {
            return;
        };
        each_device(Label::ArgumentTierHeldRelease, |name, _, device| {
            let counters = device.counters();
            let read = state(name, &device, &library, "ab_address");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(2).expect("a queue");
            let (texture, block, ..) = released(name, &device, &queue);
            let event = shared_event(&device);
            let (command_buffer, out) = reaching(name, &device, &read, &queue, &event);
            command_buffer.commit().expect("a commit");
            assert_eq!(
                device.core().pool.reaching.in_flight(),
                1,
                "{name}: the command buffer in flight that reaches past what it keeps"
            );
            // The reaper holds at this job until `resume` drops, at the end or in a panic.
            let (resume, parked) = std::sync::mpsc::channel::<()>();
            (device.core().reaper).give(crate::reaper::Job::Teardown(Box::new(
                move |_: &std::sync::Arc<crate::device::Core>| {
                    let _ = parked.recv();
                },
            )));
            let freed = counters.metrics().allocations_freed;
            drop((texture, block));
            std::thread::sleep(std::time::Duration::from_nanos(
                2 * crate::memory::IDLE_AGE_NANOS,
            ));
            crate::tests::command::on_device::pass_events(&device, crate::memory::IDLE_EVENTS);
            let (held, waiting, slots) = (
                counters.metrics().allocations_freed,
                counters.gauges().releases_waiting,
                counters.gauges().descriptor_slots,
            );
            event.set_signaled_value(1);
            finished(name, &command_buffer);
            read_by_address(name, &command_buffer, &out);
            assert_eq!(held, freed, "{name}: an allocation freed under the work");
            assert!(waiting >= 1, "{name}: {waiting} releases waiting");
            assert_eq!(slots, 1, "{name}: the index under the work");
            within("the releases once the work retired", || {
                counters.metrics().allocations_freed > freed
                    && counters.gauges().descriptor_slots == 0
            });
            let unfreed = counters.gauges().releases_waiting;
            assert!(
                unfreed >= 1,
                "{name}: {unfreed} releases waiting with the reaper held"
            );
            drop(resume);
            within("the reaper's frees", || {
                counters.gauges().releases_waiting == 0
            });
            println!("{name}: {waiting} releases held under the work, then gone");
        });
    }

    /// A command buffer committed and held unsubmitted, and the releases behind it, are counted:
    /// one that waits on an event no one has set and then reads a buffer through a stored address
    /// ([`reaching`]) is committed, and `Gauges::unsubmitted_command_buffers` reads 1 while it
    /// waits. The last handles of a texture at an index and of a 17 MiB Shared block then drop:
    /// the texture's releases wait behind it, which `Gauges::releases_behind_unsubmitted` counts.
    /// After 100 ms the event is set; once the command buffer retires, both gauges read 0, and
    /// `Metrics::longest_unsubmitted_nanos` is at least those 100 ms.
    #[test]
    fn every_device_counts_a_command_buffer_held_unsubmitted_and_the_releases_behind_it() {
        use crate::tests::command::on_device::{shared_event, within};
        let Some(library) = library("ab_pointers") else {
            return;
        };
        each_device(Label::ArgumentTierUnsubmitted, |name, _, device| {
            let counters = device.counters();
            let read = state(name, &device, &library, "ab_address");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(2).expect("a queue");
            let (texture, block, ..) = released(name, &device, &queue);
            let event = shared_event(&device);
            let (command_buffer, out) = reaching(name, &device, &read, &queue, &event);
            within("nothing unsubmitted before the commit", || {
                counters.gauges().unsubmitted_command_buffers == 0
            });
            command_buffer.commit().expect("a commit");
            within("the command buffer held unsubmitted", || {
                counters.gauges().unsubmitted_command_buffers == 1
            });
            drop((texture, block));
            within("the releases behind it", || {
                counters.gauges().releases_behind_unsubmitted >= 1
            });
            let behind = counters.gauges().releases_behind_unsubmitted;
            std::thread::sleep(std::time::Duration::from_millis(100));
            event.set_signaled_value(1);
            finished(name, &command_buffer);
            read_by_address(name, &command_buffer, &out);
            within("none held unsubmitted and none behind", || {
                let gauges = counters.gauges();
                gauges.unsubmitted_command_buffers == 0 && gauges.releases_behind_unsubmitted == 0
            });
            let longest = counters.metrics().longest_unsubmitted_nanos;
            println!(
                "{name}: 1 command buffer held unsubmitted, {behind} releases behind it, the \
                 longest held {longest} ns"
            );
            assert!(
                longest >= 100_000_000,
                "{name}: the longest held unsubmitted {longest} ns, under the 100 ms it waited"
            );
        });
    }

    /// A release waits for no command buffer in flight that cannot reach what it frees
    /// (`crate::reaching`). A command buffer that only waits on an event keeps nothing and
    /// runs no pipeline. It is committed before the last handles drop of a 17 MiB Shared block (an
    /// allocation of its own) and of a texture at an index. With the event unset, an ask to free
    /// every idle allocation now frees the block's allocation, and the index is vacated: the
    /// Shared allocation bytes and the descriptor-slot gauges fall while the command buffer is
    /// still held, and the reaper then frees the texture's image. Then the event is set and the
    /// command buffer completes. The block-maker thread's makes ahead of need are held while the
    /// gauges are compared (`crate::memory::Pool::hold_ahead`), so the Shared bytes move by the
    /// block's allocation alone.
    #[test]
    fn every_device_frees_a_release_under_work_that_cannot_reach_it() {
        use crate::tests::command::on_device::{shared_event, within};
        each_device(Label::ArgumentTierUnreachedRelease, |name, _, device| {
            let counters = device.counters();
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(2).expect("a queue");
            let (texture, block, allocation, len) = released(name, &device, &queue);
            let event = shared_event(&device);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(event.as_event(), 1)).expect("a wait");
            command_buffer.commit().expect("a commit");
            let unblock = Unblock(&event);
            assert_eq!(
                device.core().pool.reaching.in_flight(),
                0,
                "{name}: a command buffer in flight that reaches past what it keeps"
            );
            let ahead = device.core().pool.hold_ahead();
            let before = counters.gauges();
            drop((texture, block));
            let kept = kept(name, &device, allocation);
            let after = counters.gauges();
            let status = command_buffer.status();
            assert!(
                !matches!(
                    status,
                    CommandBufferStatus::Completed | CommandBufferStatus::Error
                ),
                "{name}: the command buffer is held at its wait: {status:?}"
            );
            assert!(
                !kept,
                "{name}: the block's allocation is freed under work that cannot reach it"
            );
            assert_eq!(
                (after.shared_allocation_bytes, after.descriptor_slots),
                (
                    before.shared_allocation_bytes - len,
                    before.descriptor_slots - 1
                ),
                "{name}: the Shared allocation bytes and the descriptor slots under the held work"
            );
            drop(ahead);
            within("the reaper's free of the image", || {
                let gauges = counters.gauges();
                gauges.releases_waiting == 0 && gauges.textures < before.textures
            });
            drop(unblock);
            finished(name, &command_buffer);
            println!("{name}: a release freed under work that cannot reach it");
        });
    }

    /// A release waits for the command buffers committed before it that may reach past what they
    /// keep, and for no other (`crate::reaching`). On one queue a command buffer that only
    /// waits on an event is committed; on another, after it, one that waits on a second event and
    /// then reads a buffer through a stored address ([`reaching`]). The last handles of a 17 MiB
    /// Shared block (an allocation of its own) and of a texture at an index then drop. With both
    /// events unset, an ask to free every idle allocation now leaves the block's allocation and
    /// the index: the reading command buffer may reach either. Once the second event is set and
    /// that command buffer completes, the allocation is freed and the index vacated (the gauges
    /// fall) while the first is still held at its wait. The reading command buffer's buffers take
    /// a Shared block in the device's first unit, so the class holds no wholly free unit and the
    /// block-maker thread would make one ahead of need, beside the test's gauge readings: its
    /// makes ahead of need are held from before that take until the Shared bytes are compared
    /// (`crate::memory::Pool::hold_ahead`), so they move by the block's allocation alone.
    #[test]
    fn every_device_holds_a_release_for_the_reaching_work_committed_before_it_alone() {
        use crate::tests::command::on_device::{shared_event, within};
        let Some(library) = library("ab_pointers") else {
            return;
        };
        each_device(Label::ArgumentTierReachingRelease, |name, _, device| {
            let counters = device.counters();
            let read = state(name, &device, &library, "ab_address");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (first_queue, second_queue) = (
                device.new_command_queue(1).expect("a queue"),
                device.new_command_queue(2).expect("a queue"),
            );
            let (texture, block, allocation, len) = released(name, &device, &second_queue);
            let (first_event, second_event) = (shared_event(&device), shared_event(&device));
            let first = first_queue.command_buffer().expect("a command buffer");
            (first.encode_wait_for_event(first_event.as_event(), 1)).expect("a wait");
            first.commit().expect("a commit");
            let first_unblock = Unblock(&first_event);
            let ahead = device.core().pool.hold_ahead();
            let (second, out) = reaching(name, &device, &read, &second_queue, &second_event);
            second.commit().expect("a commit");
            let second_unblock = Unblock(&second_event);
            assert!(
                !device.core().pool.stocked(MemoryClass::Shared),
                "{name}: the reading buffers' take left no wholly free Shared unit"
            );
            let before = counters.gauges();
            drop((texture, block));
            assert!(
                kept(name, &device, allocation),
                "{name}: the block's allocation is freed under work that may reach it"
            );
            assert_eq!(
                counters.gauges().descriptor_slots,
                before.descriptor_slots,
                "{name}: the index under work that may reach it"
            );
            drop(second_unblock);
            finished(name, &second);
            read_by_address(name, &second, &out);
            within("the releases once the reaching work retired", || {
                !kept(name, &device, allocation)
                    && counters.gauges().descriptor_slots + 1 == before.descriptor_slots
            });
            let after = counters.gauges();
            let status = first.status();
            assert!(
                !matches!(
                    status,
                    CommandBufferStatus::Completed | CommandBufferStatus::Error
                ),
                "{name}: the first command buffer is held at its wait: {status:?}"
            );
            assert_eq!(
                after.shared_allocation_bytes + len,
                before.shared_allocation_bytes,
                "{name}: the Shared allocation bytes under the held work"
            );
            drop(ahead);
            drop(first_unblock);
            finished(name, &first);
            println!("{name}: a release held for the reaching work alone");
        });
    }

    /// A release waits for no command buffer committed after it (`crate::reaching`): a
    /// texture at an index is released under a command buffer that may reach past what it keeps
    /// ([`reaching`]), which waits on an event; the event is then set, and that command buffer
    /// completes. A second such command buffer, committed after, is held between its close and
    /// its submission by its scheduled handler, so the last submission made is the second's and
    /// cannot complete. The release's mark then answers a submission already complete, the
    /// first's, and the texture goes while the second is held. The order is forced: the first
    /// goes only once the event is set, the second is committed only once the first completed,
    /// and both checks run while the second's handler waits.
    #[test]
    fn every_device_frees_a_release_whose_own_commits_completed_under_a_later_submission() {
        use crate::tests::command::on_device::{shared_event, within, PATIENCE};
        let Some(library) = library("ab_pointers") else {
            return;
        };
        each_device(Label::ArgumentTierReleaseBeforeLater, |name, _, device| {
            let (counters, core) = (device.counters(), device.core());
            let read = state(name, &device, &library, "ab_address");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 2, 2);
            d.usage = TextureUsage::SHADER_READ;
            let texture =
                (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            let event = shared_event(&device);
            let queue = device.new_command_queue(2).expect("a queue");
            let (first, first_out) = reaching(name, &device, &read, &queue, &event);
            first.commit().expect("a commit");
            let (list, noted) = (&core.pool.reaching, core.pool.reaching.noted());
            let live = counters.gauges().textures;
            drop(texture);
            let waiting = counters.gauges().releases_waiting;
            assert!(waiting >= 1, "{name}: {waiting} releases waiting");
            assert!(
                !list.over(noted) && list.unsubmitted(noted),
                "{name}: the wait before its commit went"
            );
            event.set_signaled_value(1);
            finished(name, &first);
            read_by_address(name, &first, &first_out);
            // The second's scheduled handler holds the submit thread past its close until `go`
            // drops.
            let (entered, inside) = std::sync::mpsc::channel::<()>();
            let (go, held) = std::sync::mpsc::channel::<()>();
            let (second, second_out) = reaching(name, &device, &read, &queue, &event);
            (second.add_scheduled_handler(move |_| {
                let _ = entered.send(());
                let _ = held.recv();
            }))
            .expect("a scheduled handler");
            second.commit().expect("a commit");
            (inside.recv_timeout(PATIENCE)).expect("the second's scheduled handler");
            assert!(
                list.over(noted) && !list.over(list.noted()),
                "{name}: the wait over, with the second in flight"
            );
            within("the release under the later submission", || {
                let gauges = counters.gauges();
                gauges.releases_waiting == 0 && gauges.textures < live
            });
            drop(go);
            finished(name, &second);
            read_by_address(name, &second, &second_out);
            println!("{name}: {waiting} releases gone under a later submission");
        });
    }

    /// A slot pointer converted to an integer: thread `i` stores the address of element `i` of
    /// buffer 0, bound 16 bytes past its buffer's start, and increments the element through the
    /// same pointer (`ab_slot_address`). The address is the buffer's `gpuAddress` plus 16 plus
    /// `4 i`.
    #[test]
    fn every_device_answers_a_slot_pointer_converted_to_an_integer_as_its_gpu_address() {
        let Some(library) = library("ab_pointers") else {
            return;
        };
        each_device(Label::ArgumentTierSlotAddress, |name, _, device| {
            let convert = state(name, &device, &library, "ab_slot_address");
            let mut shared = Shared::new(&device);
            let elements: Vec<u32> = (0..THREADS + 4).map(|k| 0x500 + 7 * k).collect();
            let buf = shared.of(&device, &u32_bytes(elements.iter().copied()));
            let out = shared.of(&device, &vec![0; 8 * THREADS as usize]);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder
                .set_compute_pipeline_state(&convert)
                .expect("a state");
            encoder.set_buffer(Some(&buf), 16, 0).expect("buf");
            encoder.set_buffer(Some(&out), 0, 1).expect("out");
            (encoder.dispatch_threadgroups([2, 1, 1], [THREADS / 2, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let want: Vec<u64> = (0..u64::from(THREADS))
                .map(|i| buf.gpu_address() + 16 + 4 * i)
                .collect();
            assert_eq!(
                words::<u64>(&out, THREADS as usize),
                want,
                "{name}: the addresses"
            );
            let mut incremented = elements.clone();
            for e in &mut incremented[4..] {
                *e += 1;
            }
            assert_eq!(
                words::<u32>(&buf, elements.len()),
                incremented,
                "{name}: the elements"
            );
            println!("{name}: a slot pointer converted to an integer is its gpuAddress");
        });
    }
}
