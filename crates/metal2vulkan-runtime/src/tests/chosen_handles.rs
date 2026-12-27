//! A texture or sampler a kernel chooses at run time among bound ones, an argument buffer's and
//! ones its source states, on every device of the cfg's kind.
//!
//! Each kernel of `engine/argument_buffer_or_bound` (a `select` or `phi` of a bound handle and an
//! argument buffer's), `engine/argument_buffer_indices` (two run-time indices to one texture of an
//! argument buffer), `engine/argument_buffer_locals` (handles kept in the function's own arrays and
//! structs) and `engine/handle_array_choices` (an element of one of two array arguments) runs once
//! per choice, and those of `engine/handles_kept_in_memory` (a sampler and textures read back from the
//! thread's own memory, and textures of the arguments stored in a buffer) once. Every texture is two texels wide and of a red of its own, and every sampler is
//! nearest, repeating or clamped to the edge, so each answer names the texture, the texel and the
//! sampler that gave it. A chosen write with a texture bound that only its slot can write, through
//! its storage alias, is refused at the dispatch.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{library, put, Buffers};
    use crate::{
        Buffer, ComputePipelineDescriptor, Device, DispatchType, Error, FunctionDescriptor, Gap,
        HostBytes, IndexClass, Library, PixelFormat, Region, Resource, ResourceUsage,
        SamplerAddressMode, SamplerDescriptor, SamplerState, StageSource, StorageElementCase,
        StorageMode, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::error::{ArgumentBufferCause, Cause};
    use metal2vulkan_devtools::engine_dir;

    /// The threads of a dispatch.
    const THREADS: usize = 4;
    /// The index of the first sampled texture: past every index a sampler takes, so that a handle
    /// of a texture made as a sampler's is names another texture.
    const FIRST: u32 = 5000;
    /// The sampled textures, at the indices from `FIRST`, the written ones, at the two after them,
    /// and the one of an 8-bit format each run of a chosen write makes, at the next.
    const TEXTURES: u32 = 8;
    const EIGHT_BIT: u32 = FIRST + TEXTURES + 2;
    /// The indices of the repeating sampler, the clamped one, and the one a source states.
    const REPEATS: u32 = 1;
    const CLAMPS: u32 = 2;
    const STATED: u32 = 3;

    /// The red of texel `x` of texture `n`, in codes.
    fn red(n: usize, x: usize) -> f32 {
        (n * 20 + x * 10 + 5) as f32
    }

    /// The device, what every kernel reads, and the queue.
    struct Bench<'a> {
        name: &'a str,
        device: Device,
        queue: crate::CommandQueue,
        textures: Vec<Texture>,
        written: [Texture; 2],
        repeats: SamplerState,
        clamps: SamplerState,
        buffers: Buffers,
    }

    /// One kernel's bindings: buffers from index 0, textures and samplers by slot.
    struct Bound<'a> {
        buffers: Vec<Vec<u8>>,
        textures: Vec<(u32, &'a Texture)>,
        samplers: Vec<(u32, &'a SamplerState)>,
    }

    fn texture(name: &str, device: &Device, index: u32, d: &TextureDescriptor) -> Texture {
        (device.new_texture(d, Some(index)))
            .unwrap_or_else(|error| panic!("{name}: texture {index}: {error}"))
    }

    fn whole(width: u32) -> Region {
        Region {
            origin: [0; 3],
            size: [width, 1, 1],
        }
    }

    fn words(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn ids(values: &[u64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    impl<'a> Bench<'a> {
        fn new(name: &'a str, device: Device) -> Bench<'a> {
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 2, 1);
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Shared;
            let textures: Vec<Texture> = (0..TEXTURES)
                .map(|n| {
                    let t = texture(name, &device, FIRST + n, &d);
                    let bytes: Vec<u8> = (0..2)
                        .flat_map(|x| [red(n as usize, x) as u8, 0, 0, 255])
                        .collect();
                    put(&t, 0, 0, &bytes);
                    t
                })
                .collect();
            let mut d = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::RGBA32Float,
                THREADS as u32,
                1,
            );
            d.usage = TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Shared;
            let written = [0, 1].map(|k| texture(name, &device, FIRST + TEXTURES + k, &d));
            let sampler = |mode, index| {
                let mut d = SamplerDescriptor::new();
                d.s_address_mode = mode;
                d.t_address_mode = mode;
                (device.new_sampler_state(&d, index))
                    .unwrap_or_else(|error| panic!("{name}: sampler {index}: {error}"))
            };
            Bench {
                name,
                repeats: sampler(SamplerAddressMode::Repeat, REPEATS),
                clamps: sampler(SamplerAddressMode::ClampToEdge, CLAMPS),
                buffers: Buffers::sized(&device, 1 << 20),
                queue: device.new_command_queue(1).expect("a queue"),
                textures,
                written,
                device,
            }
        }

        /// The resource ID of texture `n`.
        fn id(&self, n: usize) -> u64 {
            self.textures[n].gpu_resource_id().to_bits()
        }

        /// Run kernel `entry` with `bound`, its answers in a buffer after the bound ones, and give
        /// each thread's red.
        fn run(&mut self, functions: &Library, entry: &str, bound: &Bound<'_>) -> Vec<f32> {
            self.answer(functions, entry, bound)
                .unwrap_or_else(|error| panic!("{}: {entry}: {error}", self.name))
        }

        /// [`run`](Self::run), or what the dispatch is refused with.
        fn answer(
            &mut self,
            functions: &Library,
            entry: &str,
            bound: &Bound<'_>,
        ) -> Result<Vec<f32>, Error> {
            let answers = self.answers(functions, entry, bound)?;
            Ok(answers.iter().map(|a| f32::from_bits(a[0])).collect())
        }

        /// The words of each thread's answer, or what the dispatch is refused with.
        fn answers(
            &mut self,
            functions: &Library,
            entry: &str,
            bound: &Bound<'_>,
        ) -> Result<Vec<[u32; 4]>, Error> {
            let name = self.name;
            let function = functions.function(entry).expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (self
                .device
                .new_compute_pipeline_state(&descriptor, |stated| Ok(vec![STATED; stated.len()])))
            .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"));
            let mut inputs: Vec<Buffer> = (bound.buffers.iter())
                .map(|bytes| self.buffers.of(&self.device, bytes))
                .collect();
            inputs.push(self.buffers.of(&self.device, &[0; 16 * THREADS]));
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let ok =
                |r: Result<(), Error>| r.unwrap_or_else(|error| panic!("{name}: {entry}: {error}"));
            ok(encoder.set_compute_pipeline_state(&state));
            for (index, buffer) in inputs.iter().enumerate() {
                ok(encoder.set_buffer(Some(buffer), 0, index as u32));
            }
            for (slot, t) in &bound.textures {
                ok(encoder.set_texture(Some(t), *slot));
            }
            for (slot, s) in &bound.samplers {
                ok(encoder.set_sampler_state(Some(s), *slot));
            }
            for t in &self.textures {
                ok(encoder.use_resource(Resource::Texture(t), ResourceUsage::READ));
            }
            for t in &self.written {
                ok(encoder.use_resource(Resource::Texture(t), ResourceUsage::WRITE));
            }
            let dispatched =
                encoder.dispatch_threads([THREADS as u32, 1, 1], [THREADS as u32, 1, 1]);
            encoder.end_encoding();
            dispatched?;
            ran(name, &command_buffer);
            let out = inputs.last().expect("the answers");
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds `THREADS` answers, is alive, and its work has completed.
            let answers = unsafe {
                std::slice::from_raw_parts(contents.as_ptr().cast::<[u32; 4]>(), THREADS)
            };
            Ok(answers.to_vec())
        }
    }

    /// The answers of a read of texture `n` at texel `gid & 1`, in reds of 0 to 1.
    fn read_of(n: usize) -> Vec<f32> {
        (0..THREADS).map(|g| red(n, g & 1) / 255.0).collect()
    }

    /// The answers of a sample of texture `n` at `x = gid / 2`: the texels in turn through a
    /// repeating sampler, the last one past the edge through a clamped one.
    fn sample_of(n: usize, repeats: bool) -> Vec<f32> {
        (0..THREADS)
            .map(|g| red(n, if repeats { g & 1 } else { g.min(1) }) / 255.0)
            .collect()
    }

    fn sum(answers: &[Vec<f32>]) -> Vec<f32> {
        (0..THREADS)
            .map(|g| answers.iter().map(|a| a[g]).sum())
            .collect()
    }

    fn close(what: &str, got: &[f32], want: &[f32]) {
        let alike = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-3);
        assert!(
            alike && got.len() == want.len(),
            "{what}: {got:?}, not {want:?}"
        );
    }

    #[test]
    fn every_device_reads_the_handle_a_kernel_chose() {
        let file = |stem: &str| library(&engine_dir().join(format!("{stem}.ll")));
        let (or_bound, indices, locals, arrays, in_memory) = (
            file("argument_buffer_or_bound"),
            file("argument_buffer_indices"),
            file("argument_buffer_locals"),
            file("handle_array_choices"),
            file("handles_kept_in_memory"),
        );
        each_device(|name, _, device| {
            let _grants = [
                (IndexClass::Texture, FIRST, TEXTURES + 3),
                (IndexClass::Sampler, 1, 3),
            ]
            .map(|(class, at, n)| {
                (device.grant_indices(class, at, n))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            let mut b = Bench::new(name, device);
            beside_bound(&mut b, &or_bound);
            beside_alias(&mut b, &or_bound);
            two_indices(&mut b, &indices);
            kept(&mut b, &locals);
            of_arrays(&mut b, &arrays);
            kept_in_memory(&mut b, &in_memory);
            println!("chosen_handles: {name}: each choice read its own texture and sampler");
        });
    }

    /// `engine/argument_buffer_or_bound`: the argument buffer holds texture 1 and the clamped
    /// sampler, the slots textures 0 and 2 and the repeating one.
    fn beside_bound(b: &mut Bench<'_>, functions: &Library) {
        let (repeats, clamps) = (b.repeats.clone(), b.clamps.clone());
        let [first, second] = [0, 2].map(|n| b.textures[n].clone());
        let own = clamps.gpu_resource_id().to_bits();
        let material = ids(&[b.id(1), own]);
        // Two argument buffers: textures 1 and 3, both of the clamped sampler.
        let materials = ids(&[b.id(1), own, b.id(3), own]);
        let bound = |argument: &[u8], word: &[u32]| Bound {
            buffers: vec![argument.to_vec(), words(word)],
            textures: vec![(0, &first)],
            samplers: vec![(0, &repeats)],
        };
        for pick in [0, 1] {
            let got = b.run(functions, "aob_texture", &bound(&material, &[pick]));
            // Each answer has the texture's width added.
            let want = sum(&[read_of(pick as usize), vec![2.0; THREADS]]);
            close(&format!("{}: aob_texture {pick}", b.name), &got, &want);
            let got = b.run(functions, "aob_sampler", &bound(&material, &[pick]));
            let want = sample_of(0, pick == 0);
            close(&format!("{}: aob_sampler {pick}", b.name), &got, &want);
            let mut none = bound(&material, &[pick]);
            none.textures.clear();
            none.samplers.clear();
            let got = b.run(functions, "aob_constexpr_sampler", &none);
            let want = sample_of(1, pick == 0);
            close(
                &format!("{}: aob_constexpr_sampler {pick}", b.name),
                &got,
                &want,
            );
        }
        for (picks, n) in [([0, 1], 0), ([0, 0], 2), ([1, 0], 1), ([1, 1], 1)] {
            let mut bound = bound(&material, &picks);
            bound.textures.push((1, &second));
            let got = b.run(functions, "aob_two_textures", &bound);
            close(
                &format!("{}: aob_two_textures {picks:?}", b.name),
                &got,
                &read_of(n),
            );
        }
        let got = b.run(functions, "aob_carried_texture", &bound(&materials, &[3]));
        let want = sum(&[read_of(0), read_of(1), read_of(3)]);
        close(&format!("{}: aob_carried_texture", b.name), &got, &want);
        let got = b.run(functions, "aob_carried_sampler", &bound(&materials, &[2]));
        let want = sum(&[sample_of(0, true), sample_of(0, false)]);
        close(&format!("{}: aob_carried_sampler", b.name), &got, &want);
        // The write goes to the picked texture: the slot's first, then the argument buffer's.
        for pick in [0, 1] {
            let [slot, held] = b.written.clone();
            let argument = held.gpu_resource_id().to_bits();
            let bound = Bound {
                buffers: vec![ids(&[argument]), words(&[pick])],
                textures: vec![(0, &slot)],
                samplers: Vec::new(),
            };
            b.run(functions, "aob_written_texture", &bound);
            let mut bytes = [0; 16 * THREADS];
            let written = [&slot, &held][pick as usize];
            let row = bytes.len() as u64;
            (written.get_bytes(&mut bytes, row, row, whole(THREADS as u32), 0, 0))
                .expect("the written texels");
            let reds: Vec<f32> = (bytes.as_chunks::<16>().0.iter())
                .map(|t| f32::from_le_bytes([t[0], t[1], t[2], t[3]]))
                .collect();
            let want: Vec<f32> = (0..THREADS).map(|g| g as f32).collect();
            close(
                &format!("{}: aob_written_texture {pick}", b.name),
                &reds,
                &want,
            );
        }
    }

    /// `aob_written_texture`, its slot bound to a texture of an 8-bit format and picked. The
    /// kernel writes the picked texture through its resource ID, so an `RGBA8Unorm` one takes the
    /// write, and with an `RGBA8Unorm_sRGB` one, which no resource ID writes, the dispatch is
    /// refused: as the merge where the device has its storage alias, whose variant it asks for,
    /// and as a texture no slot writes where the device has none.
    fn beside_alias(b: &mut Bench<'_>, functions: &Library) {
        const LEFT: u8 = 7;
        let held = ids(&[b.written[1].gpu_resource_id().to_bits()]);
        for format in [PixelFormat::RGBA8Unorm, PixelFormat::RGBA8UnormSRGB] {
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, THREADS as u32, 1);
            d.usage = TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Shared;
            let slot = texture(b.name, &b.device, EIGHT_BIT, &d);
            let mut bytes = [LEFT; 4 * THREADS];
            let (row, region) = (bytes.len() as u64, whole(THREADS as u32));
            (slot.replace_region(region, 0, 0, HostBytes::from(&bytes[..]), row, row))
                .expect("the texels before the write");
            let bound = Bound {
                buffers: vec![held.clone(), words(&[0])],
                textures: vec![(0, &slot)],
                samplers: Vec::new(),
            };
            let answer = b.answer(functions, "aob_written_texture", &bound);
            (slot.get_bytes(&mut bytes, row, row, region, 0, 0)).expect("the written texels");
            let reds: Vec<u8> = bytes.as_chunks::<4>().0.iter().map(|t| t[0]).collect();
            let what = format!("{}: aob_written_texture of {format:?}", b.name);
            match answer {
                // Thread `g` writes `g`, which the format holds clamped to 1.
                Ok(_) => assert_eq!(reds, [0, 255, 255, 255], "{what}"),
                Err(error) => {
                    let named = match &error {
                        Error::Translation {
                            error: metal2vulkan::error::Error::Unsupported(u),
                            ..
                        } => {
                            let merge = Cause::ArgumentBuffer(ArgumentBufferCause::StaticAndHeap);
                            u.cause == Some(merge)
                        }
                        Error::Unsupported(Gap::StorageElement { slot, case, .. }) => {
                            (*slot, *case) == (Some(0), StorageElementCase::Absent)
                        }
                        _ => false,
                    };
                    assert!(
                        named && format == PixelFormat::RGBA8UnormSRGB && reds == [LEFT; THREADS],
                        "{what}: {error}, the texels {reds:?}"
                    );
                }
            }
        }
    }

    /// `engine/argument_buffer_indices`: two argument buffers of four maps, two masks, a sampler
    /// and a tint of 1, holding textures 0 to 5 and 2 to 7.
    fn two_indices(b: &mut Bench<'_>, functions: &Library) {
        let own = b.clamps.gpu_resource_id().to_bits();
        let mut materials = Vec::new();
        for first in [0, 2] {
            let mut held: Vec<u64> = (first..first + 6).map(|n| b.id(n)).collect();
            held.extend([own, 0]);
            materials.extend(ids(&held));
            materials.extend([1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()));
        }
        let held = b.buffers.of(&b.device, &materials);
        let scene = ids(&[held.gpu_address()]);
        for (x, y) in [(0, 0), (0, 3), (1, 1), (1, 2)] {
            let picks: Vec<u32> = [x, y].repeat(THREADS);
            let bound = |argument: &[u8]| Bound {
                buffers: vec![argument.to_vec(), words(&picks)],
                textures: Vec::new(),
                samplers: Vec::new(),
            };
            let (at, n) = (format!("{x}, {y}"), (2 * x + y) as usize);
            let got = b.run(functions, "abi_two_indices", &bound(&materials));
            close(
                &format!("{}: abi_two_indices {at}", b.name),
                &got,
                &read_of(n),
            );
            let got = b.run(functions, "abi_nested_two_indices", &bound(&scene));
            // Every thread samples the first texel.
            let want = vec![read_of(n)[0]; THREADS];
            close(
                &format!("{}: abi_nested_two_indices {at}", b.name),
                &got,
                &want,
            );
            let got = b.run(functions, "abi_second_picked", &bound(&materials));
            let want = read_of(2 + y as usize);
            close(&format!("{}: abi_second_picked {at}", b.name), &got, &want);
            if y < 2 {
                let got = b.run(functions, "abi_other_picked", &bound(&materials));
                let mask = read_of((2 * x + 4 + y) as usize);
                let map = vec![read_of((2 * x + 1) as usize)[0]; THREADS];
                let want = sum(&[mask, map]);
                close(&format!("{}: abi_other_picked {at}", b.name), &got, &want);
            }
        }
    }

    /// `engine/handles_kept_in_memory`: an argument buffer's sampler is each thread's own after a round
    /// through its memory, and a texture of the arguments, alone or as one side of a choice, is stored as
    /// its resource ID. The Metal Shading Language lets a function copy resources between structures and
    /// arrays (2.13.1), and Metal on an M3 Max does neither rightly.
    fn kept_in_memory(b: &mut Bench<'_>, functions: &Library) {
        let samplers = [b.repeats.gpu_resource_id(), b.clamps.gpu_resource_id()];
        let [repeats, clamps] = samplers.map(|id| id.to_bits());
        let table = [
            [b.id(0), b.id(1), b.id(2), b.id(3), repeats],
            [b.id(4), b.id(5), b.id(6), b.id(7), clamps],
        ];
        let bound = Bound {
            buffers: vec![ids(&table.concat())],
            textures: Vec::new(),
            samplers: Vec::new(),
        };
        let got = b.run(functions, "hkm_layers", &bound);
        // Textures 3, 2, 2 and 3 of each: past the edge the repeating sampler reads the first texel,
        // the clamped one the last.
        let sum = |n: usize, x| 2.0 * (red(n + 2, x) + red(n + 3, x)) / 255.0;
        let want = [sum(0, 0), sum(4, 1), sum(0, 0), sum(4, 1)];
        close(&format!("{}: hkm_layers", b.name), &got, &want);
        let own = [5, 6].map(|n| b.textures[n].clone());
        let bound = Bound {
            buffers: vec![ids(&table[0])],
            textures: vec![(0, &own[0]), (1, &own[1])],
            samplers: Vec::new(),
        };
        let got = b.answers(functions, "hkm_stored", &bound).expect("a run");
        let stored: Vec<u64> = (got.iter())
            .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32)
            .collect();
        let want = [5, 6, 5, 3].map(|n| b.id(n));
        assert_eq!(stored, want, "{}: hkm_stored", b.name);
    }

    /// `engine/argument_buffer_locals`: the argument buffer holds textures 1 to 4, the repeating
    /// sampler, the clamped one and a tint of 1; the slots texture 0 and the clamped sampler.
    fn kept(b: &mut Bench<'_>, functions: &Library) {
        let clamps = b.clamps.clone();
        let plain = b.textures[0].clone();
        let mut material = ids(&[
            b.id(1),
            b.id(2),
            b.id(3),
            b.id(4),
            b.repeats.gpu_resource_id().to_bits(),
            clamps.gpu_resource_id().to_bits(),
        ]);
        material.extend([1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()));
        let bound = |word: &[u32], slots: bool| Bound {
            buffers: vec![material.clone(), words(word)],
            textures: if slots { vec![(0, &plain)] } else { Vec::new() },
            samplers: if slots {
                vec![(0, &clamps)]
            } else {
                Vec::new()
            },
        };
        for (pick, n) in [(0, 1), (1, 2), (2, 4)] {
            let got = b.run(functions, "abl_textures", &bound(&[pick], false));
            close(
                &format!("{}: abl_textures {pick}", b.name),
                &got,
                &read_of(n),
            );
        }
        for pick in [0, 1] {
            let got = b.run(functions, "abl_samplers", &bound(&[pick], false));
            let want = sample_of(1, pick == 0);
            close(&format!("{}: abl_samplers {pick}", b.name), &got, &want);
        }
        // The first texel of the base, and both texels of the detail by the numbers the loop wrote.
        let got = b.run(functions, "abl_struct", &bound(&[2], false));
        let detail = read_of(2);
        let want: Vec<f32> = (0..THREADS)
            .map(|g| read_of(1)[0] + detail[0] * g as f32 + detail[1] * (g + 1) as f32)
            .collect();
        close(&format!("{}: abl_struct", b.name), &got, &want);
        for (picks, n) in [([0, 0], 2), ([0, 1], 4), ([1, 0], 3), ([1, 1], 2)] {
            let got = b.run(functions, "abl_whole", &bound(&picks, false));
            close(
                &format!("{}: abl_whole {picks:?}", b.name),
                &got,
                &read_of(n),
            );
        }
        for (pick, n) in [(0, 1), (1, 0), (2, 2)] {
            let mut bound = bound(&[pick], true);
            bound.samplers.clear();
            let got = b.run(functions, "abl_beside_bound", &bound);
            close(
                &format!("{}: abl_beside_bound {pick}", b.name),
                &got,
                &read_of(n),
            );
        }
        for (pick, repeats) in [(0, true), (1, false), (2, true)] {
            let got = b.run(
                functions,
                "abl_samplers_beside_bound",
                &bound(&[pick], true),
            );
            let want = sample_of(0, repeats);
            close(
                &format!("{}: abl_samplers_beside_bound {pick}", b.name),
                &got,
                &want,
            );
        }
    }

    /// `engine/handle_array_choices`: texture `n` at the `n`th slot of the two arrays, and samplers
    /// that repeat in the first array and clamp in the second.
    fn of_arrays(b: &mut Bench<'_>, functions: &Library) {
        let (repeats, clamps) = (b.repeats.clone(), b.clamps.clone());
        let textures = b.textures.clone();
        for (picks, n) in [([1, 0], 0), ([1, 3], 3), ([0, 0], 4), ([0, 2], 6)] {
            let bound = Bound {
                buffers: vec![words(&picks)],
                // The second array starts at slot 5.
                textures: (0..7)
                    .map(|n| (n + u32::from(n >= 4), &textures[n as usize]))
                    .collect(),
                samplers: Vec::new(),
            };
            let got = b.run(functions, "hac_textures", &bound);
            close(
                &format!("{}: hac_textures {picks:?}", b.name),
                &got,
                &read_of(n),
            );
        }
        for picks in [[1, 0], [1, 3], [0, 0], [0, 3]] {
            let bound = Bound {
                buffers: vec![words(&picks)],
                textures: vec![(0, &textures[0])],
                samplers: (0..8)
                    .map(|s| (s, if s < 4 { &repeats } else { &clamps }))
                    .collect(),
            };
            let got = b.run(functions, "hac_samplers", &bound);
            let want = sample_of(0, picks[0] != 0);
            close(&format!("{}: hac_samplers {picks:?}", b.name), &got, &want);
        }
        let bound = Bound {
            buffers: vec![words(&[2, 1])],
            textures: (0..8).map(|n| (n, &textures[n as usize])).collect(),
            samplers: Vec::new(),
        };
        let got = b.run(functions, "hac_carried", &bound);
        // Element 1 of the first array, then element 2 of the second.
        let want = sum(&[read_of(1), read_of(6)]);
        close(&format!("{}: hac_carried", b.name), &got, &want);
    }
}
