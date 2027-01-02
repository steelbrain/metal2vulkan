//! ASTC textures of 8 bits a channel, and ETC2 and EAC ones, whose blocks the runtime unpacks
//! (`crate::texture::blocks`), under a device cfg on every device of the cfg's kind: the two
//! footprints of ASTC no Vulkan format has on each of them, the others where the device samples none.
//!
//! What holds, after every call that writes such a texture: its bytes are the blocks written, and a
//! kernel reads of it the texels a plain texture of the same codes (`AstcDecode::unpacked`,
//! `EtcDecode::unpacked`) gives, bit for bit. The other tests compare a new texture, views and saved
//! contents the same way, count what a run of copies records, and hold every call that would need
//! the image to be the texture's contents to the refusal it had.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::coded_blocks::{codes, Coded};
    use crate::tests::command::on_device::{
        dispatched_on, each_device, finished, private_heap, stocked, within,
    };
    use crate::tests::completion_threads::submitted;
    use crate::tests::draw::on_device::{bytes_of, put, texels_of, Buffers};
    use crate::tests::texture_contents::{restore, save};
    use crate::texture::TextureObject;
    use crate::{
        BlitCommandEncoder, Block, Buffer, BufferLayout, CommandBuffer, CommandQueue,
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, Error,
        FunctionDescriptor, Gap, Gauges, IndexClass, Library, Limit, MemoryClass, PixelFormat,
        Region, StageSource, StorageMode, Texture, TextureDescriptor, TextureFormatCause,
        TexturePlace, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    /// The size, the levels and the slices of the arrays: no footprint divides either side, and
    /// the last levels are smaller than any block.
    const SIZE: [u32; 2] = [61, 43];
    const LEVELS: u32 = 6;
    const SLICES: u32 = 3;

    /// The threads of a threadgroup: a dispatch's reads are padded to a multiple of it.
    const GROUP: usize = 32;

    /// The first index of the tests' textures.
    const FIRST: u32 = 4096;

    /// The owned synthetic kernels: thread `i` reads at the `i`th `uint4` of `at` (`x`, `y`, slice,
    /// level) and writes the texel to the `i`th `float4` of `out`.
    const KERNELS: &str = r#"; Owned synthetic kernels.
source_filename = "unpacked_textures.metal"

define void @ut_array(ptr addrspace(1) %t, ptr addrspace(1) noundef %at, ptr addrspace(1) noundef %out, i32 noundef %gid) {
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %z = zext i32 %gid to i64
  %pa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %at, i64 %z
  %a = load <4 x i32>, ptr addrspace(1) %pa, align 16
  %xy = shufflevector <4 x i32> %a, <4 x i32> poison, <2 x i32> <i32 0, i32 1>
  %f = extractelement <4 x i32> %a, i64 2
  %l = extractelement <4 x i32> %a, i64 3
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d_array.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> %xy, i32 %f, <2 x i32> zeroinitializer, i32 %l, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %po = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %z
  store <4 x float> %v, ptr addrspace(1) %po, align 16
  ret void
}

define void @ut_flat(ptr addrspace(1) %t, ptr addrspace(1) noundef %at, ptr addrspace(1) noundef %out, i32 noundef %gid) {
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %z = zext i32 %gid to i64
  %pa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %at, i64 %z
  %a = load <4 x i32>, ptr addrspace(1) %pa, align 16
  %xy = shufflevector <4 x i32> %a, <4 x i32> poison, <2 x i32> <i32 0, i32 1>
  %l = extractelement <4 x i32> %a, i64 3
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> %xy, <2 x i32> zeroinitializer, i32 %l, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %po = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %z
  store <4 x float> %v, ptr addrspace(1) %po, align 16
  ret void
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d_array.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, i32, <2 x i32>, i32, i32)
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.kernel = !{!0, !10}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @ut_array, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d_array<float, read>", !"air.arg_name", !"t"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"at"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!8 = !{i32 2, i32 8, i32 0}
!9 = !{!"Metal", i32 4, i32 0, i32 0}
!10 = !{ptr @ut_flat, !1, !11}
!11 = !{!12, !4, !5, !6}
!12 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t"}
"#;

    /// Every ASTC format of 8 bits a channel, and every ETC2 and EAC one.
    const FORMATS: [PixelFormat; 42] = {
        use PixelFormat as P;
        [
            P::ASTC4x2SRGB,
            P::ASTC4x4SRGB,
            P::ASTC5x4SRGB,
            P::ASTC5x5SRGB,
            P::ASTC6x5SRGB,
            P::ASTC6x6SRGB,
            P::ASTC8x4SRGB,
            P::ASTC8x5SRGB,
            P::ASTC8x6SRGB,
            P::ASTC8x8SRGB,
            P::ASTC10x5SRGB,
            P::ASTC10x6SRGB,
            P::ASTC10x8SRGB,
            P::ASTC10x10SRGB,
            P::ASTC12x10SRGB,
            P::ASTC12x12SRGB,
            P::ASTC4x2LDR,
            P::ASTC4x4LDR,
            P::ASTC5x4LDR,
            P::ASTC5x5LDR,
            P::ASTC6x5LDR,
            P::ASTC6x6LDR,
            P::ASTC8x4LDR,
            P::ASTC8x5LDR,
            P::ASTC8x6LDR,
            P::ASTC8x8LDR,
            P::ASTC10x5LDR,
            P::ASTC10x6LDR,
            P::ASTC10x8LDR,
            P::ASTC10x10LDR,
            P::ASTC12x10LDR,
            P::ASTC12x12LDR,
            P::ETC2RGB8,
            P::ETC2RGB8SRGB,
            P::ETC2RGB8A1,
            P::ETC2RGB8A1SRGB,
            P::EACRGBA8,
            P::EACRGBA8SRGB,
            P::EACR11Unorm,
            P::EACR11Snorm,
            P::EACRG11Unorm,
            P::EACRG11Snorm,
        ]
    };

    /// A small generator, seeded.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn below(&mut self, limit: u32) -> u32 {
            ((self.next() >> 32) % u64::from(limit)) as u32
        }

        /// A start and a length of at least one inside `len`.
        fn span(&mut self, len: u32) -> [u32; 2] {
            let from = self.below(len);
            [from, 1 + self.below(len - from)]
        }

        fn bytes(&mut self, len: u32) -> Vec<u8> {
            let words = (0..len.div_ceil(8)).flat_map(|_| self.next().to_le_bytes());
            words.take(len as usize).collect()
        }

        /// `count` blocks: of one colour each, or any 16 bytes, which are often error blocks.
        fn blocks(&mut self, count: u32) -> Vec<u8> {
            (0..count)
                .flat_map(|_| {
                    let [low, high] = [self.next(), self.next()];
                    let low = match high % 4 {
                        // A void-extent block with no extent: its colour is the high half.
                        0..=2 => 0xffff_ffff_ffff_fdfc,
                        _ => low,
                    };
                    [low.to_le_bytes(), self.next().to_le_bytes()].concat()
                })
                .collect()
        }
    }

    /// `count` blocks for `decode`: of ETC2 and EAC, whose every block is valid, as drawn.
    fn blocks_for(random: &mut Random, decode: Coded, count: u32) -> Vec<u8> {
        match decode {
            Coded::Astc(_) => random.blocks(count),
            Coded::Etc(_) => random.bytes(count * decode.block_bytes()),
        }
    }

    /// A box of blocks of a level of a slice.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct At {
        pub(crate) level: u32,
        pub(crate) slice: u32,
        pub(crate) first: [u32; 2],
        pub(crate) count: [u32; 2],
    }

    /// What a texture is to hold: each slice's blocks of each level, tight.
    pub(crate) struct Kept {
        decode: Coded,
        size: [u32; 2],
        slices: u32,
        blocks: Vec<Vec<u8>>,
    }

    impl Kept {
        /// Blocks of zeros, of a texture of `d`.
        pub(crate) fn new(d: &TextureDescriptor) -> Kept {
            let decode = Coded::of(d.pixel_format).expect("a format of blocks");
            let mut kept = Kept {
                decode,
                size: [d.width, d.height],
                slices: d.array_length,
                blocks: Vec::new(),
            };
            kept.blocks = (0..d.mipmap_level_count * d.array_length)
                .map(|at| {
                    let [across, down] = kept.blocks_of(at / d.array_length);
                    vec![0; (across * down * decode.block_bytes()) as usize]
                })
                .collect();
            kept
        }

        fn texels_of(&self, level: u32) -> [u32; 2] {
            self.size.map(|side| (side >> level).max(1))
        }

        fn blocks_of(&self, level: u32) -> [u32; 2] {
            let [width, height] = self.texels_of(level);
            let [across, down] = self.decode.block_extent();
            [width.div_ceil(across), height.div_ceil(down)]
        }

        fn of(&self, level: u32, slice: u32) -> &Vec<u8> {
            &self.blocks[(level * self.slices + slice) as usize]
        }

        /// The region of `at` as Metal's copies name it: it stops at the level's edge.
        pub(crate) fn region(&self, at: &At) -> Region {
            let extent = self.decode.block_extent();
            let texels = self.texels_of(at.level);
            let axis = |n: usize| {
                let from = at.first[n] * extent[n];
                (from, (at.count[n] * extent[n]).min(texels[n] - from))
            };
            let ((x, width), (y, height)) = (axis(0), axis(1));
            Region {
                origin: [x, y, 0],
                size: [width, height, 1],
            }
        }

        pub(crate) fn place(&self, at: &At) -> TexturePlace {
            TexturePlace {
                slice: at.slice,
                level: at.level,
                origin: self.region(at).origin,
            }
        }

        /// The first byte of each row of blocks of `at` in its level, and the bytes of one.
        fn rows(&self, at: &At) -> (Vec<usize>, usize) {
            let (across, block) = (self.blocks_of(at.level)[0], self.decode.block_bytes());
            let rows = (at.first[1]..at.first[1] + at.count[1])
                .map(|y| ((y * across + at.first[0]) * block) as usize)
                .collect();
            (rows, (at.count[0] * block) as usize)
        }

        /// The blocks of `at`, tight.
        fn read(&self, at: &At) -> Vec<u8> {
            let (rows, len) = self.rows(at);
            let of = self.of(at.level, at.slice);
            (rows.iter().flat_map(|&row| of[row..row + len].to_vec())).collect()
        }

        /// Writes `blocks`, tight, over `at`.
        pub(crate) fn write(&mut self, at: &At, blocks: &[u8]) {
            let (rows, len) = self.rows(at);
            let of = &mut self.blocks[(at.level * self.slices + at.slice) as usize];
            for (row, blocks) in rows.iter().zip(blocks.chunks(len)) {
                of[*row..row + len].copy_from_slice(blocks);
            }
        }

        /// A random box of a random level and slice, now and then the whole of it.
        fn any(&self, random: &mut Random) -> At {
            let (level, slice) = (random.below(LEVELS), random.below(self.slices));
            let [across, down] = self.blocks_of(level);
            let [[x, w], [y, h]] = match random.below(6) {
                0 => [[0, across], [0, down]],
                _ => [random.span(across), random.span(down)],
            };
            At {
                level,
                slice,
                first: [x, y],
                count: [w, h],
            }
        }
    }

    /// The kernels on one device, and what they read with.
    pub(crate) struct Reader {
        queue: CommandQueue,
        array: ComputePipelineState,
        flat: ComputePipelineState,
    }

    impl Reader {
        pub(crate) fn new(name: &str, device: &Device, library: &Library) -> Reader {
            let state = |entry: &str| {
                let function = library.function(entry).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                (device.new_compute_pipeline_state(&descriptor, |samplers| {
                    Ok(vec![0; samplers.len()])
                }))
                .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"))
            };
            Reader {
                queue: device.new_command_queue(16).expect("a queue"),
                array: state("ut_array"),
                flat: state("ut_flat"),
            }
        }

        /// The words a kernel reads of every texel of `level` and `slice` of `texture`.
        #[track_caller]
        fn level(
            &self,
            what: &str,
            device: &Device,
            texture: &Texture,
            [level, slice]: [u32; 2],
        ) -> Vec<[u32; 4]> {
            let d = texture.descriptor();
            let [width, height] = [d.width, d.height].map(|side| (side >> level).max(1));
            let at: Vec<[u32; 4]> = (0..height)
                .flat_map(|y| (0..width).map(move |x| [x, y, slice, level]))
                .collect();
            self.texels(what, device, texture, &at)
        }

        /// The words a kernel reads of `texture` at each of `at` (`x`, `y`, slice, level).
        #[track_caller]
        fn texels(
            &self,
            what: &str,
            device: &Device,
            texture: &Texture,
            at: &[[u32; 4]],
        ) -> Vec<[u32; 4]> {
            let state = match texture.descriptor().texture_type {
                TextureType::Type2D => &self.flat,
                _ => &self.array,
            };
            let texels = at.len();
            let mut at = at.to_vec();
            at.resize(texels.next_multiple_of(GROUP), at[0]);
            let words: Vec<u8> = at.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
            let mut buffers = Buffers::sized(device, 1 << 18);
            let from = buffers.of(device, &words);
            let out = buffers.of(device, &vec![0xa5; words.len()]);
            dispatched_on(what, &self.queue, state, |encoder| {
                encoder.set_texture(Some(texture), 0)?;
                encoder.set_buffer(Some(&from), 0, 0)?;
                encoder.set_buffer(Some(&out), 0, 1)?;
                let groups = (at.len() / GROUP) as u32;
                encoder.dispatch_threadgroups([groups, 1, 1], [GROUP as u32, 1, 1])
            });
            (bytes_of(&out).as_chunks::<16>().0[..texels].iter())
                .map(|texel| {
                    let words = texel.as_chunks::<4>().0;
                    std::array::from_fn(|n| u32::from_le_bytes(words[n]))
                })
                .collect()
        }

        /// Whether the kernels read of `texture` in `level` and `slice` the texels of
        /// `reference`, a plain texture of the codes `kept`'s blocks unpack to, which this writes.
        #[track_caller]
        pub(crate) fn same(
            &self,
            what: &str,
            device: &Device,
            (texture, kept): (&Texture, &Kept),
            reference: &Texture,
            [level, slice]: [u32; 2],
        ) {
            let [width, height] = kept.texels_of(level);
            let codes = (kept.decode).unpacked(kept.of(level, slice), [width, height, 1]);
            put(reference, level, slice, &codes);
            let want = self.level(what, device, reference, [level, slice]);
            let got = self.level(what, device, texture, [level, slice]);
            let wrong = got.iter().zip(&want).position(|(got, want)| got != want);
            if let Some(n) = wrong {
                let count = got
                    .iter()
                    .zip(&want)
                    .filter(|(got, want)| got != want)
                    .count();
                let (x, y) = (n as u32 % width, n as u32 / width);
                panic!(
                    "{what}: level {level} slice {slice}: {count} of {} texels; at {x}, {y}: \
                     {:?} is {:?}, of the codes {:?}",
                    got.len(),
                    want[n].map(f32::from_bits),
                    got[n].map(f32::from_bits),
                    codes.chunks(codes.len() / want.len()).nth(n),
                );
            }
        }
    }

    pub(crate) fn library() -> Library {
        Library::from_air(&llvm_assemble_text(KERNELS)).expect("the library")
    }

    /// A Shared array of `format`, [`SIZE`], [`LEVELS`] and [`SLICES`], which shaders read.
    fn array(format: PixelFormat) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(TextureType::Type2DArray, format, SIZE[0], SIZE[1]);
        (d.array_length, d.mipmap_level_count) = (SLICES, LEVELS);
        (d.storage_mode, d.usage) = (StorageMode::Shared, TextureUsage::SHADER_READ);
        d
    }

    #[track_caller]
    pub(crate) fn made(what: &str, device: &Device, d: &TextureDescriptor, index: u32) -> Texture {
        (device.new_texture(d, Some(index))).unwrap_or_else(|error| panic!("{what}: {error}"))
    }

    fn granted(name: &str, device: &Device) {
        (device.grant_indices(IndexClass::Texture, FIRST, 8))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
    }

    /// Whether `texture` is held as its blocks. The two footprints no Vulkan format has are on
    /// every device.
    fn unpacked(what: &str, texture: &Texture) -> bool {
        let held = texture.in_blocks().is_some();
        let format = texture.descriptor().pixel_format;
        let decode = Coded::of(format).expect("a format of blocks");
        let extent = decode.block_extent();
        assert!(
            held || ![[4, 2], [8, 4]].contains(&extent),
            "{what}: {format:?} not unpacked"
        );
        held
    }

    /// Runs `encode` in a blit encoder of a command buffer of its own.
    #[track_caller]
    fn blitted(
        what: &str,
        queue: &CommandQueue,
        encode: impl FnOnce(&mut BlitCommandEncoder) -> Result<(), Error>,
    ) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
        encode(&mut blit).unwrap_or_else(|error| panic!("{what}: {error}"));
        blit.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(what, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{what}");
    }

    /// Writes `blocks` over `at` with `replaceRegion`.
    #[track_caller]
    fn replaced(what: &str, texture: &Texture, kept: &mut Kept, at: &At, blocks: &[u8]) {
        let row = u64::from(at.count[0] * kept.decode.block_bytes());
        (texture.replace_region(kept.region(at), at.level, at.slice, blocks.into(), row, 0))
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        kept.write(at, blocks);
    }

    /// Every level and slice of `texture` holds `kept`'s blocks.
    #[track_caller]
    fn holds(what: &str, texture: &Texture, kept: &Kept) {
        for (level, slice) in (0..LEVELS).flat_map(|l| (0..kept.slices).map(move |s| (l, s))) {
            let want = kept.of(level, slice);
            let got = texels_of(texture, level, slice, want.len());
            assert!(
                got == *want,
                "{what}: level {level} slice {slice}: other blocks"
            );
        }
    }

    /// Of every format, a new texture reads what blocks of zeros do, and its bytes are zeros, over memory
    /// that held other blocks; then each level and slice reads as the blocks `replaceRegion` gave.
    #[test]
    fn every_device_reads_each_format_as_its_blocks_unpacked() {
        let library = library();
        each_device(|name, _, device| {
            granted(name, &device);
            let reader = Reader::new(name, &device, &library);
            let mut random = Random(0x9E37_79B9_7F4A_7C15);
            let mut held = Vec::new();
            for format in FORMATS {
                let what = format!("{name}: {format:?}");
                let d = array(format);
                let dirty = made(&what, &device, &d, FIRST);
                let mut kept = Kept::new(&d);
                let whole = |kept: &Kept, level, slice| At {
                    level,
                    slice,
                    first: [0, 0],
                    count: kept.blocks_of(level),
                };
                let every: Vec<_> = (0..LEVELS)
                    .flat_map(|level| (0..SLICES).map(move |slice| [level, slice]))
                    .collect();
                for &[level, slice] in &every {
                    let at = whole(&kept, level, slice);
                    let blocks = blocks_for(&mut random, kept.decode, at.count[0] * at.count[1]);
                    replaced(&what, &dirty, &mut kept, &at, &blocks);
                }
                holds(&what, &dirty, &kept);
                drop(dirty);

                let texture = made(&what, &device, &d, FIRST);
                let mut plain = d;
                plain.pixel_format = codes(format);
                let reference = made(&what, &device, &plain, FIRST + 1);
                let mut kept = Kept::new(&d);
                holds(&what, &texture, &kept);
                let ours = unpacked(&what, &texture);
                if let Coded::Astc(_) = kept.decode {
                    let magenta = kept.decode.unpacked(&[0; 16], [1, 1, 1]);
                    assert_eq!(magenta, [255, 0, 255, 255], "{what}");
                }
                if ours {
                    held.push(format);
                    for &at in &every {
                        reader.same(&what, &device, (&texture, &kept), &reference, at);
                    }
                }
                let before = device.counters().metrics().texture_unpacks;
                let mut seen = std::collections::BTreeSet::new();
                for &[level, slice] in &every {
                    let at = whole(&kept, level, slice);
                    let blocks = blocks_for(&mut random, kept.decode, at.count[0] * at.count[1]);
                    replaced(&what, &texture, &mut kept, &at, &blocks);
                    if ours {
                        reader.same(
                            &what,
                            &device,
                            (&texture, &kept),
                            &reference,
                            [level, slice],
                        );
                        let [width, height] = kept.texels_of(level);
                        let codes = kept.decode.unpacked(&blocks, [width, height, 1]);
                        let bytes = kept.decode.texel_bytes() as usize;
                        seen.extend(codes.chunks(bytes).map(<[u8]>::to_vec));
                    }
                }
                holds(&what, &texture, &kept);
                let unpacks = device.counters().metrics().texture_unpacks - before;
                let expected = if ours { u64::from(LEVELS * SLICES) } else { 0 };
                assert_eq!(unpacks, expected, "{what}: unpacks");
                assert!(!ours || seen.len() > 20, "{what}: {} colours", seen.len());
            }
            println!(
                "unpacked: {name}: {} of {} formats: {held:?}",
                held.len(),
                FORMATS.len()
            );
        });
    }

    /// Calls in a random order over two textures of a format: `replaceRegion`, copies from a buffer
    /// at any offset and stride, copies between the two and within one, onto its own source too,
    /// and whole levels at once. Bytes and texels stay those the calls leave one after the other.
    #[test]
    fn every_device_s_copies_in_any_order_leave_the_calls_blocks() {
        const STEPS: u32 = 400;
        let library = library();
        each_device(|name, _, device| {
            granted(name, &device);
            let reader = Reader::new(name, &device, &library);
            let mut random = Random(0xD1B5_4A32_D192_ED03);
            for format in [
                PixelFormat::ASTC4x2LDR,
                PixelFormat::ASTC8x4SRGB,
                PixelFormat::ASTC6x5SRGB,
                PixelFormat::ASTC12x12LDR,
                PixelFormat::ETC2RGB8A1SRGB,
                PixelFormat::EACRGBA8,
                PixelFormat::EACR11Snorm,
            ] {
                let d = array(format);
                let mut plain = d;
                plain.pixel_format = codes(format);
                let textures = [0, 1].map(|n| made(name, &device, &d, FIRST + n));
                let reference = made(name, &device, &plain, FIRST + 2);
                let mut kept = [Kept::new(&d), Kept::new(&d)];
                let ours = unpacked(name, &textures[0]);
                let decode = kept[0].decode;
                let size = decode.block_bytes();
                let mut reads = 0;
                for step in 0..STEPS {
                    let what = format!("{name}: {format:?}: step {step}");
                    let of = random.below(2) as usize;
                    let at = kept[of].any(&mut random);
                    let [across, down] = at.count;
                    match random.below(16) {
                        0..=4 => {
                            let blocks = blocks_for(&mut random, decode, across * down);
                            replaced(&what, &textures[of], &mut kept[of], &at, &blocks);
                        }
                        // Some copies from a buffer in one encoder, each where the last may lie.
                        5..=8 => {
                            let mut buffers = Buffers::sized(&device, 1 << 18);
                            let copies: Vec<_> = (0..1 + random.below(4))
                                .map(|_| {
                                    let at = kept[of].any(&mut random);
                                    let count = at.count[0] * at.count[1];
                                    let blocks = blocks_for(&mut random, decode, count);
                                    let row = size * (at.count[0] + random.below(3));
                                    let offset = size * random.below(5);
                                    let mut bytes = vec![0xa5; offset as usize];
                                    for blocks in blocks.chunks((size * at.count[0]) as usize) {
                                        bytes.extend(blocks);
                                        bytes.resize(bytes.len().next_multiple_of(4), 0);
                                        let pad = (row - size * at.count[0]) as usize;
                                        bytes.extend(vec![0x5a; pad]);
                                    }
                                    let layout = BufferLayout {
                                        offset: u64::from(offset),
                                        bytes_per_row: u64::from(row),
                                        bytes_per_image: 0,
                                    };
                                    (at, blocks, buffers.of(&device, &bytes), layout)
                                })
                                .collect();
                            blitted(&what, &reader.queue, |blit| {
                                for (at, _, buffer, layout) in &copies {
                                    let (size, to) = (kept[of].region(at).size, kept[of].place(at));
                                    blit.copy_from_buffer(
                                        buffer,
                                        *layout,
                                        size,
                                        &textures[of],
                                        to,
                                    )?;
                                }
                                Ok(())
                            });
                            for (at, blocks, ..) in &copies {
                                kept[of].write(at, blocks);
                            }
                        }
                        // The same place of the other texture.
                        9 | 10 => {
                            let (size, place) = (kept[of].region(&at).size, kept[of].place(&at));
                            let (from, to) = (&textures[of], &textures[1 - of]);
                            blitted(&what, &reader.queue, |blit| {
                                blit.copy_from_texture(from, place, size, to, place)
                            });
                            let blocks = kept[of].read(&at);
                            kept[1 - of].write(&at, &blocks);
                        }
                        // A box of whole blocks to another place of its own level and slice.
                        11 | 12 => {
                            let level = random.below(LEVELS);
                            let texels = kept[of].texels_of(level);
                            let extent = kept[of].decode.block_extent();
                            let [w, h] = [texels[0] / extent[0], texels[1] / extent[1]];
                            if w < 2 || h < 2 {
                                continue;
                            }
                            let count = [1 + random.below(w - 1), 1 + random.below(h - 1)];
                            let mut place = || At {
                                level,
                                slice: at.slice,
                                first: [
                                    random.below(w - count[0] + 1),
                                    random.below(h - count[1] + 1),
                                ],
                                count,
                            };
                            let (from, to) = (place(), place());
                            let size = kept[of].region(&from).size;
                            let places = [&from, &to].map(|at| kept[of].place(at));
                            let texture = &textures[of];
                            blitted(&what, &reader.queue, |blit| {
                                blit.copy_from_texture(texture, places[0], size, texture, places[1])
                            });
                            let blocks = kept[of].read(&from);
                            kept[of].write(&to, &blocks);
                        }
                        // Two slices of every level of the other's.
                        13 => {
                            let (from, to) = (&textures[of], &textures[1 - of]);
                            blitted(&what, &reader.queue, |blit| {
                                let slices = 0..SLICES - 1;
                                blit.copy_from_texture_slices_and_levels(
                                    from,
                                    slices,
                                    0..LEVELS,
                                    to,
                                    1,
                                    0,
                                )
                            });
                            for (level, slice) in
                                (0..LEVELS).flat_map(|l| (0..SLICES - 1).map(move |s| (l, s)))
                            {
                                let whole = |slice| At {
                                    level,
                                    slice,
                                    first: [0, 0],
                                    count: kept[of].blocks_of(level),
                                };
                                let (from, to) = (whole(slice), whole(slice + 1));
                                let blocks = kept[of].read(&from);
                                kept[1 - of].write(&to, &blocks);
                            }
                        }
                        // Out to a buffer.
                        14 => {
                            let (region, from) = (kept[of].region(&at).size, kept[of].place(&at));
                            let row = size * (across + 1);
                            let mut buffers = Buffers::sized(&device, 1 << 18);
                            let out = buffers.of(&device, &vec![0xa5; (32 + row * down) as usize]);
                            let layout = BufferLayout {
                                offset: 16,
                                bytes_per_row: u64::from(row),
                                bytes_per_image: 0,
                            };
                            blitted(&what, &reader.queue, |blit| {
                                blit.copy_from_texture_to_buffer(
                                    &textures[of],
                                    from,
                                    region,
                                    &out,
                                    layout,
                                )
                            });
                            let mut want = vec![0xa5; 16];
                            for blocks in kept[of].read(&at).chunks((size * across) as usize) {
                                want.extend(blocks);
                                want.extend(vec![0xa5; size as usize]);
                            }
                            want.extend([0xa5; 16]);
                            assert!(bytes_of(&out) == want, "{what}: {at:?}: other blocks");
                        }
                        _ if ours => {
                            let held = (&textures[of], &kept[of]);
                            let level = [at.level, at.slice];
                            reader.same(&what, &device, held, &reference, level);
                            reads += 1;
                        }
                        _ => {}
                    }
                }
                for (texture, kept) in textures.iter().zip(&kept) {
                    let what = format!("{name}: {format:?}: at the end");
                    holds(&what, texture, kept);
                    if ours {
                        for at in (0..LEVELS).flat_map(|level| (0..SLICES).map(move |s| [level, s]))
                        {
                            reader.same(&what, &device, (texture, kept), &reference, at);
                        }
                    }
                }
                let metrics = device.counters().metrics();
                println!(
                    "unpacked: {name}: {format:?}: {STEPS} steps, {reads} read by a kernel, {} \
                     unpacks and {} copies aside so far",
                    metrics.texture_unpacks, metrics.aside_copies
                );
                assert!(
                    !ours || (reads > 5 && metrics.aside_copies > 0),
                    "{name}: {format:?}"
                );
            }
        });
    }

    /// What an array of 8-bit texels, of [`SIZE`], [`LEVELS`] and [`SLICES`] is to hold.
    struct Texels(Vec<Vec<u8>>);

    /// A box of texels of a level of a slice: its first and its size.
    #[derive(Clone, Copy, Debug)]
    struct Texel {
        level: u32,
        slice: u32,
        first: [u32; 2],
        size: [u32; 2],
    }

    impl Texel {
        fn any(random: &mut Random) -> Texel {
            let (level, slice) = (random.below(LEVELS), random.below(SLICES));
            let [[x, w], [y, h]] = SIZE.map(|side| random.span((side >> level).max(1)));
            Texel {
                level,
                slice,
                first: [x, y],
                size: [w, h],
            }
        }

        fn place(&self) -> TexturePlace {
            TexturePlace {
                slice: self.slice,
                level: self.level,
                origin: [self.first[0], self.first[1], 0],
            }
        }

        fn extent(&self) -> [u32; 3] {
            [self.size[0], self.size[1], 1]
        }

        fn len(&self) -> u32 {
            self.size[0] * self.size[1] * 4
        }
    }

    impl Texels {
        fn new() -> Texels {
            Texels(
                (0..LEVELS * SLICES)
                    .map(|at| {
                        let [w, h] = SIZE.map(|side| (side >> (at / SLICES)).max(1));
                        vec![0; (w * h * 4) as usize]
                    })
                    .collect(),
            )
        }

        fn of(&self, level: u32, slice: u32) -> &Vec<u8> {
            &self.0[(level * SLICES + slice) as usize]
        }

        /// The first byte of each row of `at` in its level.
        fn rows(at: &Texel) -> Vec<usize> {
            let across = (SIZE[0] >> at.level).max(1);
            (at.first[1]..at.first[1] + at.size[1])
                .map(|y| ((y * across + at.first[0]) * 4) as usize)
                .collect()
        }

        fn read(&self, at: &Texel) -> Vec<u8> {
            let (of, len) = (self.of(at.level, at.slice), (at.size[0] * 4) as usize);
            (Texels::rows(at).iter())
                .flat_map(|&row| of[row..row + len].to_vec())
                .collect()
        }

        fn write(&mut self, at: &Texel, texels: &[u8]) {
            let len = (at.size[0] * 4) as usize;
            let of = &mut self.0[(at.level * SLICES + at.slice) as usize];
            for (row, texels) in Texels::rows(at).iter().zip(texels.chunks(len)) {
                of[*row..row + len].copy_from_slice(texels);
            }
        }
    }

    /// A committed command buffer: the textures it uses, a bit each, and the buffers
    /// it leaves bytes and a kernel's reads of 8-bit codes in, each with what it is to hold.
    struct Sent {
        what: String,
        uses: u32,
        command_buffer: CommandBuffer,
        bytes: Vec<(Buffer, Vec<u8>)>,
        codes: Vec<(Buffer, Vec<u8>)>,
        _memory: Buffers,
    }

    impl Sent {
        #[track_caller]
        fn done(self) {
            let what = &self.what;
            finished(what, &self.command_buffer);
            assert_eq!(self.command_buffer.error(), None, "{what}");
            for (n, (out, want)) in self.bytes.iter().enumerate() {
                assert!(
                    bytes_of(out)[..want.len()] == want[..],
                    "{what}: the bytes of copy {n}"
                );
            }
            for (n, (out, want)) in self.codes.iter().enumerate() {
                let got: Vec<u8> = (bytes_of(out).as_chunks::<4>().0.iter())
                    .map(|&word| (f32::from_le_bytes(word) * 255.0).round() as u8)
                    .collect();
                let wrong = got.iter().zip(want).position(|(got, want)| got != want);
                assert_eq!(wrong, None, "{what}: the codes of read {n}");
            }
        }
    }

    /// Textures of plain texels beside unpacked ones: `replaceRegion` on both between two commits,
    /// copies of both, and between buffers, in one encoder, once in a while more than the copies
    /// that share a barrier, a kernel that reads both behind them. The command buffers go to two
    /// queues, each behind the one before by a shared event, and are sent before that one has
    /// completed; a texture is let go of while they use it, and one made in its place. Each holds
    /// what its own calls left, whatever went on beside it.
    #[test]
    fn every_device_s_unpacks_leave_the_textures_beside_them_alone() {
        const STEPS: u32 = 300;
        const UNPACKED: usize = 2;
        // Both are held as blocks on every device.
        const FORMATS: [PixelFormat; 6] = [
            PixelFormat::ASTC8x4LDR,
            PixelFormat::ASTC4x2LDR,
            PixelFormat::RGBA8Unorm,
            PixelFormat::BGRA8Unorm,
            PixelFormat::RGBA8UnormSRGB,
            PixelFormat::RGBA8Unorm,
        ];
        const PLAIN: usize = FORMATS.len() - UNPACKED;
        let library = library();
        each_device(|name, _, device| {
            // An index each time one is made.
            (device.grant_indices(IndexClass::Texture, FIRST, STEPS)).expect("the indices");
            let mut indices = FIRST..FIRST + STEPS;
            let reader = Reader::new(name, &device, &library);
            let event = device.new_shared_event().expect("an event");
            let queues = [0, 1].map(|_| device.new_command_queue(16).expect("a queue"));
            let mut random = Random(0x9E6C_63D0_876A_3F35);
            let mut fresh = |of: usize| {
                let index = indices.next().expect("an index");
                made(name, &device, &array(FORMATS[of]), index)
            };
            let mut textures: Vec<Texture> = (0..FORMATS.len()).map(&mut fresh).collect();
            let mut kept: Vec<Kept> = (FORMATS[..UNPACKED].iter())
                .map(|&format| Kept::new(&array(format)))
                .collect();
            let mut texels: Vec<Texels> = (0..PLAIN).map(|_| Texels::new()).collect();
            let mut sent: Vec<Sent> = Vec::new();
            for step in 0..STEPS {
                let what = format!("{name}: step {step}");
                // One goes, whatever still uses it, and another takes its place, written whole; at
                // the start each does.
                let again = match (step, random.below(4)) {
                    (0, _) => 0..FORMATS.len(),
                    (_, 0) => {
                        let of = random.below(FORMATS.len() as u32) as usize;
                        of..of + 1
                    }
                    _ => 0..0,
                };
                for of in again {
                    textures[of] = fresh(of);
                    sent.iter_mut().for_each(|sent| sent.uses &= !(1 << of));
                    for (level, slice) in (0..LEVELS).flat_map(|l| (0..SLICES).map(move |s| (l, s)))
                    {
                        match of.checked_sub(UNPACKED) {
                            None => {
                                let at = At {
                                    level,
                                    slice,
                                    first: [0, 0],
                                    count: kept[of].blocks_of(level),
                                };
                                let blocks = random.blocks(at.count[0] * at.count[1]);
                                replaced(&what, &textures[of], &mut kept[of], &at, &blocks);
                            }
                            Some(plain) => {
                                let all = &mut texels[plain].0[(level * SLICES + slice) as usize];
                                *all = random.bytes(all.len() as u32);
                                put(&textures[of], level, slice, all);
                            }
                        }
                    }
                }
                // From the host, onto textures no command buffer uses any more.
                for _ in 0..random.below(5) {
                    let of = random.below((UNPACKED + PLAIN) as u32) as usize;
                    let used = |s: &mut Sent| s.uses & 1 << of != 0;
                    sent.extract_if(.., used).for_each(Sent::done);
                    match of.checked_sub(UNPACKED) {
                        None => {
                            let at = kept[of].any(&mut random);
                            let blocks = random.blocks(at.count[0] * at.count[1]);
                            replaced(&what, &textures[of], &mut kept[of], &at, &blocks);
                        }
                        Some(plain) => {
                            let at = Texel::any(&mut random);
                            let bytes = random.bytes(at.len());
                            let region = Region {
                                origin: at.place().origin,
                                size: at.extent(),
                            };
                            let row = u64::from(at.size[0] * 4);
                            let (texture, from) = (&textures[of], (&bytes[..]).into());
                            (texture.replace_region(region, at.level, at.slice, from, row, 0))
                                .unwrap_or_else(|error| panic!("{what}: {error}"));
                            texels[plain].write(&at, &bytes);
                        }
                    }
                }
                let queue = random.below(2) as usize;
                let mut memory = Buffers::sized(&device, 4 << 20);
                let (mut bytes, mut codes) = (Vec::new(), Vec::new());
                let mut uses = 0;
                let mut take = |of: usize| uses |= 1 << of;
                let command_buffer = queues[queue].command_buffer().expect("a command buffer");
                (command_buffer.encode_wait_for_event(event.as_event(), u64::from(step)))
                    .expect("a wait");
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                let copies = if step % 50 == 49 {
                    90
                } else {
                    1 + random.below(10)
                };
                for _ in 0..copies {
                    let block = random.below(UNPACKED as u32) as usize;
                    let plain = random.below(PLAIN as u32) as usize;
                    let row = |bytes_per_row: u32| BufferLayout {
                        offset: 0,
                        bytes_per_row: u64::from(bytes_per_row),
                        bytes_per_image: 0,
                    };
                    let copied = match random.below(8) {
                        0 | 1 => {
                            take(block);
                            let at = kept[block].any(&mut random);
                            let blocks = random.blocks(at.count[0] * at.count[1]);
                            let from = memory.of(&device, &blocks);
                            let (size, to) = (kept[block].region(&at).size, kept[block].place(&at));
                            kept[block].write(&at, &blocks);
                            let row = row(at.count[0] * 16);
                            blit.copy_from_buffer(&from, row, size, &textures[block], to)
                        }
                        2 | 3 => {
                            take(UNPACKED + plain);
                            let at = Texel::any(&mut random);
                            let new = random.bytes(at.len());
                            let from = memory.of(&device, &new);
                            texels[plain].write(&at, &new);
                            let (row, to) = (row(at.size[0] * 4), &textures[UNPACKED + plain]);
                            blit.copy_from_buffer(&from, row, at.extent(), to, at.place())
                        }
                        4 => {
                            // The first and the last are of one format.
                            let (plain, other) = if plain == 0 { (0, 3) } else { (3, 0) };
                            take(UNPACKED + plain);
                            take(UNPACKED + other);
                            let at = Texel::any(&mut random);
                            let moved = texels[plain].read(&at);
                            texels[other].write(&at, &moved);
                            let (from, to) = (UNPACKED + plain, UNPACKED + other);
                            let (from, to) = (&textures[from], &textures[to]);
                            blit.copy_from_texture(from, at.place(), at.extent(), to, at.place())
                        }
                        5 => {
                            take(block);
                            let at = kept[block].any(&mut random);
                            let want = kept[block].read(&at);
                            let out = memory.of(&device, &vec![0xa5; want.len()]);
                            let (size, from) =
                                (kept[block].region(&at).size, kept[block].place(&at));
                            bytes.push((out.clone(), want));
                            let row = row(at.count[0] * 16);
                            blit.copy_from_texture_to_buffer(
                                &textures[block],
                                from,
                                size,
                                &out,
                                row,
                            )
                        }
                        6 => {
                            take(UNPACKED + plain);
                            let at = Texel::any(&mut random);
                            let want = texels[plain].read(&at);
                            let out = memory.of(&device, &vec![0xa5; want.len()]);
                            bytes.push((out.clone(), want));
                            let (row, from) = (row(at.size[0] * 4), &textures[UNPACKED + plain]);
                            blit.copy_from_texture_to_buffer(
                                from,
                                at.place(),
                                at.extent(),
                                &out,
                                row,
                            )
                        }
                        _ => {
                            let want = random.bytes(256);
                            let from = memory.of(&device, &want);
                            let out = memory.of(&device, &[0xa5; 256]);
                            bytes.push((out.clone(), want));
                            blit.copy_from_buffer_to_buffer(&from, 0, &out, 0, 256)
                        }
                    };
                    copied.unwrap_or_else(|error| panic!("{what}: {error}"));
                }
                blit.end_encoding();
                // The kernel reads a level of an unpacked one and of a plain one.
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                (encoder.set_compute_pipeline_state(&reader.array)).expect("the state");
                let (level, slice) = (random.below(LEVELS), random.below(SLICES));
                let block = random.below(UNPACKED as u32) as usize;
                let plain = random.below(2) as usize;
                let [width, height] = kept[block].texels_of(level);
                let mut at: Vec<[u32; 4]> = (0..height)
                    .flat_map(|y| (0..width).map(move |x| [x, y, slice, level]))
                    .collect();
                at.resize(at.len().next_multiple_of(GROUP), at[0]);
                let words: Vec<u8> = at.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
                let places = memory.of(&device, &words);
                let unpacked =
                    (kept[block].decode).unpacked(kept[block].of(level, slice), [width, height, 1]);
                let mut colours = texels[plain].of(level, slice).clone();
                if plain == 1 {
                    let texels = colours.as_chunks_mut::<4>().0;
                    texels.iter_mut().for_each(|texel| texel.swap(0, 2));
                }
                let want = [unpacked, colours];
                for (of, want) in [block, UNPACKED + plain].into_iter().zip(want) {
                    take(of);
                    let out = memory.of(&device, &vec![0xa5; words.len()]);
                    (encoder.set_texture(Some(&textures[of]), 0))
                        .and_then(|()| encoder.set_buffer(Some(&places), 0, 0))
                        .and_then(|()| encoder.set_buffer(Some(&out), 0, 1))
                        .and_then(|()| {
                            let groups = (at.len() / GROUP) as u32;
                            encoder.dispatch_threadgroups([groups, 1, 1], [GROUP as u32, 1, 1])
                        })
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    codes.push((out, want));
                }
                encoder.end_encoding();
                (command_buffer.encode_signal_event(event.as_event(), u64::from(step) + 1))
                    .expect("a signal");
                (command_buffer.commit()).unwrap_or_else(|error| panic!("{what}: {error}"));
                sent.push(Sent {
                    what,
                    uses,
                    command_buffer,
                    bytes,
                    codes,
                    _memory: memory,
                });
                if sent.len() > 6 {
                    sent.remove(0).done();
                }
            }
            sent.into_iter().for_each(Sent::done);
            for (texture, kept) in textures.iter().zip(&kept) {
                holds(&format!("{name}: at the end"), texture, kept);
            }
            for (texture, texels) in textures[UNPACKED..].iter().zip(&texels) {
                for (level, slice) in (0..LEVELS).flat_map(|l| (0..SLICES).map(move |s| (l, s))) {
                    let want = texels.of(level, slice);
                    let got = texels_of(texture, level, slice, want.len());
                    assert!(
                        got == *want,
                        "{name}: level {level} slice {slice}: a plain texture"
                    );
                }
            }
        });
    }

    /// Views of one: of some of its levels and slices, as a plain 2D texture, and of its sRGB
    /// sibling, each read by a kernel as the same view of the plain texture of its codes, and its
    /// blocks written and read back through it.
    #[test]
    fn every_device_views_an_unpacked_texture() {
        let library = library();
        each_device(|name, _, device| {
            granted(name, &device);
            let reader = Reader::new(name, &device, &library);
            let mut random = Random(0x94D0_49BB_1331_11EB);
            for (format, sibling) in [
                (PixelFormat::ASTC4x2LDR, PixelFormat::ASTC4x2LDR),
                (PixelFormat::ASTC8x8LDR, PixelFormat::ASTC8x8SRGB),
                (PixelFormat::ASTC5x4SRGB, PixelFormat::ASTC5x4LDR),
                (PixelFormat::ETC2RGB8, PixelFormat::ETC2RGB8SRGB),
                (PixelFormat::EACRGBA8SRGB, PixelFormat::EACRGBA8),
                (PixelFormat::EACR11Snorm, PixelFormat::EACR11Snorm),
            ] {
                let what = format!("{name}: {format:?}");
                let d = array(format);
                let mut plain = d;
                plain.pixel_format = codes(format);
                let texture = made(&what, &device, &d, FIRST);
                let reference = made(&what, &device, &plain, FIRST + 1);
                if !unpacked(&what, &texture) {
                    continue;
                }
                let view = |of: &Texture, format, index| {
                    (of.new_texture_view(format, TextureType::Type2D, 1..3, 2..3, Some(index)))
                        .unwrap_or_else(|error| panic!("{what}: a view: {error}"))
                };
                let plain_sibling = codes(sibling);
                let views = [
                    [
                        view(&texture, format, FIRST + 2),
                        view(&reference, plain.pixel_format, FIRST + 3),
                    ],
                    [
                        view(&texture, sibling, FIRST + 4),
                        view(&reference, plain_sibling, FIRST + 5),
                    ],
                ];
                let mut kept = Kept::new(&d);
                for (n, [ours, theirs]) in views.iter().enumerate() {
                    let what = format!("{what}: view {n}");
                    assert!(unpacked(&what, ours));
                    // Level 1 of the view is level 2 of the texture, its slice 0 the third.
                    let count = kept.blocks_of(2);
                    let at = At {
                        level: 2,
                        slice: 2,
                        first: [0, 0],
                        count,
                    };
                    let blocks = blocks_for(&mut random, kept.decode, count[0] * count[1]);
                    put(ours, 1, 0, &blocks);
                    kept.write(&at, &blocks);
                    assert_eq!(texels_of(ours, 1, 0, blocks.len()), blocks, "{what}");
                    holds(&what, &texture, &kept);
                    let [width, height] = kept.texels_of(2);
                    let codes = kept.decode.unpacked(&blocks, [width, height, 1]);
                    put(&reference, 2, 2, &codes);
                    let got = reader.level(&what, &device, ours, [1, 0]);
                    let want = reader.level(&what, &device, theirs, [1, 0]);
                    assert!(got == want, "{what}: other texels");
                    reader.same(&what, &device, (&texture, &kept), &reference, [2, 2]);
                }
                // A copy between two views writes the texture's blocks.
                let from = &views[0][0];
                let to = view(&texture, format, FIRST + 6);
                let count = [1, 1];
                let place = |level, x| TexturePlace {
                    slice: 0,
                    level,
                    origin: [x, 0, 0],
                };
                let extent = kept.decode.block_extent();
                blitted(&what, &reader.queue, |blit| {
                    let size = [extent[0], extent[1], 1];
                    blit.copy_from_texture(from, place(1, 0), size, &to, place(0, extent[0]))
                });
                let at = |level, x| At {
                    level,
                    slice: 2,
                    first: [x, 0],
                    count,
                };
                let blocks = kept.read(&at(2, 0));
                kept.write(&at(1, 1), &blocks);
                holds(&what, &texture, &kept);
                reader.same(&what, &device, (&texture, &kept), &reference, [1, 2]);
            }
        });
    }

    /// The saved contents of one, given to a new texture, are its blocks again, and unpacked.
    #[test]
    fn every_device_restores_an_unpacked_texture_s_contents() {
        let library = library();
        each_device(|name, _, device| {
            granted(name, &device);
            let reader = Reader::new(name, &device, &library);
            let mut random = Random(0xBF58_476D_1CE4_E5B9);
            for storage_mode in [StorageMode::Shared, StorageMode::Private] {
                for format in [
                    PixelFormat::ASTC8x4LDR,
                    PixelFormat::ASTC5x4SRGB,
                    PixelFormat::ETC2RGB8SRGB,
                    PixelFormat::EACR11Unorm,
                ] {
                    let what = format!("{name}: {format:?} {storage_mode:?}");
                    let d = array(format);
                    let source = made(&what, &device, &d, FIRST);
                    let mut kept = Kept::new(&d);
                    for (level, slice) in (0..LEVELS).flat_map(|l| (0..SLICES).map(move |s| (l, s)))
                    {
                        let count = kept.blocks_of(level);
                        let at = At {
                            level,
                            slice,
                            first: [0, 0],
                            count,
                        };
                        let blocks = blocks_for(&mut random, kept.decode, count[0] * count[1]);
                        replaced(&what, &source, &mut kept, &at, &blocks);
                    }
                    let (_, pieces) = save(&what, &source);
                    let whole = kept.blocks.concat();
                    assert_eq!(pieces.concat().len(), whole.len(), "{what}");
                    let mut into = d;
                    into.storage_mode = storage_mode;
                    let restored = made(&what, &device, &into, FIRST + 1);
                    let info = (restored.contents_info())
                        .unwrap_or_else(|error| panic!("{what}: {error}"))
                        .unwrap_or_else(|| panic!("{what}: nothing to save"));
                    restore(&what, &restored, &info, &pieces);
                    assert_eq!(save(&what, &restored).1, pieces, "{what}: other pieces");
                    if storage_mode == StorageMode::Shared {
                        holds(&what, &restored, &kept);
                    }
                    if !unpacked(&what, &restored) {
                        continue;
                    }
                    let mut plain = d;
                    plain.pixel_format = codes(format);
                    let reference = made(&what, &device, &plain, FIRST + 2);
                    for at in (0..LEVELS).flat_map(|l| (0..SLICES).map(move |s| [l, s])) {
                        reader.same(&what, &device, (&restored, &kept), &reference, at);
                    }
                }
            }
        });
    }

    /// Tiles copied into one by an encoder share their barriers, however many they are, and tiles
    /// `replaceRegion` writes share theirs; one onto blocks the encoder wrote before starts anew.
    #[test]
    fn every_device_s_tiles_share_their_barriers() {
        each_device(|name, _, device| {
            granted(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut d = TextureDescriptor::new(
                TextureType::Type2D,
                PixelFormat::ASTC8x4LDR,
                32 * 8,
                16 * 4,
            );
            (d.storage_mode, d.usage) = (StorageMode::Shared, TextureUsage::SHADER_READ);
            let texture = made(name, &device, &d, FIRST);
            let mut buffers = Buffers::sized(&device, 1 << 16);
            // A tile is 4 x 4 blocks: 32 of them fill the texture.
            let tile = Random(7).blocks(16);
            let buffer = buffers.of(&device, &tile);
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: 64,
                bytes_per_image: 0,
            };
            let place = |n: u32| TexturePlace {
                slice: 0,
                level: 0,
                origin: [n % 8 * 32, n / 8 % 4 * 16, 0],
            };
            let counted = |tiles: u32| {
                let before = device.counters().metrics();
                blitted(name, &queue, |blit| {
                    (0..tiles).try_for_each(|n| {
                        blit.copy_from_buffer(&buffer, layout, [32, 16, 1], &texture, place(n))
                    })
                });
                let after = device.counters().metrics();
                [
                    after.blit_barriers - before.blit_barriers,
                    after.texture_unpacks - before.texture_unpacks,
                ]
            };
            counted(1);
            assert_eq!(counted(1), [3, 1], "{name}: a tile alone");
            assert_eq!(counted(32), [3, 32], "{name}: thirty-two apart");
            assert_eq!(counted(33), [6, 33], "{name}: one over the first");
            let uploads = |tiles: u32| {
                texels_of(&texture, 0, 0, 32 * 16 * 16);
                let before = device.counters().metrics();
                for n in 0..tiles {
                    let region = Region {
                        origin: place(n).origin,
                        size: [32, 16, 1],
                    };
                    (texture.replace_region(region, 0, 0, (&tile[..]).into(), 64, 0))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                }
                texels_of(&texture, 0, 0, 32 * 16 * 16);
                let after = device.counters().metrics();
                [
                    after.upload_barriers - before.upload_barriers,
                    after.texture_unpacks - before.texture_unpacks,
                ]
            };
            let [one, unpacks] = uploads(1);
            assert_eq!(unpacks, 1, "{name}");
            assert_eq!(uploads(32), [one, 32], "{name}: thirty-two apart");
            assert_eq!(uploads(33), [one + 3, 33], "{name}: one over the first");
        });
    }

    /// What reads the blocks a `replaceRegion` then writes.
    #[derive(Clone, Copy, Debug)]
    enum Reads {
        /// `getBytes`, which completes.
        Host,
        /// A copy of a blit encoder into a buffer, submitted and not waited for.
        ToBuffer,
        /// One into another texture held as its blocks, whose unpack reads that one's.
        Across,
    }

    /// The blocks are read, then the same ones written with `replaceRegion`, then drawn from by a
    /// kernel: in the commit that takes the upload, or in the one after it. The reader has the
    /// blocks as they were and the kernel the texels of the new ones, and the layer's
    /// synchronization validation, where it is on, finds no two uses unordered. The reader's
    /// submission goes before the call: as any texture's, the upload runs ahead of a command buffer
    /// committed before the call that goes in one submission with the next, and Metal orders the
    /// call with no GPU work at all.
    #[test]
    fn every_device_orders_a_replace_behind_the_blocks_readers() {
        let library = library();
        each_device(|name, _, device| {
            granted(name, &device);
            let reader = Reader::new(name, &device, &library);
            let mut random = Random(0x94D0_49BB_1331_11EB);
            let format = PixelFormat::ASTC8x4SRGB;
            let d = array(format);
            let mut plain = d;
            plain.pixel_format = codes(format);
            let texture = made(name, &device, &d, FIRST);
            let other = made(name, &device, &d, FIRST + 1);
            let reference = made(name, &device, &plain, FIRST + 2);
            let mut kept = Kept::new(&d);
            let count = kept.blocks_of(0);
            let at = At {
                level: 0,
                slice: 1,
                first: [0, 0],
                count,
            };
            let row = u64::from(count[0] * 16);
            let len = (row * u64::from(count[1])) as usize;
            let mut buffers = Buffers::sized(&device, 1 << 18);
            let out = buffers.of(&device, &vec![0; len]);
            let (size, place) = (kept.region(&at).size, kept.place(&at));
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: row,
                bytes_per_image: 0,
            };
            for reads in [Reads::Host, Reads::ToBuffer, Reads::Across] {
                for commits in [1, 2] {
                    let what = format!("{name}: {reads:?}: {commits} commits");
                    let old = random.blocks(count[0] * count[1]);
                    replaced(&what, &texture, &mut kept, &at, &old);
                    let copying =
                        |encode: &dyn Fn(&mut BlitCommandEncoder) -> Result<(), Error>| {
                            let copying = reader.queue.command_buffer().expect("a command buffer");
                            let mut blit = copying.blit_command_encoder().expect("an encoder");
                            encode(&mut blit).unwrap_or_else(|error| panic!("{what}: {error}"));
                            blit.end_encoding();
                            submitted(&what, &device, &copying);
                            copying
                        };
                    let first = match reads {
                        Reads::Host => {
                            let got = texels_of(&texture, 0, 1, len);
                            assert!(got == old, "{what}: the host's blocks");
                            None
                        }
                        Reads::ToBuffer => Some(copying(&|blit| {
                            blit.copy_from_texture_to_buffer(&texture, place, size, &out, layout)
                        })),
                        Reads::Across => Some(copying(&|blit| {
                            blit.copy_from_texture(&texture, place, size, &other, place)
                        })),
                    };
                    let new = random.blocks(count[0] * count[1]);
                    replaced(&what, &texture, &mut kept, &at, &new);
                    if commits == 2 {
                        // One that names neither the texture nor its blocks takes the upload.
                        let takes = reader.queue.command_buffer().expect("a command buffer");
                        takes.commit().expect("a commit");
                    }
                    reader.same(&what, &device, (&texture, &kept), &reference, [0, 1]);
                    if let Some(first) = first {
                        finished(&what, &first);
                        assert_eq!(first.error(), None, "{what}");
                    }
                    match reads {
                        Reads::Host => {}
                        Reads::ToBuffer => assert!(bytes_of(&out)[..len] == old, "{what}: buffer"),
                        Reads::Across => {
                            let got = texels_of(&other, 0, 1, len);
                            assert!(got == old, "{what}: the other texture's blocks");
                        }
                    }
                    assert!(texels_of(&texture, 0, 1, len) == new, "{what}: its own");
                }
            }
        });
    }

    /// `answer` is the refusal of a texture of `format` no Vulkan format holds.
    #[track_caller]
    fn refused<T>(what: &str, format: PixelFormat, answer: Result<T, Error>) {
        match answer {
            Err(Error::Unsupported(Gap::TextureFormat {
                pixel_format,
                cause: TextureFormatCause::Conversion,
            })) => assert_eq!(pixel_format, format, "{what}"),
            Err(other) => panic!("{what}: refused as {other:?}"),
            Ok(_) => panic!("{what}: taken"),
        }
    }

    /// What no one taught the blocks is refused: a texture in a heap or over a buffer, in the words
    /// it had, and of one held as its blocks a mipmap generation and a copy to and from another
    /// format's texture of the same block size. None of them leaves a trace in the blocks.
    #[test]
    fn every_device_refuses_what_does_not_know_the_blocks() {
        each_device(|name, _, device| {
            granted(name, &device);
            let format = PixelFormat::ASTC8x4LDR;
            let mut private = array(format);
            private.storage_mode = StorageMode::Private;
            let fit = device.heap_texture_size_and_align(&private);
            refused(&format!("{name}: a heap's size"), format, fit);
            let (block, heap) = private_heap(name, &device);
            let placed = device.new_heap_texture(&private, Some(FIRST), heap, 0);
            refused(&format!("{name}: in a heap"), format, placed);
            drop(block);

            let mut buffers = Buffers::sized(&device, 1 << 18);
            let buffer = buffers.of(&device, &vec![0; 1 << 16]);
            let mut flat = TextureDescriptor::new(TextureType::Type2D, format, 64, 64);
            (flat.storage_mode, flat.usage) = (StorageMode::Shared, TextureUsage::SHADER_READ);
            for (what, answer) in [
                (
                    "over a buffer",
                    buffer.new_texture(&flat, Some(FIRST), 0, 256),
                ),
                (
                    "tiled over a buffer",
                    buffer.new_tiled_texture(&flat, Some(FIRST), 0, 256),
                ),
                ("tiled", device.new_tiled_texture(&flat, Some(FIRST))),
            ] {
                match answer {
                    Err(error) => println!("unpacked: {name}: {what}: {error}"),
                    Ok(_) => panic!("{name}: {what}: made"),
                }
            }

            let d = array(format);
            let texture = made(name, &device, &d, FIRST);
            assert!(unpacked(name, &texture));
            let mut other = d;
            other.pixel_format = PixelFormat::RGBA32Uint;
            let other = made(name, &device, &other, FIRST + 1);
            let mut kept = Kept::new(&d);
            let at = At {
                level: 0,
                slice: 0,
                first: [0, 0],
                count: kept.blocks_of(0),
            };
            let blocks = Random(11).blocks(at.count[0] * at.count[1]);
            replaced(name, &texture, &mut kept, &at, &blocks);
            let queue = device.new_command_queue(4).expect("a queue");
            // What a program may call on every texture is taken, and changes nothing.
            blitted(name, &queue, |blit| {
                blit.optimize_contents_for_gpu_access(&texture)?;
                blit.optimize_contents_for_gpu_access_of_level(&texture, 1, 1)?;
                blit.optimize_contents_for_cpu_access(&texture)?;
                blit.optimize_contents_for_cpu_access_of_level(&texture, 1, 1)
            });
            blitted(name, &queue, |blit| {
                let place = TexturePlace {
                    slice: 0,
                    level: 0,
                    origin: [0; 3],
                };
                let size = [8, 4, 1];
                for (what, answer) in [
                    ("mipmaps", blit.generate_mipmaps(&texture)),
                    (
                        "to another format",
                        blit.copy_from_texture(&texture, place, size, &other, place),
                    ),
                    (
                        "from another format",
                        blit.copy_from_texture(&other, place, size, &texture, place),
                    ),
                ] {
                    match answer {
                        Err(error) => println!("unpacked: {name}: {what}: {error}"),
                        Ok(()) => panic!("{name}: {what}: encoded"),
                    }
                }
                Ok(())
            });
            holds(name, &texture, &kept);
        });
    }

    /// One of 2048 x 2048 texels in blocks of 4 x 4 holds the 4 MiB of its blocks beside what the
    /// plain texture of its codes holds, and nothing else, by the device's own gauges.
    #[test]
    fn every_device_holds_the_blocks_beside_the_image_alone() {
        each_device(|name, _, device| {
            granted(name, &device);
            let counters = device.counters();
            let held = || {
                let now = counters.gauges();
                now.private_take_bytes + now.texture_block_bytes + now.texture_own_bytes
            };
            let takes = |format| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, 2048, 2048);
                (d.storage_mode, d.usage) = (StorageMode::Private, TextureUsage::SHADER_READ);
                let before = held();
                let texture = made(name, &device, &d, FIRST);
                let (took, blocks) = (held() - before, texture.in_blocks().is_some());
                drop(texture);
                within("the texture", || {
                    counters.gauges().textures == 0 && held() == before
                });
                (took, blocks)
            };
            let (astc, unpacked) = takes(PixelFormat::ASTC4x4LDR);
            let (plain, _) = takes(PixelFormat::RGBA8Unorm);
            println!(
                "unpacked: {name}: 2048 x 2048 ASTC4x4LDR takes {astc} bytes (as blocks and an \
                 image: {unpacked}), RGBA8Unorm {plain}"
            );
            assert!(
                !unpacked || astc == plain + (4 << 20),
                "{name}: {astc} beside {plain}"
            );
        });
    }

    /// One whose usage lets no shader read it is made as any other, and holds what the calls gave.
    #[test]
    fn every_device_moves_the_blocks_of_one_no_shader_reads() {
        each_device(|name, _, device| {
            granted(name, &device);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut random = Random(0xD1B5_4A32_D192_ED03);
            for format in FORMATS {
                for usage in [TextureUsage::RENDER_TARGET, TextureUsage::PIXEL_FORMAT_VIEW] {
                    let what = format!("{name}: {format:?} {usage:?}");
                    let mut d = array(format);
                    d.usage = usage;
                    // A colour render target alone takes an index of the two.
                    let make = |index| {
                        let index = (usage == TextureUsage::RENDER_TARGET).then_some(index);
                        (device.new_texture(&d, index))
                            .unwrap_or_else(|error| panic!("{what}: {error}"))
                    };
                    let (from, to) = (make(FIRST), make(FIRST + 1));
                    let mut kept = Kept::new(&d);
                    holds(&what, &from, &kept);
                    for slice in 0..kept.slices {
                        let at = At {
                            level: 0,
                            slice,
                            first: [0, 0],
                            count: kept.blocks_of(0),
                        };
                        let blocks = random.blocks(at.count[0] * at.count[1]);
                        replaced(&what, &from, &mut kept, &at, &blocks);
                    }
                    blitted(&what, &queue, |blit| {
                        blit.copy_from_texture_to_texture(&from, &to)
                    });
                    holds(&what, &from, &kept);
                    holds(&what, &to, &kept);
                    let blocks = kept.of(0, SLICES - 1);
                    let mut buffers = Buffers::sized(&device, 1 << 16);
                    let out = buffers.of(&device, &vec![0; blocks.len()]);
                    let place = TexturePlace {
                        slice: SLICES - 1,
                        level: 0,
                        origin: [0; 3],
                    };
                    let layout = BufferLayout {
                        offset: 0,
                        bytes_per_row: u64::from(kept.blocks_of(0)[0] * kept.decode.block_bytes()),
                        bytes_per_image: 0,
                    };
                    blitted(&what, &queue, |blit| {
                        blit.copy_from_texture_to_buffer(
                            &to,
                            place,
                            [SIZE[0], SIZE[1], 1],
                            &out,
                            layout,
                        )
                    });
                    assert!(
                        bytes_of(&out)[..blocks.len()] == blocks[..],
                        "{what}: the buffer"
                    );
                }
            }
        });
    }

    /// The memory of the blocks, of the image and of the texels between them goes back: as much is
    /// held after forty textures as after ten, and none once the device is gone.
    #[test]
    fn every_device_gives_back_what_the_blocks_held() {
        each_device(|name, _, device| {
            granted(name, &device);
            let counters = device.counters();
            let d = array(PixelFormat::ASTC4x2SRGB);
            let mut held = Vec::new();
            for round in 0..40 {
                let texture = made(name, &device, &d, FIRST);
                put(&texture, 0, 0, &Random(round + 1).blocks(16 * 22));
                drop(texture);
                within("the texture", || counters.gauges().textures == 0);
                held.push(counters.gauges().blocks);
            }
            assert!(held[39] <= held[9], "{name}: blocks held: {held:?}");
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        });
    }

    /// One whose texels pass 16 MiB goes through the passing memory in two pieces, from a buffer
    /// and from the host. A plain texture filled of the same buffer right ahead of it and right
    /// behind it, in the same encoder, holds the buffer's bytes.
    #[test]
    fn every_device_unpacks_one_longer_than_the_passing_memory() {
        const SIDES: [u32; 2] = self::SIZE;
        const SIZE: [u32; 2] = [2048, 2304];
        let library = library();
        each_device(|name, _, device| {
            granted(name, &device);
            let reader = Reader::new(name, &device, &library);
            let format = PixelFormat::ASTC8x4LDR;
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIZE[0], SIZE[1]);
            (d.storage_mode, d.usage) = (StorageMode::Shared, TextureUsage::SHADER_READ);
            let mut plain = d;
            plain.pixel_format = codes(format);
            let texture = made(name, &device, &d, FIRST);
            let reference = made(name, &device, &plain, FIRST + 1);
            let beside = made(name, &device, &array(PixelFormat::RGBA8Unorm), FIRST + 2);
            let kept = Kept::new(&d);
            let decode = kept.decode;
            let [across, down] = kept.blocks_of(0);
            // A texel of every row, which columns of blocks near and far take by turns.
            let points: Vec<[u32; 4]> = (0..SIZE[1])
                .map(|y| [(y * 37 + y / 3) % SIZE[0], y, 0, 0])
                .collect();
            let mut random = Random(0x2545_F491_4F6C_DD1D);
            for from_host in [false, true] {
                let what = format!("{name}: from the host: {from_host}");
                let blocks = random.blocks(across * down);
                let before = device.counters().metrics().texture_unpacks;
                match from_host {
                    true => put(&texture, 0, 0, &blocks),
                    false => {
                        let mut buffers = Buffers::sized(&device, 4 << 20);
                        let buffer = buffers.of(&device, &blocks);
                        let layout = BufferLayout {
                            offset: 0,
                            bytes_per_row: u64::from(across * 16),
                            bytes_per_image: 0,
                        };
                        let place = TexturePlace {
                            slice: 0,
                            level: 0,
                            origin: [0; 3],
                        };
                        let size = [SIZE[0], SIZE[1], 1];
                        let row = SIDES[0] * 4;
                        let texels = |slice: u32| {
                            let mut layout = layout;
                            layout.offset = u64::from(slice * row * SIDES[1]);
                            layout.bytes_per_row = u64::from(row);
                            (layout, TexturePlace { slice, ..place })
                        };
                        blitted(&what, &reader.queue, |blit| {
                            let plain = [SIDES[0], SIDES[1], 1];
                            let (from, to) = texels(0);
                            blit.copy_from_buffer(&buffer, from, plain, &beside, to)?;
                            blit.copy_from_buffer(&buffer, layout, size, &texture, place)?;
                            let (from, to) = texels(1);
                            blit.copy_from_buffer(&buffer, from, plain, &beside, to)
                        });
                        let len = (row * SIDES[1]) as usize;
                        for (slice, want) in (0..2).zip(blocks.chunks(len)) {
                            assert!(texels_of(&beside, 0, slice, len) == want, "{what}: {slice}");
                        }
                    }
                }
                put(
                    &reference,
                    0,
                    0,
                    &decode.unpacked(&blocks, [SIZE[0], SIZE[1], 1]),
                );
                let got = reader.texels(&what, &device, &texture, &points);
                let want = reader.texels(&what, &device, &reference, &points);
                let wrong = got.iter().zip(&want).position(|(got, want)| got != want);
                assert_eq!(wrong.map(|n| points[n]), None, "{what}: another texel");
                let unpacks = device.counters().metrics().texture_unpacks - before;
                assert!(unpacks >= 2, "{what}: {unpacks} dispatches");
                assert!(from_host || unpacks == 2, "{what}: {unpacks} dispatches");
                assert!(texels_of(&texture, 0, 0, blocks.len()) == blocks, "{what}");
            }
        });
    }

    /// Takes Private blocks of `lens`, the longest first, until the device, held to the
    /// allocations it has, answers its limit for each.
    fn filled(name: &str, device: &Device, lens: &[u64]) -> Vec<Block> {
        let live = u32::try_from(device.counters().gauges().blocks).expect("a count");
        let cap = &device.core().stands.allocation_cap;
        cap.store(live, std::sync::atomic::Ordering::Relaxed);
        let mut taken = Vec::new();
        // The image can only use ordinary Private blocks. The unpack arena takes
        // memory for buffers alone, which can have its own stock on a discrete GPU.
        let mut fill = |take: fn(&Device, MemoryClass, u64) -> Result<Block, Error>| {
            for &len in lens {
                loop {
                    match take(device, MemoryClass::Private, len) {
                        Ok(block) => taken.push(block),
                        Err(error) => {
                            at_the_limit::<Block>(name, "a filler", Err(error));
                            break;
                        }
                    }
                }
            }
        };
        fill(Device::take_block);
        if device.keeps_buffer_blocks_apart() {
            fill(Device::take_buffer_block);
        }
        taken
    }

    /// `answer` is the limit of the device's allocations.
    #[track_caller]
    fn at_the_limit<T>(name: &str, what: &str, answer: Result<T, Error>) {
        match answer {
            Err(Error::Limit(Limit::MemoryAllocations { .. })) => {}
            Err(other) => panic!("{name}: {what}: {other}"),
            Ok(_) => panic!("{name}: {what}: went with no memory left"),
        }
    }

    /// With no memory left the make fails, at the blocks and at the image behind them; a
    /// `replaceRegion` fails as it asks for the passing memory, and a command buffer whose
    /// encoder could take none fails at its commit. Each leaves what the texture held and nothing
    /// of its own; with memory again the same calls go.
    #[test]
    fn every_device_fails_the_call_whose_memory_there_is_none_of() {
        const MIB: u64 = 1 << 20;
        let library = library();
        each_device(|name, _, device| {
            granted(name, &device);
            let reader = Reader::new(name, &device, &library);
            let format = PixelFormat::ASTC8x4LDR;
            let describe = |width, height| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, height);
                (d.storage_mode, d.usage) = (StorageMode::Shared, TextureUsage::SHADER_READ);
                d
            };
            // 1 MiB of blocks, and 8 MiB of texels to pass.
            let d = describe(2048, 1024);
            let texture = made(name, &device, &d, FIRST);
            let mut plain = d;
            plain.pixel_format = codes(format);
            let reference = made(name, &device, &plain, FIRST + 1);
            let mut kept = Kept::new(&d);
            let count = kept.blocks_of(0);
            let whole = At {
                level: 0,
                slice: 0,
                first: [0, 0],
                count,
            };
            let points: Vec<[u32; 4]> = (0..1024).map(|y| [(y * 37) % 2048, y, 0, 0]).collect();
            let mut random = Random(0x5851_F42D_4C95_7F2D);
            let mut blocks = || random.blocks(count[0] * count[1]);
            let same = |kept: &Kept, what: &str| {
                let what = format!("{name}: {what}");
                let held = texels_of(&texture, 0, 0, kept.of(0, 0).len());
                assert!(held == *kept.of(0, 0), "{what}: other blocks");
                let codes = kept.decode.unpacked(kept.of(0, 0), [2048, 1024, 1]);
                put(&reference, 0, 0, &codes);
                let got = reader.texels(&what, &device, &texture, &points);
                let want = reader.texels(&what, &device, &reference, &points);
                assert!(got == want, "{what}: other texels");
            };
            replaced(name, &texture, &mut kept, &whole, &blocks());
            same(&kept, "before");
            let next = blocks();
            let mut buffers = Buffers::sized(&device, 2 * MIB);
            let buffer = buffers.of(&device, &next);
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(count[0] * 16),
                bytes_per_image: 0,
            };
            let place = TexturePlace {
                slice: 0,
                level: 0,
                origin: [0; 3],
            };
            assert!(
                device
                    .wait_idle(std::time::Duration::from_secs(60))
                    .expect("idle"),
                "{name}"
            );
            let core = device.core();
            {
                let _stocked = stocked(core);
                // 32 MiB is what the large one's blocks take, of the memory for buffers alone, and
                // its image 256 MiB.
                let large = describe(8192, 8192);
                let blocks_of_it = device.take_buffer_block(MemoryClass::Private, 32 * MIB);
                let blocks_of_it = blocks_of_it.unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut taken = filled(name, &device, &[4 * MIB, MIB]);
                let textures = device.counters().gauges().textures;
                at_the_limit(
                    name,
                    "the blocks",
                    device.new_texture(&large, Some(FIRST + 2)),
                );
                (device.release_block(blocks_of_it))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                at_the_limit(
                    name,
                    "the image",
                    device.new_texture(&large, Some(FIRST + 2)),
                );
                assert_eq!(device.counters().gauges().textures, textures, "{name}");
                // What the failed make took is free again, all of it.
                let again = device.take_buffer_block(MemoryClass::Private, 32 * MIB);
                taken.push(again.unwrap_or_else(|error| panic!("{name}: the blocks': {error}")));

                let row = u64::from(count[0] * 16);
                let region = kept.region(&whole);
                let bytes = (&next[..]).into();
                let answer = texture.replace_region(region, 0, 0, bytes, row, 0);
                at_the_limit(name, "the passing memory of a replace", answer);

                let command_buffer = reader.queue.command_buffer().expect("a command buffer");
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                (blit.copy_from_buffer(&buffer, layout, region.size, &texture, place))
                    .unwrap_or_else(|error| panic!("{name}: the copy: {error}"));
                blit.end_encoding();
                match command_buffer.commit() {
                    Err(error @ Error::Vulkan { .. }) => {
                        println!("unpacked: {name}: the commit: {error}")
                    }
                    other => panic!("{name}: the commit: {other:?}"),
                }
                drop(command_buffer);
                let cap = &core.stands.allocation_cap;
                cap.store(0, std::sync::atomic::Ordering::Relaxed);
                for block in taken {
                    (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
                }
            }
            same(&kept, "after the failures");
            blitted(name, &reader.queue, |blit| {
                blit.copy_from_buffer(&buffer, layout, [2048, 1024, 1], &texture, place)
            });
            kept.write(&whole, &next);
            same(&kept, "with memory again");
        });
    }
}
