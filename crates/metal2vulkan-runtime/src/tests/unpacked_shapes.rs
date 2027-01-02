//! Cubes, cube arrays and 3D textures of ASTC's 8-bit formats, and cubes and arrays of them of ETC2
//! and EAC, whose blocks the runtime unpacks (`crate::texture::blocks`), under a device cfg on every
//! device of the cfg's kind: the two footprints no Vulkan format has on each of them, the others
//! where the device does not sample them.
//!
//! What holds after every call that writes one: its bytes are the blocks written, in every face
//! and plane, and a kernel that reads it by face or by depth reads the texels a plain texture of
//! the same type and codes (`AstcDecode::unpacked`, `EtcDecode::unpacked`) gives, bit for bit. 2D
//! textures and arrays are `super::unpacked_textures`'s.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::coded_blocks::{codes, Coded};
    use crate::tests::command::on_device::{dispatched_on, each_device, finished};
    use crate::tests::draw::on_device::{bytes_of, put, texels_of, Buffers};
    use crate::tests::texture_contents::{restore, save};
    use crate::texture::TextureObject;
    use crate::{
        BlitCommandEncoder, BufferLayout, CommandQueue, ComputePipelineDescriptor,
        ComputePipelineState, Device, Error, FunctionDescriptor, IndexClass, Library, PixelFormat,
        Region, StageSource, StorageMode, Texture, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    /// The threads of a threadgroup: a dispatch's reads are padded to a multiple of it.
    const GROUP: usize = 32;

    /// The first index of the tests' textures.
    const FIRST: u32 = 4096;

    /// The owned synthetic kernels: thread `i` reads at the `i`th `uint4` of `at` (`x`, `y`, the
    /// slice or plane, level) and writes the texel to the `i`th `float4` of `out`. Slice `n` of a
    /// cube array is face `n % 6` of cube `n / 6`.
    const KERNELS: &str = r#"; Owned synthetic kernels.
source_filename = "unpacked_shapes.metal"

define void @us_cube(ptr addrspace(1) %t, ptr addrspace(1) noundef %at, ptr addrspace(1) noundef %out, i32 noundef %gid) {
  %z = zext i32 %gid to i64
  %pa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %at, i64 %z
  %a = load <4 x i32>, ptr addrspace(1) %pa, align 16
  %xy = shufflevector <4 x i32> %a, <4 x i32> poison, <2 x i32> <i32 0, i32 1>
  %f = extractelement <4 x i32> %a, i64 2
  %l = extractelement <4 x i32> %a, i64 3
  %r = tail call { <4 x float>, i8 } @air.read_texture_cube.v4f32(ptr addrspace(1) %t, <2 x i32> %xy, i32 %f, i32 %l, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %po = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %z
  store <4 x float> %v, ptr addrspace(1) %po, align 16
  ret void
}

define void @us_cubes(ptr addrspace(1) %t, ptr addrspace(1) noundef %at, ptr addrspace(1) noundef %out, i32 noundef %gid) {
  %z = zext i32 %gid to i64
  %pa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %at, i64 %z
  %a = load <4 x i32>, ptr addrspace(1) %pa, align 16
  %xy = shufflevector <4 x i32> %a, <4 x i32> poison, <2 x i32> <i32 0, i32 1>
  %s = extractelement <4 x i32> %a, i64 2
  %f = urem i32 %s, 6
  %c = udiv i32 %s, 6
  %l = extractelement <4 x i32> %a, i64 3
  %r = tail call { <4 x float>, i8 } @air.read_texture_cube_array.v4f32(ptr addrspace(1) %t, <2 x i32> %xy, i32 %f, i32 %c, i32 %l, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %po = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %z
  store <4 x float> %v, ptr addrspace(1) %po, align 16
  ret void
}

define void @us_volume(ptr addrspace(1) %t, ptr addrspace(1) noundef %at, ptr addrspace(1) noundef %out, i32 noundef %gid) {
  %z = zext i32 %gid to i64
  %pa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %at, i64 %z
  %a = load <4 x i32>, ptr addrspace(1) %pa, align 16
  %xyz = shufflevector <4 x i32> %a, <4 x i32> poison, <3 x i32> <i32 0, i32 1, i32 2>
  %l = extractelement <4 x i32> %a, i64 3
  %r = tail call { <4 x float>, i8 } @air.read_texture_3d.v4f32(ptr addrspace(1) %t, <3 x i32> %xyz, i32 %l, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %po = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %z
  store <4 x float> %v, ptr addrspace(1) %po, align 16
  ret void
}

declare { <4 x float>, i8 } @air.read_texture_cube.v4f32(ptr addrspace(1), <2 x i32>, i32, i32, i32)
declare { <4 x float>, i8 } @air.read_texture_cube_array.v4f32(ptr addrspace(1), <2 x i32>, i32, i32, i32, i32)
declare { <4 x float>, i8 } @air.read_texture_3d.v4f32(ptr addrspace(1), <3 x i32>, i32, i32)

!air.kernel = !{!0, !10, !20}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @us_cube, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texturecube<float, read>", !"air.arg_name", !"t"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"at"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!8 = !{i32 2, i32 8, i32 0}
!9 = !{!"Metal", i32 4, i32 0, i32 0}
!10 = !{ptr @us_cubes, !1, !11}
!11 = !{!12, !4, !5, !6}
!12 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texturecube_array<float, read>", !"air.arg_name", !"t"}
!20 = !{ptr @us_volume, !1, !21}
!21 = !{!22, !4, !5, !6}
!22 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture3d<float, read>", !"air.arg_name", !"t"}
"#;

    /// The formats: both footprints no Vulkan format has, one whose sides divide no level, and of
    /// ETC2 and EAC one of each size of a block and of a texel.
    const FORMATS: [PixelFormat; 7] = [
        PixelFormat::ASTC4x2LDR,
        PixelFormat::ASTC8x4SRGB,
        PixelFormat::ASTC6x5SRGB,
        PixelFormat::ETC2RGB8SRGB,
        PixelFormat::EACRGBA8,
        PixelFormat::EACR11Unorm,
        PixelFormat::EACRG11Snorm,
    ];

    const LEVELS: u32 = 4;

    /// A cube, an array of two cubes and, of ASTC, a 3D texture, of `format`, each of [`LEVELS`]
    /// levels: the 3D one's planes are 7, 3, 1 and 1.
    fn shapes(format: PixelFormat) -> Vec<TextureDescriptor> {
        let of_astc = matches!(Coded::of(format), Some(Coded::Astc(_)));
        let shapes = [
            (TextureType::Cube, [27, 27, 1], 1),
            (TextureType::CubeArray, [27, 27, 1], 2),
            (TextureType::Type3D, [29, 19, 7], 1),
        ];
        let made = shapes[..if of_astc { 3 } else { 2 }].iter();
        made.map(|&(texture_type, [width, height, depth], array_length)| {
            let mut d = TextureDescriptor::new(texture_type, format, width, height);
            (d.depth, d.array_length, d.mipmap_level_count) = (depth, array_length, LEVELS);
            (d.storage_mode, d.usage) = (StorageMode::Shared, TextureUsage::SHADER_READ);
            d
        })
        .collect()
    }

    /// A box of blocks: of one level, `planes` slices or planes from `plane`.
    #[derive(Clone, Copy, Debug)]
    struct At {
        level: u32,
        plane: u32,
        planes: u32,
        first: [u32; 2],
        count: [u32; 2],
        /// The bytes of a block.
        bytes: u32,
    }

    /// What a texture is to hold: each level's slices or planes, one behind the other, tight.
    struct Kept {
        d: TextureDescriptor,
        decode: Coded,
        levels: Vec<Vec<u8>>,
    }

    impl Kept {
        /// Blocks of zeros, of a texture of `d`.
        fn new(d: &TextureDescriptor) -> Kept {
            let decode = Coded::of(d.pixel_format).expect("a format of blocks");
            let mut kept = Kept {
                d: *d,
                decode,
                levels: Vec::new(),
            };
            kept.levels = (0..LEVELS)
                .map(|level| vec![0; kept.whole(level).len()])
                .collect();
            kept
        }

        fn volume(&self) -> bool {
            self.d.texture_type == TextureType::Type3D
        }

        fn planes(&self, level: u32) -> u32 {
            match self.volume() {
                true => (self.d.depth >> level).max(1),
                false => 6 * self.d.array_length,
            }
        }

        fn texels(&self, level: u32) -> [u32; 2] {
            [self.d.width, self.d.height].map(|side| (side >> level).max(1))
        }

        fn whole(&self, level: u32) -> At {
            let (texels, block) = (self.texels(level), self.decode.block_extent());
            At {
                level,
                plane: 0,
                planes: self.planes(level),
                first: [0, 0],
                count: [0, 1].map(|n| texels[n].div_ceil(block[n])),
                bytes: self.decode.block_bytes(),
            }
        }

        /// Each call's place, region and bytes' planes for `at`: one of a 3D texture, whose region
        /// is deep, and one a slice of a cube.
        fn calls(&self, at: &At) -> Vec<(TexturePlace, [u32; 3], u32)> {
            let (texels, block) = (self.texels(at.level), self.decode.block_extent());
            let first = [0, 1].map(|n| at.first[n] * block[n]);
            let size = [0, 1].map(|n| (at.count[n] * block[n]).min(texels[n] - first[n]));
            let (each, depth) = match self.volume() {
                true => (1, at.planes),
                false => (at.planes, 1),
            };
            (0..each)
                .map(|n| {
                    let (slice, z) = match self.volume() {
                        true => (0, at.plane),
                        false => (at.plane + n, 0),
                    };
                    let place = TexturePlace {
                        slice,
                        level: at.level,
                        origin: [first[0], first[1], z],
                    };
                    (place, [size[0], size[1], depth], n)
                })
                .collect()
        }

        /// The first byte in its level of each row of blocks of `at`, and the bytes of one.
        fn rows(&self, at: &At) -> (Vec<usize>, usize) {
            let [across, down] = self.whole(at.level).count;
            let rows = (at.plane..at.plane + at.planes)
                .flat_map(|plane| (0..at.count[1]).map(move |y| (plane, y)))
                .map(|(plane, y)| (plane * down + at.first[1] + y) * across + at.first[0])
                .map(|row| (row * at.bytes) as usize)
                .collect();
            (rows, (at.count[0] * at.bytes) as usize)
        }

        /// The blocks of `at`, tight.
        fn read(&self, at: &At) -> Vec<u8> {
            let (rows, len) = self.rows(at);
            let of = &self.levels[at.level as usize];
            (rows.iter().flat_map(|&row| of[row..row + len].to_vec())).collect()
        }

        /// Writes `blocks`, tight, over `at`.
        fn write(&mut self, at: &At, blocks: &[u8]) {
            let (rows, len) = self.rows(at);
            let of = &mut self.levels[at.level as usize];
            for (row, blocks) in rows.iter().zip(blocks.chunks(len)) {
                of[*row..row + len].copy_from_slice(blocks);
            }
        }
    }

    impl At {
        fn len(&self) -> usize {
            (self.planes * self.count[0] * self.count[1] * self.bytes) as usize
        }
    }

    /// How the rows and images of a box's blocks lie in bytes: each row a block longer than its
    /// own, each image a row longer, from `offset`.
    struct Loose {
        offset: u64,
        row: u64,
        image: u64,
    }

    impl Loose {
        fn of(at: &At, offset: u64) -> Loose {
            let row = u64::from((at.count[0] + 1) * at.bytes);
            Loose {
                offset,
                row,
                image: row * u64::from(at.count[1] + 1),
            }
        }

        /// The layout of the call for the box's `n`th image.
        fn layout(&self, n: u32) -> BufferLayout {
            BufferLayout {
                offset: self.offset + u64::from(n) * self.image,
                bytes_per_row: self.row,
                bytes_per_image: self.image,
            }
        }

        /// `blocks`, tight, laid so, and 0xa5 in every byte between.
        fn laid(&self, at: &At, blocks: &[u8]) -> Vec<u8> {
            let len = self.offset + u64::from(at.planes) * self.image;
            let mut bytes = vec![0xa5; len as usize];
            for (n, row) in blocks.chunks((at.count[0] * at.bytes) as usize).enumerate() {
                let (plane, y) = (
                    n as u64 / u64::from(at.count[1]),
                    n as u64 % u64::from(at.count[1]),
                );
                let from = (self.offset + plane * self.image + y * self.row) as usize;
                bytes[from..from + row.len()].copy_from_slice(row);
            }
            bytes
        }
    }

    /// A small generator, seeded.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        /// Blocks for `at` of `decode`'s: of ASTC two in three of one colour each, every other any
        /// 16 bytes, which are often error blocks, and of ETC2 and EAC, whose every block is valid,
        /// as drawn.
        fn blocks(&mut self, decode: Coded, at: &At) -> Vec<u8> {
            if let Coded::Etc(_) = decode {
                let words = (0..at.len() / 8).flat_map(|_| self.next().to_le_bytes());
                return words.collect();
            }
            (0..at.len() / 16)
                .flat_map(|_| {
                    let [low, high] = [self.next(), self.next()];
                    let low = match high % 3 {
                        // A void-extent block with no extent: its colour is the high half.
                        0 | 1 => 0xffff_ffff_ffff_fdfc,
                        _ => low,
                    };
                    [low.to_le_bytes(), self.next().to_le_bytes()].concat()
                })
                .collect()
        }
    }

    /// The kernels on one device, and what they read with.
    struct Reader {
        queue: CommandQueue,
        cube: ComputePipelineState,
        cubes: ComputePipelineState,
        volume: ComputePipelineState,
    }

    impl Reader {
        fn new(name: &str, device: &Device, library: &Library) -> Reader {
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
                cube: state("us_cube"),
                cubes: state("us_cubes"),
                volume: state("us_volume"),
            }
        }

        /// The bytes of the floats a kernel reads of every texel of `level` of `texture`, which is
        /// of `kept`'s type and size.
        #[track_caller]
        fn level(
            &self,
            what: &str,
            device: &Device,
            texture: &Texture,
            (kept, level): (&Kept, u32),
        ) -> Vec<u8> {
            let state = match kept.d.texture_type {
                TextureType::Cube => &self.cube,
                TextureType::CubeArray => &self.cubes,
                _ => &self.volume,
            };
            let [width, height] = kept.texels(level);
            let mut at: Vec<[u32; 4]> = (0..kept.planes(level))
                .flat_map(|plane| (0..height).map(move |y| (plane, y)))
                .flat_map(|(plane, y)| (0..width).map(move |x| [x, y, plane, level]))
                .collect();
            let texels = at.len();
            at.resize(texels.next_multiple_of(GROUP), at[0]);
            let words: Vec<u8> = at.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
            let mut buffers = Buffers::sized(device, 1 << 20);
            let from = buffers.of(device, &words);
            let out = buffers.of(device, &vec![0xa5; words.len()]);
            dispatched_on(what, &self.queue, state, |encoder| {
                encoder.set_texture(Some(texture), 0)?;
                encoder.set_buffer(Some(&from), 0, 0)?;
                encoder.set_buffer(Some(&out), 0, 1)?;
                let groups = (at.len() / GROUP) as u32;
                encoder.dispatch_threadgroups([groups, 1, 1], [GROUP as u32, 1, 1])
            });
            bytes_of(&out)[..texels * 16].to_vec()
        }

        /// Whether the kernel reads of `texture` at each level the texels of `reference`, a plain
        /// texture of the codes `kept`'s blocks unpack to, which this writes.
        #[track_caller]
        fn same(
            &self,
            what: &str,
            device: &Device,
            (texture, kept): (&Texture, &Kept),
            reference: &Texture,
        ) {
            for level in 0..LEVELS {
                let [width, height] = kept.texels(level);
                let (planes, blocks) = (kept.planes(level), &kept.levels[level as usize]);
                let codes = kept.decode.unpacked(blocks, [width, height, planes]);
                match kept.volume() {
                    true => put(reference, level, 0, &codes),
                    false => {
                        for (slice, codes) in
                            codes.chunks(codes.len() / planes as usize).enumerate()
                        {
                            put(reference, level, slice as u32, codes);
                        }
                    }
                }
                let want = self.level(what, device, reference, (kept, level));
                let got = self.level(what, device, texture, (kept, level));
                let wrong =
                    (got.chunks(16).zip(want.chunks(16))).position(|(got, want)| got != want);
                if let Some(n) = wrong {
                    let n = n as u32;
                    let (x, y, plane) = (n % width, n / width % height, n / width / height);
                    panic!("{what}: level {level} plane {plane}: another texel at {x}, {y}");
                }
            }
        }
    }

    #[track_caller]
    fn made(what: &str, device: &Device, d: &TextureDescriptor, index: u32) -> Texture {
        (device.new_texture(d, Some(index))).unwrap_or_else(|error| panic!("{what}: {error}"))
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

    /// Writes `blocks` over `at` with `replaceRegion`, its rows and images loose.
    #[track_caller]
    fn replaced(what: &str, texture: &Texture, kept: &mut Kept, at: &At, blocks: &[u8]) {
        let loose = Loose::of(at, 0);
        let bytes = loose.laid(at, blocks);
        for (place, size, n) in kept.calls(at) {
            let region = Region {
                origin: place.origin,
                size,
            };
            let from = &bytes[loose.layout(n).offset as usize..];
            (texture.replace_region(
                region,
                place.level,
                place.slice,
                from.into(),
                loose.row,
                loose.image,
            ))
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        }
        kept.write(at, blocks);
    }

    /// Every level of `texture` holds `kept`'s blocks, as `getBytes` answers them.
    #[track_caller]
    fn holds(what: &str, texture: &Texture, kept: &Kept) {
        for (level, want) in kept.levels.iter().enumerate() {
            let slices = match kept.volume() {
                true => 1,
                false => kept.planes(0),
            };
            let len = want.len() / slices as usize;
            for (slice, want) in want.chunks(len).enumerate() {
                let got = texels_of(texture, level as u32, slice as u32, len);
                assert!(
                    got == *want,
                    "{what}: level {level} slice {slice}: other blocks"
                );
            }
        }
    }

    /// Each type of each format: new, it reads what blocks of zeros do in every face and plane; then whole
    /// from the host, in part from the host and from a buffer, in part from another texture, and
    /// out to a buffer, each box some faces or planes deep.
    #[test]
    fn every_device_unpacks_cubes_and_volumes() {
        let library = Library::from_air(&llvm_assemble_text(KERNELS)).expect("the library");
        each_device(|name, _, device| {
            (device.grant_indices(IndexClass::Texture, FIRST, 8)).expect("the indices");
            let reader = Reader::new(name, &device, &library);
            let mut random = Random(0x9E37_79B9_7F4A_7C15);
            for d in FORMATS.into_iter().flat_map(shapes) {
                let what = format!("{name}: {:?} {:?}", d.pixel_format, d.texture_type);
                let texture = made(&what, &device, &d, FIRST);
                let mut kept = Kept::new(&d);
                let ours = texture.in_blocks().is_some();
                let footprint = kept.decode.block_extent();
                assert!(
                    ours || ![[4, 2], [8, 4]].contains(&footprint),
                    "{what}: not unpacked"
                );
                let mut plain = d;
                plain.pixel_format = codes(d.pixel_format);
                let reference = made(&what, &device, &plain, FIRST + 1);
                let same = |step: &str, texture: &Texture, kept: &Kept| {
                    let what = format!("{what}: {step}");
                    holds(&what, texture, kept);
                    if ours {
                        reader.same(&what, &device, (texture, kept), &reference);
                    }
                };
                same("new", &texture, &kept);

                let before = device.counters().metrics().texture_unpacks;
                for level in 0..LEVELS {
                    let at = kept.whole(level);
                    let blocks = random.blocks(kept.decode, &at);
                    replaced(&what, &texture, &mut kept, &at, &blocks);
                }
                same("whole", &texture, &kept);
                let unpacks = device.counters().metrics().texture_unpacks - before;
                // A dispatch a call: one a level of a 3D texture, one a slice of a cube's.
                let calls: usize = (0..LEVELS).map(|l| kept.calls(&kept.whole(l)).len()).sum();
                assert_eq!(
                    unpacks,
                    if ours { calls as u64 } else { 0 },
                    "{what}: unpacks"
                );

                // All but the first block of each row and column, of planes 1 to 3.
                let [across, down] = kept.whole(0).count;
                let inner = At {
                    level: 0,
                    plane: 1,
                    planes: 3,
                    first: [1, 1],
                    count: [across - 1, down - 1],
                    bytes: kept.decode.block_bytes(),
                };
                let blocks = random.blocks(kept.decode, &inner);
                replaced(&what, &texture, &mut kept, &inner, &blocks);
                same("in part from the host", &texture, &kept);

                // One row of blocks of planes 2 to 5, whose images alone lie apart.
                let row = At {
                    plane: 2,
                    planes: 4,
                    first: [0, 1],
                    count: [across, 1],
                    ..inner
                };
                for (n, at) in [inner, row].into_iter().enumerate() {
                    let blocks = random.blocks(kept.decode, &at);
                    let loose = Loose::of(&at, 32);
                    let mut buffers = Buffers::sized(&device, 1 << 20);
                    let from = buffers.of(&device, &loose.laid(&at, &blocks));
                    blitted(&what, &reader.queue, |blit| {
                        for (place, size, n) in kept.calls(&at) {
                            let layout = loose.layout(n);
                            blit.copy_from_buffer(&from, layout, size, &texture, place)?;
                        }
                        Ok(())
                    });
                    kept.write(&at, &blocks);
                    same(&format!("from buffer {n}"), &texture, &kept);

                    let out = buffers.of(&device, &vec![0xa5; loose.laid(&at, &blocks).len()]);
                    blitted(&what, &reader.queue, |blit| {
                        for (place, size, n) in kept.calls(&at) {
                            let layout = loose.layout(n);
                            blit.copy_from_texture_to_buffer(&texture, place, size, &out, layout)?;
                        }
                        Ok(())
                    });
                    let want = loose.laid(&at, &blocks);
                    assert!(
                        bytes_of(&out)[..want.len()] == want,
                        "{what}: into buffer {n}"
                    );
                }

                // Into another texture of the type, a plane or a face further on.
                let other = made(&what, &device, &d, FIRST + 2);
                let mut others = Kept::new(&d);
                let onto = At {
                    plane: inner.plane + 1,
                    ..inner
                };
                blitted(&what, &reader.queue, |blit| {
                    for (from, to) in kept.calls(&inner).iter().zip(others.calls(&onto)) {
                        blit.copy_from_texture(&texture, from.0, from.1, &other, to.0)?;
                    }
                    Ok(())
                });
                others.write(&onto, &kept.read(&inner));
                same("into another", &other, &others);

                // Its saved contents, in a Private one.
                let (_, pieces) = save(&what, &texture);
                assert!(
                    pieces.concat() == kept.levels.concat(),
                    "{what}: its pieces"
                );
                let mut private = d;
                private.storage_mode = StorageMode::Private;
                let restored = made(&what, &device, &private, FIRST + 3);
                let info = (restored.contents_info()).expect("contents").expect("some");
                restore(&what, &restored, &info, &pieces);
                assert_eq!(save(&what, &restored).1, pieces, "{what}: other pieces");
                if ours {
                    reader.same(&what, &device, (&restored, &kept), &reference);
                }
                println!("unpacked: {what}: held as its blocks: {ours}");
            }
        });
    }
}
