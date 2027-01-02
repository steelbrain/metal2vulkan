//! Textures of ASTC's 8-bit formats, of ETC2 and of EAC in a heap, whose blocks the runtime unpacks
//! (`crate::texture::blocks`): the image and the blocks behind it in one range of the heap. Under a
//! device cfg, on every device of the cfg's kind: of the two footprints of ASTC no Vulkan format has,
//! and of an ETC2 and an EAC format where the device samples none.
//!
//! - The size a program asks for holds both, and a place one byte short of it is refused by it.
//! - What lies before and behind the range keeps its bytes.
//! - Of two textures in one place in turn, each holds and shows what was last written into it, in
//!   one blit encoder, in uploads a commit takes together, and over several rounds: the other's
//!   blocks and its image's texels were written over its own.
//! - One placed over a texture's blocks alone takes part in its placement.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::coded_blocks::codes;
    use crate::tests::command::on_device::{each_device, private_heap_of};
    use crate::tests::draw::on_device::{bytes_of, Buffers};
    use crate::tests::skips::skipped;
    use crate::tests::unpacked_textures::on_device::{
        array, blitted, blocks_for, granted, library, made, At, Kept, Random, Reader, FIRST,
        LEVELS, SLICES,
    };
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, CommandQueue, Device, Error, HeapRange, MemoryClass, PixelFormat,
        Refusal, SizeAndAlign, StorageMode, Texture, TextureDescriptor,
    };

    /// The formats two textures in one place are of. The second pair's images have texels of two bytes
    /// and of four, and its blocks 8 bytes and 16; a device may sample them itself.
    const PAIRS: [[PixelFormat; 2]; 2] = [
        [PixelFormat::ASTC8x4LDR, PixelFormat::ASTC4x2SRGB],
        [PixelFormat::EACR11Snorm, PixelFormat::EACRGBA8SRGB],
    ];

    /// What lies before and behind a texture's range.
    const GUARD: u64 = 1 << 16;

    /// The whole of each level and slice of `kept`.
    fn every(kept: &Kept) -> Vec<At> {
        (0..LEVELS)
            .flat_map(|level| (0..SLICES).map(move |slice| (level, slice)))
            .map(|(level, slice)| At {
                level,
                slice,
                first: [0, 0],
                count: kept.blocks_of(level),
            })
            .collect()
    }

    /// A texture of a heap, what it is to hold, and a plain one of its codes.
    struct Held {
        texture: Texture,
        kept: Kept,
        reference: Texture,
    }

    /// What the tests of one device use.
    struct On<'a> {
        name: &'a str,
        device: &'a Device,
        queue: CommandQueue,
        reader: Reader,
    }

    impl<'a> On<'a> {
        fn new(name: &'a str, device: &'a Device) -> On<'a> {
            granted(name, device);
            On {
                name,
                device,
                queue: device.new_command_queue(16).expect("a queue"),
                reader: Reader::new(name, device, &library()),
            }
        }

        /// Those of [`PAIRS`] the device samples neither format of.
        fn pairs(&self) -> Vec<[PixelFormat; 2]> {
            let unpacked = |&format: &PixelFormat| {
                let texture = made(self.name, self.device, &array(format), FIRST);
                texture.in_blocks().is_some()
            };
            let pairs: Vec<[PixelFormat; 2]> = (PAIRS.into_iter())
                .filter(|pair| pair.iter().all(unpacked))
                .collect();
            println!("unpacked in a heap: {}: {pairs:?}", self.name);
            pairs
        }

        fn fit(&self, d: &TextureDescriptor) -> SizeAndAlign {
            (self.device.heap_texture_size_and_align(d))
                .unwrap_or_else(|error| panic!("{}: {error}", self.name))
        }

        /// The texture of `d` at `offset` in `heap`, its index and its reference's the `n`th pair.
        #[track_caller]
        fn placed(&self, d: &TextureDescriptor, heap: HeapRange, offset: u64, n: u32) -> Held {
            let index = FIRST + 2 * n;
            let texture = (self.device.new_heap_texture(d, Some(index), heap, offset))
                .unwrap_or_else(|error| panic!("{}: {error}", self.name));
            assert!(texture.in_blocks().is_some(), "{}: not unpacked", self.name);
            let mut plain = *d;
            plain.pixel_format = codes(d.pixel_format);
            plain.storage_mode = StorageMode::Shared;
            Held {
                texture,
                kept: Kept::new(d),
                reference: made(self.name, self.device, &plain, index + 1),
            }
        }

        /// New blocks for every level and slice of `held`, one after another in a buffer.
        fn drawn(&self, random: &mut Random, held: &mut Held) -> Buffer {
            let mut bytes = Vec::new();
            for at in every(&held.kept) {
                let blocks = blocks_for(random, held.kept.decode, at.count[0] * at.count[1]);
                held.kept.write(&at, &blocks);
                bytes.extend(blocks);
            }
            Buffers::sized(self.device, 1 << 20).of(self.device, &bytes)
        }

        /// Whether `held`'s blocks are those it is to hold, read by a blit, and its texels theirs.
        #[track_caller]
        fn holds(&self, what: &str, held: &Held) {
            let what = format!("{}: {what}", self.name);
            let len: usize = (every(&held.kept).iter())
                .map(|at| (at.count[0] * at.count[1] * held.kept.decode.block_bytes()) as usize)
                .sum();
            let out = Buffers::sized(self.device, 1 << 20).of(self.device, &vec![0xa5; len]);
            blitted(&what, &self.queue, |blit| {
                each_lies(&held.kept, |at, layout| {
                    let size = held.kept.region(at).size;
                    let from = held.kept.place(at);
                    blit.copy_from_texture_to_buffer(&held.texture, from, size, &out, layout)
                })
            });
            let bytes = bytes_of(&out);
            each_lies(&held.kept, |at, layout| {
                let want = held.kept.of(at.level, at.slice);
                let from = layout.offset as usize;
                let got = &bytes[from..from + want.len()];
                assert!(got == *want, "{what}: {at:?}: other blocks");
                Ok(())
            })
            .expect("no call fails");
            for at in every(&held.kept) {
                let of = [at.level, at.slice];
                let pair = (&held.texture, &held.kept);
                (self.reader).same(&what, self.device, pair, &held.reference, of);
            }
        }
    }

    /// Calls `each` with every level and slice of `kept` and where its blocks lie in a buffer that
    /// holds them all, one after another.
    fn each_lies(
        kept: &Kept,
        mut each: impl FnMut(&At, BufferLayout) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut offset = 0;
        let block = u64::from(kept.decode.block_bytes());
        for at in every(kept) {
            let [across, down] = at.count.map(u64::from);
            let layout = BufferLayout {
                offset,
                bytes_per_row: block * across,
                bytes_per_image: block * across * down,
            };
            each(&at, layout)?;
            offset += block * across * down;
        }
        Ok(())
    }

    /// The blocks of `from`, as [`On::drawn`] lays them, copied into `held` by `blit`.
    fn filled(
        blit: &mut crate::BlitCommandEncoder,
        from: &Buffer,
        held: &Held,
    ) -> Result<(), Error> {
        each_lies(&held.kept, |at, layout| {
            let size = held.kept.region(at).size;
            let into = held.kept.place(at);
            blit.copy_from_buffer(from, layout, size, &held.texture, into)
        })
    }

    /// The size and alignment asked for hold the image's texels and the blocks; a heap as long takes
    /// the texture and one a byte shorter refuses it by that size; and its every copy stays inside.
    #[test]
    fn every_device_places_an_unpacked_texture_in_the_bytes_its_heap_answers() {
        each_device(|name, _, device| {
            let on = On::new(name, &device);
            let mut random = Random(0x3C6E_F372_FE94_F82B);
            for format in on.pairs().into_flattened() {
                let mut d = array(format);
                d.storage_mode = StorageMode::Private;
                let fit = on.fit(&d);
                let kept = Kept::new(&d);
                let blocks: u64 = (every(&kept).iter())
                    .map(|at| u64::from(at.count[0] * at.count[1] * kept.decode.block_bytes()))
                    .sum();
                let texels: u64 = (0..LEVELS)
                    .map(|level| [d.width, d.height].map(|side| (side >> level).max(1)))
                    .map(|[width, height]| {
                        u64::from(kept.decode.texel_bytes() * width * height * SLICES)
                    })
                    .sum();
                assert!(fit.size >= blocks + texels, "{name}: {format:?}: {fit:?}");

                let first = GUARD.next_multiple_of(fit.align);
                let len = first + fit.size + GUARD;
                let (_block, heap) = private_heap_of(name, &device, len);
                let short = HeapRange {
                    len: first + fit.size - 1,
                    ..heap
                };
                match device.new_heap_texture(&d, Some(FIRST), short, first) {
                    Err(Error::Refused(Refusal::HeapTexturePlace {
                        offset,
                        size,
                        align,
                        heap_len,
                    })) => assert_eq!(
                        (offset, size, align, heap_len),
                        (first, fit.size, fit.align, short.len),
                        "{name}: {format:?}"
                    ),
                    Err(other) => panic!("{name}: {format:?}: refused as {other}"),
                    Ok(_) => panic!("{name}: {format:?}: made a byte short"),
                }

                let guards = [(heap.len - GUARD, GUARD), (first - GUARD, GUARD)];
                let guards = guards.map(|(offset, len)| {
                    (device.new_heap_buffer(heap, offset, len)).expect("a heap's buffer")
                });
                let what = format!("{format:?}");
                let filled_guards = |blit: &mut crate::BlitCommandEncoder| {
                    (guards.iter()).try_for_each(|guard| blit.fill_buffer(guard, 0..GUARD, 0x5a))
                };
                blitted(name, &on.queue, filled_guards);
                let mut held = on.placed(&d, heap, first, 0);
                let from = on.drawn(&mut random, &mut held);
                blitted(name, &on.queue, |blit| filled(blit, &from, &held));
                on.holds(&what, &held);
                let bytes = vec![0; 2 * GUARD as usize];
                let out = Buffers::sized(&device, 1 << 18).of(&device, &bytes);
                blitted(name, &on.queue, |blit| {
                    (guards.iter().zip([0, GUARD])).try_for_each(|(guard, into)| {
                        blit.copy_from_buffer_to_buffer(guard, 0, &out, into, GUARD)
                    })
                });
                let kept = bytes_of(&out)[..2 * GUARD as usize]
                    .iter()
                    .all(|byte| *byte == 0x5a);
                assert!(kept, "{name}: {what}: wrote past its range");
            }
        });
    }

    /// Two textures at one byte of a Private heap, written whole in turn by blits, each of an encoder
    /// of its own and then both in one.
    #[test]
    fn every_device_takes_turns_of_two_unpacked_textures_in_one_place() {
        each_device(|name, _, device| {
            let on = On::new(name, &device);
            let mut random = Random(0xA54F_F53A_5F1D_36F1);
            for pair in on.pairs() {
                let forms = pair.map(|format| {
                    let mut d = array(format);
                    d.storage_mode = StorageMode::Private;
                    d
                });
                let len = forms.iter().map(|d| on.fit(d).size).max().unwrap_or(0);
                let (_block, heap) = private_heap_of(name, &device, len);
                let mut two = [0, 1].map(|n| on.placed(&forms[n], heap, 0, n as u32));
                for round in 0..3 {
                    for (n, held) in two.iter_mut().enumerate() {
                        let from = on.drawn(&mut random, held);
                        blitted(name, &on.queue, |blit| filled(blit, &from, held));
                        on.holds(&format!("round {round}: texture {n}"), held);
                    }
                }
                // Of both in one encoder the last written holds its own.
                for last in [0, 1] {
                    let from = [0, 1].map(|n: usize| on.drawn(&mut random, &mut two[n]));
                    blitted(name, &on.queue, |blit| {
                        filled(blit, &from[1 - last], &two[1 - last])?;
                        filled(blit, &from[last], &two[last])
                    });
                    on.holds(&format!("texture {last} behind the other"), &two[last]);
                }
            }
        });
    }

    /// The same of a Shared heap by the host's calls, which one upload takes together: on a device
    /// with unified memory the two lie in one place, on any other each has memory of its own.
    #[test]
    fn every_device_takes_the_host_s_writes_of_two_unpacked_textures_in_one_place() {
        each_device(|name, _, device| {
            let on = On::new(name, &device);
            let mut random = Random(0x510E_527F_ADE6_82D1);
            for pair in on.pairs() {
                let forms = pair.map(array);
                let len = forms.iter().map(|d| on.fit(d).size).max().unwrap_or(0);
                let block = (device.take_block(MemoryClass::Shared, len))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let heap = HeapRange {
                    block: block.id,
                    offset: 0,
                    len,
                };
                let mut two = [0, 1].map(|n| on.placed(&forms[n], heap, 0, n as u32));
                for last in [0, 1, 0] {
                    for n in [1 - last, last] {
                        let held = &mut two[n];
                        for at in every(&held.kept) {
                            let blocks = blocks_for(
                                &mut random,
                                held.kept.decode,
                                at.count[0] * at.count[1],
                            );
                            let (region, row) = (
                                held.kept.region(&at),
                                u64::from(held.kept.decode.block_bytes() * at.count[0]),
                            );
                            let bytes = blocks[..].into();
                            (held.texture)
                                .replace_region(region, at.level, at.slice, bytes, row, 0)
                                .unwrap_or_else(|error| panic!("{name}: {error}"));
                            held.kept.write(&at, &blocks);
                        }
                    }
                    on.holds(&format!("texture {last} behind the other"), &two[last]);
                }
            }
        });
    }

    /// A texture over another's blocks, and over none of its image, is a texture over it: each write
    /// of the one behind a write of the other moves its image from undefined.
    #[test]
    fn every_device_places_what_lies_over_an_unpacked_texture_s_blocks() {
        each_device(|name, _, device| {
            let on = On::new(name, &device);
            let mut random = Random(0x9B05_688C_2B3E_6C1F);
            let mut d = array(PAIRS[0][0]);
            d.storage_mode = StorageMode::Private;
            let fit = on.fit(&d);
            // The last byte of the first's blocks is the second's first page.
            let blocks: u32 = (every(&Kept::new(&d)).iter())
                .map(|at| at.count[0] * at.count[1] * 16)
                .sum();
            let over = (fit.size - u64::from(blocks)).next_multiple_of(fit.align);
            if over >= fit.size {
                skipped(name, "its blocks share a page with its image's end");
                return;
            }
            let (_block, heap) = private_heap_of(name, &device, over + fit.size);
            let mut two = [0, over].map(|at| on.placed(&d, heap, at, u32::from(at > 0)));
            let mut moves = Vec::new();
            for n in [0, 1, 0, 1] {
                let from = on.drawn(&mut random, &mut two[n]);
                let before = device.counters().metrics().heap_moves;
                blitted(name, &on.queue, |blit| filled(blit, &from, &two[n]));
                moves.push(device.counters().metrics().heap_moves - before);
                on.holds(&format!("texture {n}"), &two[n]);
            }
            // The first's first use finds it home, as it was placed over nothing.
            assert_eq!(moves, [0, 1, 1, 1], "{name}");
        });
    }
}
