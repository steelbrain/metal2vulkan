//! The copies of `replaceRegion` calls that share their two barriers (`crate::replaces`).
//!
//! Without a device: which copies join those kept, by their image, level, layer and texels. Under a
//! device cfg, on every device of the cfg's kind: calls on texels apart, over two textures, their
//! levels and slices, record two barriers between them, a call on texels one of them wrote two
//! more, and one past the most kept two more; and calls in a random order over a few textures,
//! with copies between the textures committed, each waited for, and levels read back among them,
//! leave the texels the calls leave one after the other.

use crate::replaces::{Names, Replace, Replaces, MOST};
use ash::vk;
use ash::vk::Handle;

/// A copy from buffer 1 into `size` texels at `at` of level `level` and layer `layer` of image
/// `image`.
fn copy(image: u64, [level, layer]: [u32; 2], at: [i32; 3], size: [u32; 3]) -> Replace {
    let image = vk::Image::from_raw(image);
    let moved = vk::ImageMemoryBarrier2::default()
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: level,
            level_count: 1,
            base_array_layer: layer,
            layer_count: 1,
        });
    Replace {
        names: Names {
            buffer: vk::Buffer::from_raw(1),
            image,
            layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        },
        region: vk::BufferImageCopy {
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: level,
                base_array_layer: layer,
                layer_count: 1,
            },
            image_offset: vk::Offset3D {
                x: at[0],
                y: at[1],
                z: at[2],
            },
            image_extent: vk::Extent3D {
                width: size[0],
                height: size[1],
                depth: size[2],
            },
            ..Default::default()
        },
        away: moved,
        levels: 1,
        back: moved,
    }
}

#[test]
fn a_copy_joins_those_whose_texels_it_leaves_alone() {
    let mut kept = Replaces::default();
    assert!(kept.is_empty());
    kept.push(copy(1, [0, 0], [4, 4, 4], [4, 4, 4]));
    assert!(!kept.is_empty());
    let same = [0, 0];
    for (what, takes, next) in [
        ("its own texels", false, copy(1, same, [4; 3], [4; 3])),
        ("its last texel", false, copy(1, same, [7; 3], [9; 3])),
        ("its first texel", false, copy(1, same, [0; 3], [5; 3])),
        ("texels around it", false, copy(1, same, [0; 3], [16; 3])),
        ("those after it", true, copy(1, same, [8, 4, 4], [4; 3])),
        ("those before it", true, copy(1, same, [0, 4, 4], [4; 3])),
        ("the rows under it", true, copy(1, same, [4, 8, 4], [4; 3])),
        ("the slices past it", true, copy(1, same, [4, 4, 8], [4; 3])),
        ("another level", true, copy(1, [1, 0], [4; 3], [4; 3])),
        ("another layer", true, copy(1, [0, 1], [4; 3], [4; 3])),
        ("another image", true, copy(2, same, [4; 3], [4; 3])),
    ] {
        assert_eq!(kept.takes(&next), takes, "{what}");
    }
    for at in 1..MOST {
        let next = copy(1, [0, at as u32], [0; 3], [1; 3]);
        assert!(kept.takes(&next), "{at} kept");
        kept.push(next);
    }
    let next = copy(3, same, [0; 3], [1; 3]);
    assert!(!kept.takes(&next), "the most kept");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::MOST;
    use crate::tests::command::on_device::{each_device, finished};
    use crate::{
        Device, HostBytes, IndexClass, PixelFormat, Region, StorageMode, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };

    const SIDE: u32 = 64;
    const LEVELS: u32 = 3;
    const SLICES: u32 = 2;

    /// `N` Shared arrays of [`SLICES`] slices of [`SIDE`] texels square with [`LEVELS`] levels.
    fn textures<const N: usize>(name: &str, device: &Device) -> [Texture; N] {
        let first = IndexClass::Texture.range().start;
        (device.grant_indices(IndexClass::Texture, first, N as u32))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let kind = TextureType::Type2DArray;
        let mut d = TextureDescriptor::new(kind, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        (d.array_length, d.mipmap_level_count) = (SLICES, LEVELS);
        (d.storage_mode, d.usage) = (StorageMode::Shared, TextureUsage::SHADER_READ);
        std::array::from_fn(|at| {
            (device.new_texture(&d, Some(first + at as u32)))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
        })
    }

    /// Writes `texels`, a word each, over `size` texels at `at`.
    fn put(name: &str, texture: &Texture, at: TexturePlace, size: [u32; 2], texels: &[u32]) {
        let bytes: Vec<u8> = texels
            .iter()
            .flat_map(|texel| texel.to_le_bytes())
            .collect();
        let region = Region {
            origin: at.origin,
            size: [size[0], size[1], 1],
        };
        let (row, bytes) = (u64::from(size[0] * 4), HostBytes::from(&bytes[..]));
        (texture.replace_region(region, at.level, at.slice, bytes, row, 0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
    }

    /// The texels of `level` and `slice`.
    fn level_of(name: &str, texture: &Texture, level: u32, slice: u32) -> Vec<u32> {
        let side = SIDE >> level;
        let mut bytes = vec![0; (side * side * 4) as usize];
        let region = Region {
            origin: [0; 3],
            size: [side, side, 1],
        };
        (texture.get_bytes(&mut bytes, u64::from(side * 4), 0, region, level, slice))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (bytes.as_chunks::<4>().0.iter())
            .map(|&texel| u32::from_le_bytes(texel))
            .collect()
    }

    fn at(level: u32, slice: u32, x: u32, y: u32) -> TexturePlace {
        TexturePlace {
            slice,
            level,
            origin: [x, y, 0],
        }
    }

    #[test]
    fn every_device_s_replaces_apart_share_two_barriers() {
        each_device(|name, _, device| {
            let [a, b] = textures(name, &device);
            // Both at home, their moves there behind them.
            for texture in [&a, &b] {
                put(name, texture, at(0, 0, 0, 0), [1, 1], &[0]);
                level_of(name, texture, 0, 0);
            }
            let barriers = || device.counters().metrics().upload_barriers;
            // A read's two barriers and its upload's end.
            let before = barriers();
            level_of(name, &a, 0, 0);
            let read = barriers() - before;
            assert_eq!(read, 3, "{name}: a read alone");

            let tile = SIDE / 8;
            let texels = |word: u32| vec![word; (tile * tile) as usize];
            let before = barriers();
            for n in 0..16 {
                let place = at(0, 0, n % 8 * tile, n / 8 * tile);
                put(name, &a, place, [tile; 2], &texels(n + 1));
            }
            put(name, &a, at(0, 1, 0, 0), [tile; 2], &texels(40));
            put(name, &a, at(1, 0, 0, 0), [tile; 2], &texels(41));
            put(name, &b, at(0, 0, 0, 0), [tile; 2], &texels(42));
            let got = level_of(name, &a, 0, 0);
            assert_eq!(barriers() - before - read, 2, "{name}: nineteen apart");
            for n in 0..16 {
                let first = n / 8 * tile * SIDE + n % 8 * tile;
                assert_eq!(got[first as usize], n + 1, "{name}: tile {n}");
            }

            // The second meets the first's last texel; the third meets neither.
            let before = barriers();
            put(name, &a, at(0, 0, 0, 0), [tile; 2], &texels(50));
            let place = at(0, 0, tile - 1, tile - 1);
            put(name, &a, place, [tile; 2], &texels(51));
            put(name, &a, at(0, 0, 0, 0), [1, 1], &[52]);
            let got = level_of(name, &a, 0, 0);
            assert_eq!(barriers() - before - read, 4, "{name}: one over another");
            let met = ((tile - 1) * SIDE + tile - 1) as usize;
            assert_eq!([got[0], got[1], got[met]], [52, 50, 51], "{name}");

            // One past the most kept.
            let before = barriers();
            for n in 0..=MOST as u32 {
                put(name, &b, at(0, 0, n % SIDE, n / SIDE), [1, 1], &[60 + n]);
            }
            let got = level_of(name, &b, 0, 0);
            assert_eq!(barriers() - before - read, 4, "{name}: past the most");
            for n in 0..=MOST as u32 {
                assert_eq!(got[n as usize], 60 + n, "{name}: texel {n}");
            }
        });
    }

    /// A small generator, seeded.
    struct Random(u64);

    impl Random {
        fn below(&mut self, limit: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 32) % u64::from(limit)) as u32
        }

        /// A start and a length of texels inside `side`.
        fn span(&mut self, side: u32) -> (u32, u32) {
            let from = self.below(side);
            (from, 1 + self.below((side - from).min(24)))
        }
    }

    #[test]
    fn every_device_s_replaces_in_any_order_leave_the_calls_texels() {
        const TEXTURES: usize = 3;
        each_device(|name, _, device| {
            let textures: [Texture; TEXTURES] = textures(name, &device);
            let queue = device.new_command_queue(64).expect("a queue");
            let index = |level: u32, slice: u32| (level * SLICES + slice) as usize;
            let empty: Vec<Vec<u32>> = (0..LEVELS * SLICES)
                .map(|at| vec![0; ((SIDE >> (at / SLICES)) as usize).pow(2)])
                .collect();
            let mut kept = vec![empty; TEXTURES];
            let mut random = Random(0x9E37_79B9_7F4A_7C15);
            let before = device.counters().metrics();
            let mut calls = 0;
            for step in 0..3000u32 {
                let (of, level, slice) = (
                    random.below(TEXTURES as u32) as usize,
                    random.below(LEVELS),
                    random.below(SLICES),
                );
                let side = SIDE >> level;
                let ((x, width), (y, height)) = (random.span(side), random.span(side));
                let ((x, width), (y, height)) = match random.below(12) {
                    0 => ((0, side), (0, side)),
                    _ => ((x, width), (y, height)),
                };
                let place = at(level, slice, x, y);
                let texel = |x: u32, y: u32| (y * side + x) as usize;
                match random.below(60) {
                    0 => {
                        let got = level_of(name, &textures[of], level, slice);
                        let want = &kept[of][index(level, slice)];
                        let wrong = got.iter().zip(want).position(|(got, want)| got != want);
                        assert_eq!(wrong, None, "{name}: step {step}: texel");
                    }
                    1 => {
                        let to = (of + 1) % TEXTURES;
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                        let size = [width, height, 1];
                        (blit.copy_from_texture(&textures[of], place, size, &textures[to], place))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                        blit.end_encoding();
                        command_buffer.commit().expect("a commit");
                        // Metal orders neither a replace nor a read after it until it completed.
                        finished(name, &command_buffer);
                        for (x, y) in
                            (y..y + height).flat_map(|y| (x..x + width).map(move |x| (x, y)))
                        {
                            let from = kept[of][index(level, slice)][texel(x, y)];
                            kept[to][index(level, slice)][texel(x, y)] = from;
                        }
                    }
                    _ => {
                        let texels: Vec<u32> =
                            (0..width * height).map(|n| step << 12 | n).collect();
                        put(name, &textures[of], place, [width, height], &texels);
                        let mut texels = texels.into_iter();
                        let into = &mut kept[of][index(level, slice)];
                        for y in y..y + height {
                            let first = texel(x, y);
                            for word in &mut into[first..first + width as usize] {
                                *word = texels.next().expect("a texel each");
                            }
                        }
                        calls += 1;
                    }
                }
            }
            for (of, texture) in textures.iter().enumerate() {
                for (level, slice) in (0..LEVELS).flat_map(|l| (0..SLICES).map(move |s| (l, s))) {
                    let got = level_of(name, texture, level, slice);
                    let want = &kept[of][index(level, slice)];
                    assert!(
                        got == *want,
                        "{name}: texture {of} level {level} slice {slice}"
                    );
                }
            }
            let barriers = device.counters().metrics().upload_barriers - before.upload_barriers;
            println!("replaces: {name}: {calls} calls, {barriers} upload barriers");
            assert!(barriers < calls, "{name}: {barriers} of {calls} calls");
        });
    }
}
