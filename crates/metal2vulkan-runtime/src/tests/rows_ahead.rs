//! `getBytes` a row, or a texel, at a time (`crate::rows_ahead`): what a call reads ahead, and on
//! every device that the program reads the texture's texels as they are when it asks, in few
//! submissions, whatever is written between two calls.

use crate::counters::{Counters, Gauge};
use crate::rows_ahead::{holds, widened, RowsAhead};
use crate::staging::BAND_LEN;
use crate::texture::{CopyUnit, Placed};
use ash::vk;

fn unit(bytes: u32, block: [u32; 2]) -> CopyUnit {
    CopyUnit {
        aspect: vk::ImageAspectFlags::COLOR,
        bytes,
        block,
    }
}

fn placed([x, y]: [u32; 2], [width, height]: [u32; 2]) -> Placed {
    Placed {
        level: 0,
        layer: 0,
        origin: [x, y, 0],
        size: [width, height, 1],
    }
}

/// What a call reads after another: four times its rows the way the program goes, its own box where
/// it lies elsewhere, the whole width for the texel beside it; never outside the level, never more
/// than a band, and always what it asked for.
#[test]
fn a_call_beside_the_last_one_reads_more_the_way_it_goes() {
    let (rgba, bc1) = (unit(4, [1, 1]), unit(8, [4, 4]));
    let (level, most) = ([100, 50], 4 << 20);
    let row = |y| placed([10, y], [40, 1]);
    for (last, asked, unit, level, most, want) in [
        // Down, up, and at the level's last and first rows.
        (row(7), row(8), rgba, level, most, placed([10, 8], [40, 4])),
        (row(7), row(6), rgba, level, most, placed([10, 3], [40, 4])),
        (row(48), row(49), rgba, level, most, row(49)),
        (row(1), row(0), rgba, level, most, row(0)),
        (row(3), row(2), rgba, level, most, placed([10, 0], [40, 3])),
        // Narrower than the last one, in its columns: its columns.
        (
            row(7),
            placed([20, 8], [5, 1]),
            rgba,
            level,
            most,
            placed([10, 8], [40, 4]),
        ),
        // Wider, apart from it, and the same rows again.
        (
            row(7),
            placed([10, 8], [41, 1]),
            rgba,
            level,
            most,
            placed([10, 8], [41, 1]),
        ),
        (row(7), row(9), rgba, level, most, row(9)),
        (row(7), row(7), rgba, level, most, row(7)),
        // Beside it in the same rows, and beside it in others.
        (
            placed([3, 7], [1, 1]),
            placed([4, 7], [1, 1]),
            rgba,
            level,
            most,
            placed([0, 7], [100, 1]),
        ),
        (
            placed([3, 7], [1, 1]),
            placed([2, 7], [1, 1]),
            rgba,
            level,
            most,
            placed([0, 7], [100, 1]),
        ),
        (
            placed([3, 7], [1, 2]),
            placed([4, 7], [1, 1]),
            rgba,
            level,
            most,
            placed([4, 7], [1, 1]),
        ),
        // As many rows as the limit holds, and no less than asked.
        (
            row(7),
            row(8),
            rgba,
            level,
            2 * 160,
            placed([10, 8], [40, 2]),
        ),
        (row(7), row(8), rgba, level, 160, row(8)),
        // Rows of blocks, a level's last block cut.
        (
            placed([0, 0], [98, 4]),
            placed([0, 4], [98, 4]),
            bc1,
            [98, 30],
            most,
            placed([0, 4], [98, 16]),
        ),
        (
            placed([0, 20], [98, 4]),
            placed([0, 24], [98, 4]),
            bc1,
            [98, 30],
            most,
            placed([0, 24], [98, 6]),
        ),
        (
            placed([0, 28], [98, 2]),
            placed([0, 24], [98, 4]),
            bc1,
            [98, 30],
            most,
            placed([0, 12], [98, 16]),
        ),
    ] {
        let read = widened(&last, &asked, &unit, level, most);
        assert_eq!(read, want, "{asked:?} after {last:?}");
        assert!(holds(&read, &asked), "{asked:?} after {last:?}");
    }
}

/// Room for the boxes a picture is read in, a row a call, each larger than the last until the band
/// holds no more: the allocation is never more than a band. Rows of 15360 bytes, as of 3840 texels
/// of RGBA8, take 273 to a band after 256, where a vector that grows doubles the 256.
#[test]
fn the_room_read_into_is_at_most_a_band() {
    for (texel, width) in [(4, 3840), (4, 300), (1, 4099), (16, 5000), (8, 1)] {
        let (unit, level) = (unit(texel, [1, 1]), [width, 2400]);
        let counters = Counters::new();
        let mut ahead = RowsAhead::new(&counters);
        let (mut last, mut longest) = (placed([0, 0], [width, 1]), 0);
        while last.origin[1] + last.size[1] < level[1] {
            let asked = placed([0, last.origin[1] + last.size[1]], [width, 1]);
            last = widened(&last, &asked, &unit, level, BAND_LEN);
            let len = (width * last.size[1] * texel) as usize;
            assert_eq!(ahead.room(len).len(), len);
            longest = longest.max(len);
            let held = ahead.bytes.capacity();
            assert!(
                held as u64 <= BAND_LEN,
                "{width} texels of {texel} bytes, {last:?}: {held} bytes for {len}"
            );
            assert_eq!(counters.live(Gauge::ReadAheadBytes), held as u64);
        }
        drop(ahead);
        assert_eq!(counters.live(Gauge::ReadAheadBytes), 0);
        if (texel, width) == (4, 3840) {
            assert_eq!(longest, 273 * 15360);
        }
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::memory::Pass;
    use crate::staging::BAND_LEN;
    use crate::tests::command::on_device::{each_device, finished, ran, within, Busy};
    use crate::tests::draw::on_device::{pass, put};
    use crate::tests::skips::skipped;
    use crate::{
        DeviceLoss, HeapRange, IndexClass, MemoryClass, PixelFormat, Region, StorageMode, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use ash::vk;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    /// A texture's description for these tests.
    fn described(pf: PixelFormat, [width, height]: [u32; 2], levels: u32) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(TextureType::Type2DArray, pf, width, height);
        d.array_length = 2;
        d.mipmap_level_count = levels;
        d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
        d.storage_mode = StorageMode::Shared;
        d
    }

    /// `len` bytes no row or texel of which is another's, each `seed` its own.
    fn noise(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 9) as u8
            })
            .collect()
    }

    /// A region of a slice.
    fn region([x, y]: [u32; 2], [width, height]: [u32; 2]) -> Region {
        Region {
            origin: [x, y, 0],
            size: [width, height, 1],
        }
    }

    /// Row `y` of `width` texels of 4 bytes of `texture`'s first slice.
    fn row(texture: &Texture, width: u32, y: u32) -> Vec<u8> {
        let mut bytes = vec![0; width as usize * 4];
        let len = bytes.len() as u64;
        (texture.get_bytes(&mut bytes, len, len, region([0, y], [width, 1]), 0, 0))
            .expect("get_bytes");
        bytes
    }

    /// Every row of blocks of a level, in calls of one each, down and then up, into rows wider than
    /// theirs, and every texel of a small one in a call each: the bytes written, the caller's
    /// between its rows kept, and a few submissions for each picture.
    #[test]
    fn every_device_reads_a_picture_row_by_row_in_a_few_submissions() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let counters = device.counters();
            for (index, (pf, unit, block)) in [
                (PixelFormat::RGBA8Unorm, 4, 1),
                (PixelFormat::R8Unorm, 1, 1),
                (PixelFormat::RGBA32Float, 16, 1),
                (PixelFormat::BC1RGBA, 8, 4),
            ]
            .into_iter()
            .enumerate()
            {
                let mut d = described(pf, [300, 212], 2);
                if block > 1 {
                    d.usage = TextureUsage::SHADER_READ;
                }
                let texture = device
                    .new_texture(&d, Some(1 + index as u32))
                    .expect("a texture");
                for (level, slice) in [(0, 0), (0, 1), (1, 1)] {
                    let [width, height] = [300_u32 >> level, 212 >> level];
                    let (across, down) = (width.div_ceil(block), height.div_ceil(block));
                    let bytes = noise((across * down * unit) as usize, 7 + level + slice);
                    let whole = region([0, 0], [width, height]);
                    let len = u64::from(across * unit);
                    let image = len * u64::from(down);
                    (texture.replace_region(
                        whole,
                        level,
                        slice,
                        bytes.as_slice().into(),
                        len,
                        image,
                    ))
                    .expect("replace_region");
                    for up in [false, true] {
                        let stride = len as usize + 12;
                        let mut read = vec![0xcd; stride * down as usize];
                        let before = counters.metrics().submissions;
                        for k in 0..down {
                            let y = if up { down - 1 - k } else { k };
                            let rows = block.min(height - y * block);
                            let at = y as usize * stride;
                            let to = &mut read[at..at + len as usize];
                            let of = region([0, y * block], [width, rows]);
                            (texture.get_bytes(to, len, len, of, level, slice)).expect("get_bytes");
                        }
                        let submissions = counters.metrics().submissions - before;
                        for y in 0..down as usize {
                            let row = &read[y * stride..(y + 1) * stride];
                            let (texels, rest) = row.split_at(len as usize);
                            let want = &bytes[y * len as usize..(y + 1) * len as usize];
                            assert!(
                                texels == want && rest.iter().all(|&byte| byte == 0xcd),
                                "{name}: {pf:?} level {level} slice {slice} up {up}: row {y}"
                            );
                        }
                        assert!(
                            submissions <= 6,
                            "{name}: {pf:?} level {level}: {submissions} submissions for {down} rows"
                        );
                    }
                }
            }
            let d = described(PixelFormat::RGBA8Unorm, [24, 24], 1);
            let texture = device.new_texture(&d, Some(60)).expect("a texture");
            let bytes = noise(24 * 24 * 4, 3);
            put(&texture, 0, 0, &bytes);
            let before = counters.metrics().submissions;
            for at in 0..24 * 24 {
                let mut texel = [0; 4];
                let of = region([at % 24, at / 24], [1, 1]);
                (texture.get_bytes(&mut texel, 4, 4, of, 0, 0)).expect("get_bytes");
                assert_eq!(texel, bytes[at as usize * 4..][..4], "{name}: texel {at}");
            }
            let submissions = counters.metrics().submissions - before;
            assert!(
                submissions <= 6,
                "{name}: {submissions} submissions for 576 texels"
            );
        });
    }

    /// A write the program waited for between two rows, by `replaceRegion`, by a blit, by a pass
    /// that clears the texture, of this queue's or another's, at every row of a picture: every
    /// later row is as that write left it. Two textures read in turn keep apart.
    #[test]
    fn every_device_reads_a_row_as_the_last_write_left_it() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let (side, len) = (40_u32, 40 * 40 * 4_usize);
            let d = described(PixelFormat::RGBA8Unorm, [side, side], 1);
            let texture = device.new_texture(&d, Some(1)).expect("a texture");
            let other = device.new_texture(&d, Some(2)).expect("a texture");
            let queues = [(); 2].map(|()| device.new_command_queue(4).expect("a queue"));
            let (old, new) = (noise(len, 1), noise(len, 2));
            put(&other, 0, 0, &new);
            let black: Vec<u8> = [0_u8, 0, 0, 255].repeat(len / 4);
            for write in ["replace", "blit", "clear", "blit elsewhere", "other slice"] {
                for at in 0..side {
                    put(&texture, 0, 0, &old);
                    for y in 0..side {
                        if y == at {
                            match write {
                                "replace" => put(&texture, 0, 0, &new),
                                "other slice" => put(&texture, 0, 1, &new),
                                "clear" => {
                                    let commands = queues[0].command_buffer().expect("commands");
                                    (commands.render_command_encoder(&pass(&texture, None)))
                                        .expect("a pass")
                                        .end_encoding();
                                    ran(name, &commands);
                                }
                                _ => {
                                    let queue = &queues[usize::from(write != "blit")];
                                    let commands = queue.command_buffer().expect("commands");
                                    let mut blit =
                                        commands.blit_command_encoder().expect("an encoder");
                                    let place = TexturePlace {
                                        slice: 0,
                                        level: 0,
                                        origin: [0; 3],
                                    };
                                    (blit.copy_from_texture(
                                        &other,
                                        place,
                                        [side, side, 1],
                                        &texture,
                                        place,
                                    ))
                                    .expect("a copy");
                                    blit.end_encoding();
                                    ran(name, &commands);
                                }
                            }
                        }
                        let written = match write {
                            _ if y < at => &old,
                            "other slice" => &old,
                            "clear" => &black,
                            _ => &new,
                        };
                        let want = &written[(y * side * 4) as usize..][..side as usize * 4];
                        assert!(
                            row(&texture, side, y) == want,
                            "{name}: {write} before row {at}: row {y}"
                        );
                    }
                }
            }
            put(&texture, 0, 0, &old);
            for y in 0..side {
                let from = (y * side * 4) as usize;
                for (texture, bytes) in [(&texture, &old), (&other, &new)] {
                    let want = &bytes[from..][..side as usize * 4];
                    assert!(row(texture, side, y) == want, "{name}: in turn: row {y}");
                }
            }
        });
    }

    /// Rows of two slices, of two levels and of two depths of one texture, read in turn: each is
    /// its own.
    #[test]
    fn every_device_keeps_slices_levels_and_depths_apart() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let flat = described(PixelFormat::RGBA8Unorm, [64, 64], 2);
            let mut deep = TextureDescriptor::new(TextureType::Type3D, flat.pixel_format, 32, 32);
            (deep.depth, deep.usage) = (2, TextureUsage::SHADER_READ);
            deep.storage_mode = StorageMode::Shared;
            let flat = device.new_texture(&flat, Some(1)).expect("a texture");
            let deep = device.new_texture(&deep, Some(2)).expect("a texture");
            // Each place, a 32 by 32 box of a slice: its texture, level, slice and depth.
            let places = [
                (&flat, 0, 0, 0),
                (&flat, 0, 1, 0),
                (&flat, 1, 0, 0),
                (&flat, 1, 1, 0),
                (&deep, 0, 0, 0),
                (&deep, 0, 0, 1),
            ];
            let of = |y, rows, z| Region {
                origin: [0, y, z],
                size: [32, rows, 1],
            };
            let bytes: Vec<_> = (0..6).map(|seed| noise(32 * 32 * 4, 20 + seed)).collect();
            for (&(texture, level, slice, z), bytes) in places.iter().zip(&bytes) {
                (texture.replace_region(
                    of(0, 32, z),
                    level,
                    slice,
                    bytes.as_slice().into(),
                    128,
                    4096,
                ))
                .expect("replace_region");
            }
            for (one, other) in (0..6).flat_map(|one| (0..one).map(move |other| (one, other))) {
                for y in 0..32 {
                    for at in [one, other] {
                        let (texture, level, slice, z) = places[at];
                        let mut read = [0; 128];
                        // Twice, so that the second call of each place reads beside or in the last.
                        for y in [y, (y + 1) % 32] {
                            (texture.get_bytes(&mut read, 128, 128, of(y, 1, z), level, slice))
                                .expect("get_bytes");
                            assert!(
                                read == bytes[at][y as usize * 128..][..128],
                                "{name}: places {one} and {other} in turn: row {y} of {at}"
                            );
                        }
                    }
                }
            }
        });
    }

    /// Rows read while another thread writes other textures, and writes this one between two of
    /// the pictures read, which the reader waits for: each row is the picture's.
    #[test]
    fn every_device_reads_rows_while_another_thread_writes() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let (side, len) = (64_u32, 64 * 64 * 4_usize);
            let d = described(PixelFormat::RGBA8Unorm, [side, side], 1);
            let texture = device.new_texture(&d, Some(1)).expect("a texture");
            let other = device.new_texture(&d, Some(2)).expect("a texture");
            let over = AtomicBool::new(false);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let bytes = noise(len, 99);
                    while !over.load(Ordering::Relaxed) {
                        put(&other, 0, 0, &bytes);
                        let _ = row(&other, side, 5);
                        std::thread::yield_now();
                    }
                });
                let wrong = (0..40).find_map(|picture| {
                    let bytes = noise(len, 100 + picture);
                    std::thread::scope(|scope| {
                        scope.spawn(|| put(&texture, 0, 0, &bytes));
                    });
                    (0..side)
                        .find(|&y| {
                            let want = &bytes[(y * side * 4) as usize..][..side as usize * 4];
                            row(&texture, side, y) != want
                        })
                        .map(|y| (picture, y))
                });
                over.store(true, Ordering::Relaxed);
                assert_eq!(wrong, None, "{name}: a picture and its row");
            });
        });
    }

    /// A write another thread makes while a call reads ahead, which the reader then waits for: every
    /// later row is the write's, whether its copy went before the call's or after it.
    #[test]
    fn every_device_reads_what_was_written_during_a_call() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let (side, len) = (64_u32, 64 * 64 * 4_usize);
            let d = described(PixelFormat::RGBA8Unorm, [side, side], 1);
            let texture = device.new_texture(&d, Some(1)).expect("a texture");
            let (old, new) = (noise(len, 1), noise(len, 2));
            for round in 0..600_u32 {
                put(&texture, 0, 0, &old);
                let _ = row(&texture, side, 0);
                let start = std::sync::Barrier::new(2);
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        start.wait();
                        for _ in 0..(round % 60) * 40 {
                            std::hint::spin_loop();
                        }
                        put(&texture, 0, 0, &new);
                    });
                    start.wait();
                    let _ = row(&texture, side, 1);
                });
                for y in 2..8 {
                    let want = &new[(y * side * 4) as usize..][..side as usize * 4];
                    assert!(
                        row(&texture, side, y) == want,
                        "{name}: round {round}: row {y} is older than the write"
                    );
                }
            }
        });
    }

    /// A picture of 3840 texels a row, read a row a call past the one whose box is the first a band
    /// bounds: every row is the picture's, and the device never holds more than a band for it.
    #[test]
    fn every_device_holds_at_most_a_band_ahead() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let (width, height, len) = (3840_u32, 700_u32, 3840 * 4_usize);
            let d = described(PixelFormat::RGBA8Unorm, [width, height], 1);
            let texture = device.new_texture(&d, Some(1)).expect("a texture");
            let bytes = noise(len * height as usize, 17);
            put(&texture, 0, 0, &bytes);
            let mut longest = 0;
            for y in 0..height {
                let want = &bytes[y as usize * len..][..len];
                assert!(row(&texture, width, y) == want, "{name}: row {y}");
                let (read, held) = {
                    let ahead = lock(&device.core().rows_ahead);
                    let bytes = &ahead.as_ref().expect("the last call's").bytes;
                    (bytes.len(), bytes.capacity())
                };
                longest = longest.max(read);
                assert!(
                    held as u64 <= BAND_LEN,
                    "{name}: row {y}: {held} bytes held for {read}"
                );
            }
            assert_eq!(longest, 273 * len, "{name}: the longest box read");
        });
    }

    /// Once the device is quiet the texels read ahead are given back, and the next row is read anew.
    #[test]
    fn every_device_gives_back_what_it_read_ahead_once_quiet() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let d = described(PixelFormat::RGBA8Unorm, [64, 64], 1);
            let texture = device.new_texture(&d, Some(1)).expect("a texture");
            let bytes = noise(64 * 64 * 4, 11);
            put(&texture, 0, 0, &bytes);
            let counters = device.counters();
            let held = || counters.gauges().read_ahead_bytes;
            for y in 0..4 {
                assert!(
                    row(&texture, 64, y) == bytes[y as usize * 256..][..256],
                    "{name}: row {y}"
                );
            }
            assert!(held() >= 4 * 256, "{name}: {} bytes ahead", held());
            let core = device.core();
            let _ = core.work.idle_region(core, Pass::Quiet, false, &mut false);
            assert_eq!(held(), 0, "{name}: bytes held once quiet");
            assert!(
                row(&texture, 64, 4) == bytes[4 * 256..][..256],
                "{name}: row 4"
            );
        });
    }

    /// A copy of another queue's, submitted before the first row is read and held in flight behind
    /// the test's gate, into rows the calls read ahead, which the program waits for before it reads
    /// them: each row is as that copy left it, though nothing was submitted since the rows were
    /// read ahead.
    #[test]
    fn every_device_reads_ahead_behind_work_submitted_before() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let (side, len) = (64_u32, 64 * 64 * 4_usize);
            let d = described(PixelFormat::RGBA8Unorm, [side, side], 1);
            let texture = device.new_texture(&d, Some(1)).expect("a texture");
            let other = device.new_texture(&d, Some(2)).expect("a texture");
            let (old, new) = (noise(len, 1), noise(len, 2));
            put(&texture, 0, 0, &old);
            put(&other, 0, 0, &new);
            let _ = row(&other, side, 0);
            let counters = device.counters();
            let submitted = || counters.metrics().submissions;
            let queue = device.new_command_queue(4).expect("a queue");
            let busy = Busy::new(&device);
            let before = submitted();
            let commands = queue.command_buffer().expect("commands");
            let mut blit = commands.blit_command_encoder().expect("an encoder");
            let place = TexturePlace {
                slice: 0,
                level: 0,
                origin: [0, 2, 0],
            };
            (blit.copy_from_texture(&other, place, [side, 3, 1], &texture, place)).expect("a copy");
            blit.end_encoding();
            commands.commit().expect("a commit");
            within("the copy's submission", || submitted() > before);
            let copied = submitted();
            thread::scope(|scope| {
                let first = scope.spawn(|| [0, 1].map(|y| row(&texture, side, y)));
                within("the first row's submission", || submitted() > copied);
                busy.open();
                let first = first.join().expect("the first rows");
                assert!(first.concat() == old[..2 * 256], "{name}: rows 0 and 1");
            });
            finished(name, &commands);
            let read = submitted();
            for y in 2..5 {
                let want = &new[y as usize * 256..][..256];
                assert!(
                    row(&texture, side, y) == want,
                    "{name}: row {y} is older than the copy"
                );
            }
            assert_eq!(submitted(), read, "{name}: rows 2 to 4 were read ahead");
        });
    }

    /// Every row of every level and slice of 2D textures, of colour, depth and blocks, those the
    /// runtime may unpack among them, in sizes no whole blocks fill, and every texel of 1D ones, a
    /// call each, through the texture and through views of it, of a later level, of a slice and of
    /// another format, alone and in turn: each is the one a call for the whole level gives.
    #[test]
    fn every_device_reads_a_view_s_rows_as_its_texture_s() {
        use PixelFormat::*;
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            for (pf, viewed, unit, [bw, bh]) in [
                (RGBA8Unorm, RGBA8UnormSRGB, 4, [1, 1]),
                (B5G6R5Unorm, B5G6R5Unorm, 2, [1, 1]),
                (A1BGR5Unorm, A1BGR5Unorm, 2, [1, 1]),
                (ABGR4Unorm, ABGR4Unorm, 2, [1, 1]),
                (RGB9E5Float, RGB9E5Float, 4, [1, 1]),
                (BGRA10XR, BGRA10XR, 8, [1, 1]),
                (Depth32Float, Depth32Float, 4, [1, 1]),
                (BC1RGBA, BC1RGBA, 8, [4, 4]),
                (ASTC4x4LDR, ASTC4x4SRGB, 16, [4, 4]),
                (ASTC8x4LDR, ASTC8x4LDR, 16, [8, 4]),
                (ASTC6x5SRGB, ASTC6x5SRGB, 16, [6, 5]),
            ] {
                for flat in [true, false] {
                    let mut d = TextureDescriptor::new(TextureType::Type2DArray, pf, 101, 46);
                    (d.array_length, d.mipmap_level_count) = (2, 3);
                    d.usage = TextureUsage::SHADER_READ;
                    d.storage_mode = StorageMode::Shared;
                    if !flat {
                        d.texture_type = TextureType::Type1DArray;
                        (d.height, d.mipmap_level_count) = (1, 1);
                    }
                    let what = format!("{pf:?}, {:?}", d.texture_type);
                    let texture = match device.new_texture(&d, Some(1)) {
                        Ok(texture) => texture,
                        Err(error) => {
                            skipped(name, format_args!("{what}: {error}"));
                            continue;
                        }
                    };
                    let levels = d.mipmap_level_count;
                    let extent = |level: u32| [d.width >> level, (d.height >> level).max(1)];
                    let blocks = |level| {
                        let [width, height] = extent(level);
                        [width.div_ceil(bw), height.div_ceil(bh)]
                    };
                    // Each level and slice, by a call for the whole of it.
                    let mut wholes = Vec::new();
                    for (level, slice) in (0..levels).flat_map(|l| (0..2).map(move |s| (l, s))) {
                        let [across, down] = blocks(level);
                        let len = (across * down * unit) as usize;
                        let bytes: Vec<u8> = match pf {
                            // Depths of 0 to 1.
                            Depth32Float => (0..across * down)
                                .flat_map(|at| {
                                    (at as f32 / 16384.0 + slice as f32 / 2.0).to_le_bytes()
                                })
                                .collect(),
                            _ => noise(len, 31 + 7 * level + slice),
                        };
                        let (whole, row) =
                            (region([0, 0], extent(level)), u64::from(across * unit));
                        (texture.replace_region(
                            whole,
                            level,
                            slice,
                            bytes.as_slice().into(),
                            row,
                            0,
                        ))
                        .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                        let mut read = vec![0; len];
                        (texture.get_bytes(&mut read, row, 0, whole, level, slice))
                            .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                        assert!(
                            read.chunks(row as usize)
                                .skip(1)
                                .all(|other| other != &read[..row as usize]),
                            "{name}: {what}: level {level}: rows that differ"
                        );
                        wholes.push(read);
                    }
                    let of_slice = match flat {
                        true => TextureType::Type2D,
                        false => TextureType::Type1D,
                    };
                    let last = levels - 1;
                    let view = |format, of, levels, slices, index| {
                        (texture.new_texture_view(format, of, levels, slices, Some(index)))
                            .unwrap_or_else(|error| panic!("{name}: {what}: a view: {error}"))
                    };
                    // Each with its first level and slice, and how many it has.
                    let views = [
                        (texture.clone(), [0, 0], [levels, 2]),
                        (
                            view(viewed, d.texture_type, 0..levels, 0..2, 2),
                            [0, 0],
                            [levels, 2],
                        ),
                        (
                            view(pf, d.texture_type, last..levels, 1..2, 3),
                            [last, 1],
                            [1, 1],
                        ),
                        (
                            view(viewed, of_slice, 0..levels, 1..2, 4),
                            [0, 1],
                            [levels, 1],
                        ),
                    ];
                    // Through each view alone, then each row through every view in turn.
                    let alone = (0..views.len()).map(|view| view..view + 1);
                    for through in alone.chain(std::iter::once(0..views.len())) {
                        for (level, slice) in (0..levels).flat_map(|l| (0..2).map(move |s| (l, s)))
                        {
                            let [across, down] = blocks(level);
                            let len = (across * unit) as usize;
                            let whole = &wholes[(level * 2 + slice) as usize];
                            let [width, height] = extent(level);
                            // A row of blocks a call, of a 1D texture a block.
                            let calls = if flat { down } else { across };
                            let len = if flat { len } else { unit as usize };
                            for call in (0..calls).chain((0..calls).rev()) {
                                let of = match flat {
                                    true => {
                                        region([0, call * bh], [width, bh.min(height - call * bh)])
                                    }
                                    false => region([call * bw, 0], [bw.min(width - call * bw), 1]),
                                };
                                for (texture, [first, base], [has, slices]) in
                                    &views[through.clone()]
                                {
                                    let inside = (*first..first + has).contains(&level)
                                        && (*base..base + slices).contains(&slice);
                                    if !inside {
                                        continue;
                                    }
                                    let mut read = vec![0; len];
                                    (texture.get_bytes(
                                        &mut read,
                                        len as u64,
                                        0,
                                        of,
                                        level - first,
                                        slice - base,
                                    ))
                                    .expect("get_bytes");
                                    assert!(
                                        read == whole[call as usize * len..][..len],
                                        "{name}: {what}: level {level} slice {slice} call {call} \
                                         through {through:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    /// Rows read ahead answer on a device whose loss the consumer reported since, as they were
    /// read; a call past them answers the loss.
    #[test]
    fn every_device_answers_rows_read_ahead_after_a_loss() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let d = described(PixelFormat::RGBA8Unorm, [64, 64], 1);
            let texture = device.new_texture(&d, Some(1)).expect("a texture");
            let bytes = noise(64 * 64 * 4, 13);
            put(&texture, 0, 0, &bytes);
            let want = |y: u32| &bytes[y as usize * 256..][..256];
            for y in 0..2 {
                assert!(row(&texture, 64, y) == want(y), "{name}: row {y}");
            }
            device.report_loss(DeviceLoss {
                call: "vkQueuePresentKHR",
                result: vk::Result::ERROR_DEVICE_LOST,
                fault: None,
            });
            for y in 2..5 {
                assert!(row(&texture, 64, y) == want(y), "{name}: row {y}, lost");
            }
            let past = texture.get_bytes(&mut [0; 256], 256, 256, region([0, 5], [64, 1]), 0, 0);
            assert!(past.is_err(), "{name}: row 5, lost: {past:?}");
        });
    }

    /// The bytes read ahead, by their gauge: at most a band between calls and the same after each
    /// of 200 pictures, none once the program reads elsewhere, none once it reads no more for a
    /// second, and none once the device is gone, as `each_device` checks.
    #[test]
    fn every_device_counts_what_it_reads_ahead() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let d = described(PixelFormat::RGBA8Unorm, [64, 64], 1);
            let texture = device.new_texture(&d, Some(1)).expect("a texture");
            put(&texture, 0, 0, &noise(64 * 64 * 4, 19));
            let counters = device.counters();
            let held = || counters.gauges().read_ahead_bytes;
            assert_eq!(held(), 0, "{name}: before the first row");
            let pictures: Vec<u64> = (0..200)
                .map(|_| {
                    for y in 0..64 {
                        let _ = row(&texture, 64, y);
                    }
                    held()
                })
                .collect();
            assert!(
                (1..=BAND_LEN).contains(&pictures[0])
                    && pictures.iter().all(|&held| held == pictures[0]),
                "{name}: {pictures:?}"
            );
            let _ = row(&texture, 64, 0);
            assert_eq!(held(), 0, "{name}: a row elsewhere");
            let _ = row(&texture, 64, 1);
            assert!(held() > 0, "{name}: the row beside it");
            within("the device to be quiet", || held() == 0);
            let _ = (row(&texture, 64, 2), row(&texture, 64, 3));
            assert!(held() > 0, "{name}: rows read again");
        });
    }

    /// A heap's texture is read a submission a call, as other resources may name its memory. Without
    /// unified memory a Shared heap's has an image of its own instead, and its rows are read ahead.
    #[test]
    fn every_device_reads_a_heap_s_texture_a_row_a_submission() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 64)).expect("indices");
            let d = described(PixelFormat::RGBA8Unorm, [32, 32], 1);
            let len = MemoryClass::Shared.block_len();
            let block = (device.take_block(MemoryClass::Shared, len)).expect("a Shared block");
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len,
            };
            let texture =
                (device.new_heap_texture(&d, Some(1), heap, 0)).expect("a heap's texture");
            let bytes = noise(32 * 32 * 4, 5);
            put(&texture, 0, 0, &bytes);
            let counters = device.counters();
            let _ = row(&texture, 32, 31);
            let before = counters.metrics().submissions;
            for y in 0..32 {
                let want = &bytes[y as usize * 128..][..128];
                assert!(row(&texture, 32, y) == want, "{name}: row {y}");
            }
            let submissions = counters.metrics().submissions - before;
            match device.has_unified_memory() {
                true => assert_eq!(submissions, 32, "{name}: submissions"),
                false => assert!(submissions <= 6, "{name}: {submissions} submissions"),
            }
            drop(texture);
            device.release_block(block).expect("a release");
        });
    }
}
