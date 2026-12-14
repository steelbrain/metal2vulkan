//! A copy from a buffer, or from another texture, that writes a whole subresource moves that
//! level and layer from undefined (`TextureObject::away_into`, `ImageCopy::moves`), and every
//! other copy into a texture moves it from home.
//!
//! - The move's old layout: undefined for a region from the level's first texel to its edge on
//!   every axis of every aspect, at the first level and past it, a 3D level's depth whole; home
//!   for a region short of the level on any axis (a 3D level's depth among them), one aspect of a
//!   depth and stencil format, and a texture in place over a buffer, whose bytes the buffer keeps.
//!   The move's range and its source scope are the old form's either way.
//! - A copy between textures: its destination's move as a copy from a buffer's, of the level and
//!   slice it writes (a whole slice of an array, a whole level past the first of the texture it
//!   reads, both aspects of depth and stencil), and from home within one subresource; the
//!   source's from home always. Under a device cfg, whole and partial copies into a render
//!   target's levels and slices, and into images of a 3D level: each texel the copy names is the
//!   source's, and every other texel of the texture keeps its bytes.
//! - Whole refills through rt: an R8Unorm 1920 x 1080 texture of ShaderRead and RenderTarget,
//!   refilled [`REFILLS`] times on one queue by a copy from a Shared staging buffer into a Private
//!   one and from that into the texture, then read back whole to Shared memory, each read
//!   compared byte for byte with what the host wrote; every byte of a refill differs from the one
//!   before it. With the move from home, a Radeon 780M under RADV (Mesa 26.2.6) left one aligned
//!   4 x 2 cell of the previous refill in about 2 of 1000 such refills (7 of 4000 in a pure Vulkan
//!   repro of the same calls), and none with the move from undefined.

use crate::blit::{texture_copy, Side};
use crate::tests::command::on_device::{each_device, finished};
use crate::tests::labels::Label;
use crate::texture::{Placed, TextureObject};
use crate::{
    BufferLayout, CommandBufferStatus, Device, HostBytes, IndexClass, MemoryClass, PixelFormat,
    Region, StorageMode, Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
};
use ash::vk;

/// The refills of the repeat test.
const REFILLS: u64 = 1000;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

fn private(pf: PixelFormat, [w, h, d]: [u32; 3], usage: TextureUsage) -> TextureDescriptor {
    let kind = match d {
        1 => TextureType::Type2D,
        _ => TextureType::Type3D,
    };
    let mut descriptor = TextureDescriptor::new(kind, pf, w, h);
    descriptor.depth = d;
    descriptor.usage = usage;
    descriptor.storage_mode = StorageMode::Private;
    descriptor
}

/// Whether the move before a copy of `aspect` into `origin` and `size` of `level` of `texture`'s
/// first layer starts from undefined.
fn discards(
    texture: &Texture,
    aspect: vk::ImageAspectFlags,
    level: u32,
    (origin, size): ([u32; 3], [u32; 3]),
) -> bool {
    let placed = Placed {
        level,
        layer: 0,
        origin,
        size,
    };
    texture.away_into(&placed, aspect).old_layout == vk::ImageLayout::UNDEFINED
}

#[test]
fn the_move_before_a_copy_in_starts_from_undefined_for_a_whole_subresource() {
    each_device(Label::WholeCopyInMoves, |name, _, device| {
        let _grant = (device.grant_indices(IndexClass::Texture, 1, 8)).expect("indices");
        let read = TextureUsage::SHADER_READ;
        let make = |d: &TextureDescriptor, index: u32| {
            (device.new_texture(d, Some(index)))
                .unwrap_or_else(|error| panic!("{name}: a texture: {error}"))
        };
        let colour = vk::ImageAspectFlags::COLOR;
        // R8, 64 x 32, three levels: level 1 is 32 x 16.
        let mut d = private(PixelFormat::R8Unorm, [64, 32, 1], read);
        d.mipmap_level_count = 3;
        let flat = make(&d, 1);
        assert!(discards(&flat, colour, 0, ([0; 3], [64, 32, 1])), "{name}");
        assert!(discards(&flat, colour, 1, ([0; 3], [32, 16, 1])), "{name}");
        for short in [
            ([0, 0, 0], [63, 32, 1]),
            ([0, 0, 0], [64, 31, 1]),
            ([1, 0, 0], [63, 32, 1]),
            ([0, 1, 0], [64, 31, 1]),
            ([0, 0, 0], [64, 16, 1]),
        ] {
            assert!(!discards(&flat, colour, 0, short), "{name}: {short:?}");
        }
        assert!(!discards(&flat, colour, 1, ([0; 3], [64, 32, 1])), "{name}");
        // A 3D level: its depth whole, and short.
        let volume = make(&private(PixelFormat::R8Unorm, [16, 16, 8], read), 2);
        assert!(
            discards(&volume, colour, 0, ([0; 3], [16, 16, 8])),
            "{name}"
        );
        assert!(
            !discards(&volume, colour, 0, ([0; 3], [16, 16, 7])),
            "{name}"
        );
        assert!(
            !discards(&volume, colour, 0, ([0, 0, 1], [16, 16, 7])),
            "{name}"
        );
        // One aspect of depth and stencil, and both.
        let both = private(
            PixelFormat::Depth32FloatStencil8,
            [64, 32, 1],
            TextureUsage::RENDER_TARGET,
        );
        if let Ok(both) = device.new_texture(&both, Some(3)) {
            let whole = ([0; 3], [64, 32, 1]);
            let all = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            assert!(discards(&both, all, 0, whole), "{name}");
            for one in [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
                assert!(
                    !discards(&both, one, 0, whole),
                    "{name}: aspect {:#x}",
                    one.as_raw()
                );
            }
        }
        // A texture in place over a buffer keeps the buffer's bytes.
        let align = (device.minimum_linear_texture_alignment(PixelFormat::R8Unorm))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let pitch = align.max(256);
        let block = (device.take_block(MemoryClass::Shared, 64 * pitch)).expect("a block");
        let buffer = (device.new_buffer(block.id, 0, 64 * pitch, None)).expect("a buffer");
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::R8Unorm, 256, 64);
        d.usage = read;
        let over = (buffer.new_texture(&d, Some(4), 0, pitch)).expect("a texture over the buffer");
        if over.copied_over().is_none() {
            assert!(
                !discards(&over, colour, 0, ([0; 3], [256, 64, 1])),
                "{name}"
            );
        }
    });
}

/// The moves a copy of `size` texels from `from` in `source` to `to` in `destination` records:
/// whether each starts from undefined, the source's first where there are two.
fn copy_discards(
    source: &Texture,
    from: TexturePlace,
    size: [u32; 3],
    destination: &Texture,
    to: TexturePlace,
) -> Vec<bool> {
    let same = source.id() == destination.id();
    let (s, d) = (Side::of(source), Side::of(destination));
    let copy = (texture_copy(&s, from, size, &d, to, same))
        .unwrap_or_else(|error| panic!("{error}"))
        .expect("the copy copies something");
    let moves = copy.moves(source, destination);
    (moves.away().iter())
        .map(|away| away.old_layout == vk::ImageLayout::UNDEFINED)
        .collect()
}

fn at(slice: u32, level: u32, origin: [u32; 3]) -> TexturePlace {
    TexturePlace {
        slice,
        level,
        origin,
    }
}

#[test]
fn the_move_before_a_copy_between_textures_starts_from_undefined_for_a_whole_subresource() {
    each_device(Label::WholeCopyBetweenMoves, |name, _, device| {
        let _grant = (device.grant_indices(IndexClass::Texture, 1, 8)).expect("indices");
        let read = TextureUsage::SHADER_READ;
        let make = |d: &TextureDescriptor, index: u32| {
            (device.new_texture(d, Some(index)))
                .unwrap_or_else(|error| panic!("{name}: a texture: {error}"))
        };
        // R8, 64 x 32, three levels: level 1 is 32 x 16.
        let mut d = private(PixelFormat::R8Unorm, [64, 32, 1], read);
        d.mipmap_level_count = 3;
        let (from, to) = (make(&d, 1), make(&d, 2));
        let origin = at(0, 0, [0; 3]);
        assert_eq!(
            copy_discards(&from, origin, [64, 32, 1], &to, origin),
            [false, true],
            "{name}: a whole level"
        );
        let one = at(0, 1, [0; 3]);
        assert_eq!(
            copy_discards(&from, one, [32, 16, 1], &to, one),
            [false, true],
            "{name}: a whole level past the first"
        );
        for (origin, size) in [
            ([0, 0, 0], [63, 32, 1]),
            ([0, 0, 0], [64, 31, 1]),
            ([1, 0, 0], [63, 32, 1]),
            ([0, 1, 0], [64, 31, 1]),
            ([0, 0, 0], [32, 16, 1]),
        ] {
            let place = at(0, 0, origin);
            assert_eq!(
                copy_discards(&from, place, size, &to, place),
                [false, false],
                "{name}: {origin:?} {size:?}"
            );
        }
        // Within one texture: its first level's corner into the whole of its second level, two
        // subresources; regions apart in one subresource, one move from home.
        assert_eq!(
            copy_discards(&to, origin, [32, 16, 1], &to, one),
            [false, true],
            "{name}: a level into the next"
        );
        assert_eq!(
            copy_discards(&to, origin, [32, 32, 1], &to, at(0, 0, [32, 0, 0])),
            [false],
            "{name}: regions apart in one subresource"
        );
        // A whole slice of an array: its barrier names that slice alone.
        let mut d = private(PixelFormat::R8Unorm, [16, 16, 1], read);
        d.texture_type = TextureType::Type2DArray;
        d.array_length = 2;
        let array = make(&d, 3);
        assert_eq!(
            copy_discards(
                &array,
                at(0, 0, [0; 3]),
                [16, 16, 1],
                &array,
                at(1, 0, [0; 3])
            ),
            [false, true],
            "{name}: a whole slice"
        );
        // A 3D level: its depth whole, and one image of it from a 2D texture.
        let volume = |index| make(&private(PixelFormat::R8Unorm, [16, 16, 4], read), index);
        let (a, b) = (volume(4), volume(5));
        assert_eq!(
            copy_discards(&a, origin, [16, 16, 4], &b, origin),
            [false, true],
            "{name}: a 3D level whole"
        );
        assert_eq!(
            copy_discards(&a, origin, [16, 16, 3], &b, origin),
            [false, false],
            "{name}: a 3D level short of its depth"
        );
        let flat = make(&private(PixelFormat::R8Unorm, [16, 16, 1], read), 6);
        assert_eq!(
            copy_discards(&flat, origin, [16, 16, 1], &b, at(0, 0, [0, 0, 2])),
            [false, false],
            "{name}: one image of a 3D level"
        );
        // Both aspects of depth and stencil.
        let both = private(
            PixelFormat::Depth32FloatStencil8,
            [64, 32, 1],
            TextureUsage::RENDER_TARGET,
        );
        if let (Ok(x), Ok(y)) = (
            device.new_texture(&both, Some(7)),
            device.new_texture(&both, Some(8)),
        ) {
            assert_eq!(
                copy_discards(&x, origin, [64, 32, 1], &y, origin),
                [false, true],
                "{name}: depth and stencil whole"
            );
            assert_eq!(
                copy_discards(&x, origin, [64, 16, 1], &y, origin),
                [false, false],
                "{name}: depth and stencil short"
            );
        }
    });
}

/// `seed`'s bytes for `len` bytes: different at every offset of one call and between calls.
fn seeded(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| {
            (i as u8)
                .wrapping_mul(31)
                .wrapping_add(seed.wrapping_mul(97))
        })
        .collect()
}

/// One level and slice of an RGBA8 texture, whole: its extent and its bytes' layout.
struct Whole<'a> {
    texture: &'a Texture,
    level: u32,
    slice: u32,
}

impl Whole<'_> {
    fn extent(&self) -> [u32; 3] {
        let d = self.texture.descriptor();
        [d.width, d.height, d.depth].map(|e| (e >> self.level).max(1))
    }

    fn layout(&self) -> (Region, u64, u64, usize) {
        let [w, h, d] = self.extent();
        let row = u64::from(w) * 4;
        let image = row * u64::from(h);
        let region = Region {
            origin: [0; 3],
            size: [w, h, d],
        };
        (region, row, image, (image * u64::from(d)) as usize)
    }

    /// Writes `seed`'s bytes over the whole level and slice, and returns them.
    fn write(&self, seed: u8) -> Vec<u8> {
        let (region, row, image, len) = self.layout();
        let bytes = seeded(len, seed);
        (self.texture.replace_region(
            region,
            self.level,
            self.slice,
            HostBytes::from(&bytes[..]),
            row,
            image,
        ))
        .expect("replace_region");
        bytes
    }

    fn read(&self) -> Vec<u8> {
        let (region, row, image, len) = self.layout();
        let mut bytes = vec![0; len];
        (self
            .texture
            .get_bytes(&mut bytes, row, image, region, self.level, self.slice))
        .expect("get_bytes");
        bytes
    }

    /// `before` with `size` texels from `from_at` of `source`, laid out as `from`, at `to_at`.
    fn after(
        &self,
        before: &[u8],
        (from, source, from_at): (&Whole<'_>, &[u8], [u32; 3]),
        to_at: [u32; 3],
        size: [u32; 3],
    ) -> Vec<u8> {
        let (fe, te) = (from.extent(), self.extent());
        let offset = |e: [u32; 3], at: [u32; 3], y: u32, z: u32| {
            ((((at[2] + z) * e[1] + at[1] + y) * e[0] + at[0]) * 4) as usize
        };
        let mut bytes = before.to_vec();
        let len = size[0] as usize * 4;
        for z in 0..size[2] {
            for y in 0..size[1] {
                let (s, d) = (offset(fe, from_at, y, z), offset(te, to_at, y, z));
                bytes[d..d + len].copy_from_slice(&source[s..s + len]);
            }
        }
        bytes
    }
}

#[test]
fn a_copy_between_textures_keeps_every_texel_outside_its_region() {
    each_device(Label::WholeCopyBetweenKeeps, |name, _, device| {
        let _grant = (device.grant_indices(IndexClass::Texture, 1, 8)).expect("indices");
        let shared = |kind, [w, h, depth]: [u32; 3], levels, slices, usage| {
            let mut d = TextureDescriptor::new(kind, PixelFormat::RGBA8Unorm, w, h);
            d.depth = depth;
            d.mipmap_level_count = levels;
            d.array_length = slices;
            d.usage = usage;
            d.storage_mode = StorageMode::Shared;
            d
        };
        let make = |d: &TextureDescriptor, index: u32| {
            (device.new_texture(d, Some(index)))
                .unwrap_or_else(|error| panic!("{name}: a texture: {error}"))
        };
        // A render target, which a device may keep compressed.
        let rendered = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
        let array = shared(TextureType::Type2DArray, [64, 32, 1], 2, 2, rendered);
        let (source, target) = (make(&array, 1), make(&array, 2));
        let whole = |texture, level, slice| Whole {
            texture,
            level,
            slice,
        };
        let levels = [(0, 0), (0, 1), (1, 0), (1, 1)];
        let sources: Vec<_> = (levels.iter().zip(1..))
            .map(|(&(level, slice), seed)| whole(&source, level, slice).write(seed))
            .collect();
        let queue = device.new_command_queue(4).expect("a queue");
        let run = |copies: &[(TexturePlace, [u32; 3], &Texture, &Texture, TexturePlace)]| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            for &(from, size, s, d, to) in copies {
                (encoder.copy_from_texture(s, from, size, d, to))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        };
        // Into the whole of level 0 slice 1, which moves from undefined; then into it again, a
        // region short of the level's edge on each side; and into level 1 slice 0, a region
        // inside it. Each in its own command buffer, then, the target written again, the same
        // three in one.
        let into_whole = (at(0, 0, [0; 3]), [64, 32, 1], at(1, 0, [0; 3]));
        let into_part = (at(0, 0, [3, 2, 0]), [57, 27, 1], at(1, 0, [1, 4, 0]));
        let into_level = (at(1, 1, [5, 3, 0]), [20, 9, 1], at(0, 1, [7, 6, 0]));
        assert_eq!(
            copy_discards(&source, into_whole.0, into_whole.1, &target, into_whole.2),
            [false, true],
            "{name}: the whole copy's move"
        );
        assert_eq!(
            copy_discards(&source, into_part.0, into_part.1, &target, into_part.2),
            [false, false],
            "{name}: the partial copy's move"
        );
        let index = |place: TexturePlace| {
            (levels.iter())
                .position(|&(level, slice)| (level, slice) == (place.level, place.slice))
                .expect("a level and slice")
        };
        let w = |place: TexturePlace, texture| whole(texture, place.level, place.slice);
        for (together, seeds) in [(false, 11..), (true, 21..)] {
            let mut want: Vec<_> = (levels.iter().zip(seeds))
                .map(|(&(level, slice), seed)| whole(&target, level, slice).write(seed))
                .collect();
            let copies = [into_whole, into_part, into_level];
            for &(from, size, to) in &copies {
                let (f, t) = (index(from), index(to));
                want[t] = w(to, &target).after(
                    &want[t],
                    (&w(from, &source), &sources[f], from.origin),
                    to.origin,
                    size,
                );
            }
            let recorded = copies.map(|(from, size, to)| (from, size, &source, &target, to));
            match together {
                false => recorded
                    .iter()
                    .for_each(|copy| run(std::slice::from_ref(copy))),
                true => run(&recorded),
            }
            for (&(level, slice), want) in levels.iter().zip(&want) {
                assert!(
                    whole(&target, level, slice).read() == *want,
                    "{name}: level {level} slice {slice}, together {together}"
                );
            }
        }
        // A 3D level: one image of it from a 2D texture, the others kept; then the whole level
        // from another 3D texture.
        let read = TextureUsage::SHADER_READ;
        let volume = shared(TextureType::Type3D, [16, 8, 4], 1, 1, read);
        let (deep, flat) = (
            make(&volume, 3),
            make(&shared(TextureType::Type2D, [16, 8, 1], 1, 1, read), 4),
        );
        let (into, plane) = (whole(&deep, 0, 0), whole(&flat, 0, 0));
        let (before, image) = (into.write(31), plane.write(32));
        let one_image = into.after(&before, (&plane, &image, [0; 3]), [0, 0, 2], [16, 8, 1]);
        run(&[(
            at(0, 0, [0; 3]),
            [16, 8, 1],
            &flat,
            &deep,
            at(0, 0, [0, 0, 2]),
        )]);
        assert!(into.read() == one_image, "{name}: one image of a 3D level");
        let other = make(&volume, 5);
        let other_bytes = whole(&other, 0, 0).write(33);
        assert_eq!(
            copy_discards(
                &other,
                at(0, 0, [0; 3]),
                [16, 8, 4],
                &deep,
                at(0, 0, [0; 3])
            ),
            [false, true],
            "{name}: the whole 3D level's move"
        );
        run(&[(
            at(0, 0, [0; 3]),
            [16, 8, 4],
            &other,
            &deep,
            at(0, 0, [0; 3]),
        )]);
        assert!(into.read() == other_bytes, "{name}: a whole 3D level");
    });
}

/// The byte at column `x` of row `y` in refill 0; each refill's is 37 more than the last's.
fn pattern(x: u32, y: u32) -> u8 {
    ((x * 3) ^ (y * 5)) as u8
}

/// Adds 37 to each byte of `bytes`, eight at a time: no carry crosses a byte, as each byte's low
/// seven bits and 37's sum below 256 and the high bit is added apart.
fn advance(bytes: &mut [u8]) {
    const K: u64 = 0x2525_2525_2525_2525;
    const H: u64 = 0x8080_8080_8080_8080;
    let (chunks, rest) = bytes.as_chunks_mut::<8>();
    for chunk in chunks {
        let a = u64::from_ne_bytes(*chunk);
        let sum = ((a & !H) + (K & !H)) ^ ((a ^ K) & H);
        *chunk = sum.to_ne_bytes();
    }
    for byte in rest {
        *byte = byte.wrapping_add(37);
    }
}

#[test]
fn whole_refills_of_a_render_target_each_read_back_whole() {
    each_device(Label::WholeCopyInRefills, |name, _, device| {
        let _grant = (device.grant_indices(IndexClass::Texture, 1, 1)).expect("indices");
        let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
        let d = private(PixelFormat::R8Unorm, [WIDTH, HEIGHT, 1], usage);
        let texture = (device.new_texture(&d, Some(1))).expect("the texture");
        refill(name, &device, &texture);
    });
}

fn refill(name: &str, device: &Device, texture: &Texture) {
    let bytes = u64::from(WIDTH * HEIGHT);
    let room = bytes.next_multiple_of(1 << 20);
    let shared = (device.take_block(MemoryClass::Shared, 2 * room)).expect("a Shared block");
    let private = (device.take_block(MemoryClass::Private, room)).expect("a Private block");
    let buffer = |block: &crate::Block, offset: u64| {
        (device.new_buffer(block.id, offset, bytes, None)).expect("a buffer")
    };
    let (staging, back, local) = (
        buffer(&shared, 0),
        buffer(&shared, room),
        buffer(&private, 0),
    );
    let host = |buffer: &crate::Buffer| buffer.contents().expect("a Shared buffer's contents");
    let queue = device.new_command_queue(4).expect("a queue");
    let layout = BufferLayout {
        offset: 0,
        bytes_per_row: u64::from(WIDTH),
        bytes_per_image: bytes,
    };
    let place = TexturePlace {
        slice: 0,
        level: 0,
        origin: [0; 3],
    };
    let mut want: Vec<u8> = (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| pattern(x, y)))
        .collect();
    let mut stale = Vec::new();
    for r in 1..=REFILLS {
        advance(&mut want);
        // SAFETY: the staging buffer is mapped for `bytes`, and no work uses it now.
        unsafe {
            std::ptr::copy_nonoverlapping(want.as_ptr(), host(&staging).as_ptr(), want.len())
        };
        let fill = queue.command_buffer().expect("a command buffer");
        let mut e = fill.blit_command_encoder().expect("an encoder");
        (e.copy_from_buffer_to_buffer(&staging, 0, &local, 0, bytes)).expect("the staging copy");
        (e.copy_from_buffer(&local, layout, [WIDTH, HEIGHT, 1], texture, place))
            .expect("the copy in");
        e.end_encoding();
        fill.commit().expect("a commit");
        let read = queue.command_buffer().expect("a command buffer");
        let mut e = read.blit_command_encoder().expect("an encoder");
        (e.copy_from_texture_to_buffer(texture, place, [WIDTH, HEIGHT, 1], &back, layout))
            .expect("the read");
        e.end_encoding();
        read.commit().expect("a commit");
        for (what, cb) in [("read", &read), ("fill", &fill)] {
            finished(name, cb);
            assert_eq!(
                cb.status(),
                CommandBufferStatus::Completed,
                "{name}: the {what}"
            );
        }
        // SAFETY: the read-back is mapped for `bytes`, and its work has completed.
        let got = unsafe { std::slice::from_raw_parts(host(&back).as_ptr(), bytes as usize) };
        if got != want.as_slice() {
            let wrong = got.iter().zip(&want).filter(|(g, w)| g != w).count();
            let first = got.iter().zip(&want).position(|(g, w)| g != w).unwrap_or(0);
            let (x, y) = (first as u32 % WIDTH, first as u32 / WIDTH);
            stale.push(format!(
                "refill {r}: {wrong} bytes, the first at ({x}, {y})"
            ));
        }
    }
    assert!(
        stale.is_empty(),
        "{name}: refills whose read-back differs from what the host wrote, of {REFILLS}: {stale:?}"
    );
}
