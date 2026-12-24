//! Metal's two copies of whole surfaces, `copy_from_texture_slices_and_levels` and
//! `copy_from_texture_to_texture`.
//!
//! - The levels the second pairs, as `MTLBlitCommandEncoder.h` says: the first level of one
//!   texture and the level of the other of that size, and none where neither texture has one, a
//!   level past a texture's last among them.
//! - Under a device cfg, on every device of the cfg's kind: a cube of ten levels onto another is
//!   one submission of one copy between its two barriers, and the segment's end.
//! - Under a device cfg, on every device of the cfg's kind: after a copy of some slices and levels
//!   of a cube into a cube array, of one 1D array's into another's, of a 2D level into a 3D one
//!   one texel deep, and after a whole copy between cubes, an array and a cube, arrays of unlike
//!   counts of slices and levels, 3D textures, BC1 textures (levels smaller than a block among
//!   them) and textures of depth and stencil both, every slice and level of the destination holds
//!   the bytes of the slice and level Metal copies there, or its own: which those are is as an
//!   Apple M3 Max, macOS 27.0.1, answers (probe `whole_surface_copies.m` in the conformance
//!   crate). So do slices of one texture onto its own one up and one down, from the texture and
//!   from its view, and its levels from other slices.
//! - Under a device cfg, on every device of the cfg's kind: what Metal's validation layer stops
//!   is refused and records nothing, the encoder going on; no slices and no levels copy nothing
//!   wherever they start; a memoryless texture fails the command buffer, but not where nothing is
//!   copied.
//! - Under a device cfg, on every device of the cfg's kind: between two textures of one heap whose
//!   bytes meet, every level's copy is `Gap::OverlappingCopy`, counted once and recording nothing;
//!   between two apart, while those two share memory, each slice and level copies, and so between
//!   one of a heap and one of none; between two that lie in no heap one copy takes them all.

use crate::blit::paired_levels;
use crate::{PixelFormat, TextureDescriptor, TextureType};

#[test]
fn a_whole_copy_pairs_the_first_level_of_one_texture_with_its_size_in_the_other() {
    use TextureType::{Type2D, Type3D};
    let of = |texture_type, [w, h, depth]: [u32; 3], levels| {
        let mut d = TextureDescriptor::new(texture_type, PixelFormat::R32Uint, w, h);
        d.depth = depth;
        d.mipmap_level_count = levels;
        d
    };
    let flat = |w, h, levels| of(Type2D, [w, h, 1], levels);
    let cases = [
        (flat(8, 8, 4), flat(8, 8, 1), Some((0, 0))),
        (flat(8, 8, 4), flat(4, 4, 3), Some((1, 0))),
        (flat(4, 4, 3), flat(8, 8, 4), Some((0, 1))),
        (flat(6, 6, 3), flat(3, 3, 2), Some((1, 0))),
        (flat(5, 5, 3), flat(2, 2, 2), Some((1, 0))),
        (flat(16, 16, 5), flat(1, 1, 1), Some((4, 0))),
        (flat(8, 4, 4), flat(4, 2, 3), Some((1, 0))),
        (
            of(Type3D, [8, 8, 4], 2),
            of(Type3D, [4, 4, 2], 2),
            Some((1, 0)),
        ),
        // No size of one is the other's first.
        (flat(8, 8, 4), flat(3, 3, 2), None),
        (flat(8, 4, 4), flat(4, 8, 4), None),
        (flat(8, 4, 4), flat(4, 4, 3), None),
        // The level of that size lies past the texture's last.
        (flat(16, 16, 1), flat(8, 8, 1), None),
        (flat(8, 8, 1), flat(16, 16, 1), None),
        (flat(16, 16, 2), flat(4, 4, 1), None),
    ];
    for (s, d, want) in cases {
        assert_eq!(paired_levels(&s, &d), want, "{s:?} into {d:?}");
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::Buffers;
    use crate::tests::labels::Label;
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        BlitCommandEncoder, BlitOption, Buffer, BufferLayout, CommandBufferError, CommandQueue,
        Device, Error, Gap, HeapRange, IndexClass, MemoryClass, PixelFormat, Refusal, StorageMode,
        Texture, TextureDescriptor, TexturePlace, TextureType,
    };
    use std::ops::Range;

    /// A slice and a level of a texture.
    type Surface = (u32, u32);

    /// A Private texture's descriptor.
    fn of(
        texture_type: TextureType,
        pixel_format: PixelFormat,
        [w, h, depth]: [u32; 3],
        levels: u32,
        array: u32,
    ) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(texture_type, pixel_format, w, h);
        d.depth = depth;
        d.mipmap_level_count = levels;
        d.array_length = array;
        d.storage_mode = StorageMode::Private;
        d
    }

    fn slices(d: &TextureDescriptor) -> u32 {
        match d.texture_type {
            TextureType::Cube | TextureType::CubeArray => 6 * d.array_length,
            _ => d.array_length,
        }
    }

    fn size(d: &TextureDescriptor, level: u32) -> [u32; 3] {
        [d.width, d.height, d.depth].map(|e| (e >> level).max(1))
    }

    /// The planes a copy between a buffer and a texture of `pf` names one at a time, each one's
    /// bytes a copy unit, and the texels square a unit covers.
    fn planes(pf: PixelFormat) -> (&'static [(BlitOption, u32)], u32) {
        match pf {
            PixelFormat::Depth32FloatStencil8 => (
                &[
                    (BlitOption::DepthFromDepthStencil, 4),
                    (BlitOption::StencilFromDepthStencil, 1),
                ],
                1,
            ),
            PixelFormat::BC1RGBA => (&[(BlitOption::None, 8)], 4),
            PixelFormat::R8Unorm => (&[(BlitOption::None, 1)], 1),
            _ => (&[(BlitOption::None, 4)], 1),
        }
    }

    /// Every surface of a texture of `d`, each plane of it apart: where its bytes lie in a buffer
    /// that holds them all.
    fn laid(d: &TextureDescriptor) -> Vec<(Surface, BlitOption, BufferLayout, Range<usize>)> {
        let (planes, block) = planes(d.pixel_format);
        let mut end = 0u64;
        let mut all = Vec::new();
        for slice in 0..slices(d) {
            for level in 0..d.mipmap_level_count {
                let [w, h, depth] = size(d, level);
                for &(option, unit) in planes {
                    let row = u64::from(w.div_ceil(block) * unit);
                    let image = row * u64::from(h.div_ceil(block));
                    let len = image * u64::from(depth);
                    let layout = BufferLayout {
                        offset: end,
                        bytes_per_row: row,
                        bytes_per_image: image,
                    };
                    let bytes = end as usize..(end + len) as usize;
                    all.push(((slice, level), option, layout, bytes));
                    end = (end + len).next_multiple_of(16);
                }
            }
        }
        all
    }

    /// Bytes for every surface of a texture of `d`, no two surfaces' alike, nor two seeds': a
    /// depth's are floats inside 0 to 1.
    fn bytes(d: &TextureDescriptor, seed: u32) -> Vec<u8> {
        let all = laid(d);
        let mut bytes = vec![0; all.last().expect("a surface").3.end];
        for (n, (_, option, _, at)) in all.into_iter().enumerate() {
            for (i, unit) in bytes[at].chunks_mut(4).enumerate() {
                let word = (i as u32 + 1)
                    .wrapping_mul(0x9e37_79b1)
                    .wrapping_add((n as u32 * 2 + seed + 1).wrapping_mul(0x85eb_ca6b));
                let word = match option {
                    BlitOption::DepthFromDepthStencil => {
                        ((word >> 8) as f32 / 16_777_216.0).to_bits()
                    }
                    _ => word,
                };
                unit.copy_from_slice(&word.to_le_bytes()[..unit.len()]);
            }
        }
        bytes
    }

    /// Every surface of `texture` from `buffer`, or into it.
    fn every_surface(
        encoder: &mut BlitCommandEncoder,
        texture: &Texture,
        buffer: &Buffer,
        into: bool,
    ) {
        let d = texture.descriptor();
        for ((slice, level), option, layout, _) in laid(d) {
            let at = TexturePlace {
                slice,
                level,
                origin: [0; 3],
            };
            let size = size(d, level);
            match into {
                true => {
                    encoder.copy_from_buffer_with_options(buffer, layout, size, texture, at, option)
                }
                false => encoder.copy_from_texture_to_buffer_with_options(
                    texture, at, size, buffer, layout, option,
                ),
            }
            .unwrap_or_else(|error| panic!("slice {slice}, level {level}: {error}"));
        }
    }

    fn read(buffer: &Buffer) -> Vec<u8> {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, `length` bytes long, and no GPU work uses it.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }.to_vec()
    }

    /// What one encoder records with `body`, in a command buffer of its own, run to its end.
    fn encoded(
        name: &str,
        queue: &CommandQueue,
        body: impl FnOnce(&mut BlitCommandEncoder),
    ) -> Option<CommandBufferError> {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        body(&mut encoder);
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        command_buffer.error()
    }

    fn made(name: &str, device: &Device, d: &TextureDescriptor) -> Option<Texture> {
        match device.new_texture_for_views(d) {
            Ok(texture) => Some(texture),
            Err(Error::Unsupported(Gap::TextureFormat { .. })) => {
                skipped(name, format_args!("makes no {:?} texture", d.pixel_format));
                None
            }
            Err(error) => panic!("{name}: {d:?}: {error}"),
        }
    }

    /// One copy: its textures, the call, and the source surface each destination surface holds
    /// after it, `None` for its own.
    struct Copy<'a> {
        case: &'a str,
        from: &'a Texture,
        to: &'a Texture,
        call: &'a dyn Fn(&mut BlitCommandEncoder) -> Result<(), Error>,
        lands: &'a dyn Fn(Surface) -> Option<Surface>,
    }

    impl Copy<'_> {
        /// Runs it over textures of known bytes, compares every byte of the destination, and
        /// returns the barriers the copy took.
        fn check(&self, name: &str, device: &Device, queue: &CommandQueue) -> u64 {
            let case = self.case;
            let (s, d) = (self.from.descriptor(), self.to.descriptor());
            let (source, before) = (bytes(s, 0), bytes(d, 1));
            let one = self.from.id() == self.to.id();
            let len = source.len().max(before.len()) as u64;
            let mut buffers = Buffers::sized(device, 3 * (len + 256));
            let upload = [&source, &before].map(|bytes| buffers.of(device, bytes));
            let after = buffers.of(device, &vec![0xa5; before.len()]);
            let error = encoded(name, queue, |encoder| {
                if !one {
                    every_surface(encoder, self.to, &upload[1], true);
                }
                every_surface(encoder, self.from, &upload[0], true);
            });
            assert_eq!(error, None, "{name}: {case}: the bytes in");
            settled(device);
            let counters = device.counters();
            let metrics = counters.metrics();
            let error = encoded(name, queue, |encoder| {
                (self.call)(encoder).unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
            });
            assert_eq!(error, None, "{name}: {case}");
            let ran = counters.metrics();
            let barriers = ran.blit_barriers - metrics.blit_barriers;
            assert_eq!(
                (
                    ran.submissions - metrics.submissions,
                    ran.bytes_copied - metrics.bytes_copied
                ),
                (u64::from(barriers > 0), 0),
                "{name}: {case}: submissions, bytes of the runtime's own"
            );
            let error = encoded(name, queue, |encoder| {
                every_surface(encoder, self.to, &after, false);
            });
            assert_eq!(error, None, "{name}: {case}: the bytes out");
            let after = read(&after);
            let sources = laid(s);
            for (surface, option, _, at) in laid(d) {
                let want = match (self.lands)(surface) {
                    Some(from) => {
                        let found = (sources.iter())
                            .find(|(surface, plane, ..)| (*surface, *plane) == (from, option));
                        &source[found.expect("a source surface").3.clone()]
                    }
                    None if one => &source[at.clone()],
                    None => &before[at.clone()],
                };
                assert!(
                    after[at] == *want,
                    "{name}: {case}: slice {}, level {} of {option:?}",
                    surface.0,
                    surface.1
                );
            }
            barriers
        }
    }

    /// A cube of ten levels onto another: one submission, the copy's two barriers and the
    /// segment's end, whichever of the two calls names them, and nothing of the runtime's own
    /// copied.
    #[test]
    fn every_device_copies_a_cube_s_levels_between_two_barriers() {
        each_device(Label::WholeSurfacesCounted, |name, _, device| {
            let d = of(
                TextureType::Cube,
                PixelFormat::R8Unorm,
                [512, 512, 1],
                10,
                1,
            );
            let [from, to] = [(); 2].map(|()| made(name, &device, &d).expect("a cube"));
            let queue = device.new_command_queue(4).expect("a queue");
            let first = encoded(name, &queue, |encoder| {
                let at = TexturePlace::default();
                (encoder.copy_from_texture(&from, at, [1, 1, 1], &to, at)).expect("a copy");
            });
            assert_eq!(first, None, "{name}");
            let counters = device.counters();
            type Call<'a> = &'a dyn Fn(&mut BlitCommandEncoder) -> Result<(), Error>;
            let calls: [(&str, Call); 2] = [
                ("slices and levels", &|encoder| {
                    encoder.copy_from_texture_slices_and_levels(&from, 0..6, 0..10, &to, 0, 0)
                }),
                ("the whole texture", &|encoder| {
                    encoder.copy_from_texture_to_texture(&from, &to)
                }),
            ];
            for (case, call) in calls {
                settled(&device);
                let before = counters.metrics();
                let error = encoded(name, &queue, |encoder| {
                    call(encoder).unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                });
                assert_eq!(error, None, "{name}: {case}");
                let after = counters.metrics();
                assert_eq!(
                    (
                        after.blit_barriers - before.blit_barriers,
                        after.barriers - before.barriers,
                        after.submissions - before.submissions,
                        after.bytes_copied - before.bytes_copied,
                    ),
                    (2, 3, 1, 0),
                    "{name}: {case}: blit barriers, barriers, submissions, bytes copied"
                );
            }
        });
    }

    /// Every slice and level lands where Metal's does, and every other keeps its bytes.
    #[test]
    fn every_device_copies_whole_surfaces_where_metal_does() {
        use PixelFormat::{Depth32FloatStencil8, R32Uint, R8Unorm, RGBA8Unorm, BC1RGBA};
        use TextureType::{Cube, CubeArray, Type1DArray, Type2D, Type2DArray, Type3D};
        each_device(Label::WholeSurfacesValues, |name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            let mut ran = 0;
            // Some slices and levels, from and to places of their own.
            let counted = [
                (
                    "faces 1 to 5 of a cube into a cube array",
                    of(Cube, RGBA8Unorm, [16, 16, 1], 5, 1),
                    of(CubeArray, RGBA8Unorm, [32, 32, 1], 6, 2),
                    (1..6, 1..4),
                    (4, 2),
                ),
                (
                    "a 1D array into another",
                    of(Type1DArray, R32Uint, [16, 1, 1], 1, 5),
                    of(Type1DArray, R32Uint, [16, 1, 1], 1, 4),
                    (2..5, 0..1),
                    (1, 0),
                ),
                (
                    "a 2D texture into a 3D one of one texel's depth",
                    of(Type2D, R8Unorm, [8, 8, 1], 3, 1),
                    of(Type3D, R8Unorm, [8, 8, 1], 3, 1),
                    (0..1, 0..3),
                    (0, 0),
                ),
                (
                    "depth and stencil both",
                    of(Type2DArray, Depth32FloatStencil8, [16, 8, 1], 3, 3),
                    of(Type2DArray, Depth32FloatStencil8, [16, 8, 1], 4, 3),
                    (1..3, 0..2),
                    (0, 0),
                ),
            ];
            for (case, s, d, (slices, levels), (to_slice, to_level)) in counted {
                let (Some(from), Some(to)) = (made(name, &device, &s), made(name, &device, &d))
                else {
                    continue;
                };
                let copy = Copy {
                    case,
                    from: &from,
                    to: &to,
                    call: &|encoder| {
                        encoder.copy_from_texture_slices_and_levels(
                            &from,
                            slices.clone(),
                            levels.clone(),
                            &to,
                            to_slice,
                            to_level,
                        )
                    },
                    lands: &|(slice, level)| {
                        let from = (
                            (slices.start + slice).checked_sub(to_slice)?,
                            (levels.start + level).checked_sub(to_level)?,
                        );
                        (slices.contains(&from.0) && levels.contains(&from.1)).then_some(from)
                    },
                };
                copy.check(name, &device, &queue);
                ran += 1;
            }
            // Every slice and level both textures have: `levels.0` of the source's and
            // `levels.1` of the destination's are one size.
            let whole = [
                (
                    "a cube onto a cube",
                    of(Cube, RGBA8Unorm, [16, 16, 1], 5, 1),
                    of(Cube, RGBA8Unorm, [16, 16, 1], 5, 1),
                    (0, 0),
                ),
                (
                    "an array of six into a cube",
                    of(Type2DArray, R32Uint, [4, 4, 1], 3, 6),
                    of(Cube, R32Uint, [4, 4, 1], 3, 1),
                    (0, 0),
                ),
                (
                    "three slices of four levels into two of two",
                    of(Type2DArray, R32Uint, [8, 8, 1], 4, 3),
                    of(Type2DArray, R32Uint, [4, 4, 1], 2, 2),
                    (1, 0),
                ),
                (
                    "two slices of two levels into three of four",
                    of(Type2DArray, R32Uint, [4, 4, 1], 2, 2),
                    of(Type2DArray, R32Uint, [8, 8, 1], 4, 3),
                    (0, 1),
                ),
                (
                    "a 3D texture onto another",
                    of(Type3D, R8Unorm, [8, 8, 4], 4, 1),
                    of(Type3D, R8Unorm, [8, 8, 4], 4, 1),
                    (0, 0),
                ),
                (
                    "blocks, and levels smaller than one",
                    of(Type2DArray, BC1RGBA, [24, 12, 1], 5, 2),
                    of(Type2DArray, BC1RGBA, [24, 12, 1], 5, 2),
                    (0, 0),
                ),
                (
                    "depth and stencil both, whole",
                    of(Type2DArray, Depth32FloatStencil8, [8, 8, 1], 2, 2),
                    of(Type2DArray, Depth32FloatStencil8, [8, 8, 1], 2, 2),
                    (0, 0),
                ),
            ];
            for (case, s, d, levels) in whole {
                let (Some(from), Some(to)) = (made(name, &device, &s), made(name, &device, &d))
                else {
                    continue;
                };
                let copy = Copy {
                    case,
                    from: &from,
                    to: &to,
                    call: &|encoder| encoder.copy_from_texture_to_texture(&from, &to),
                    lands: &|(slice, level)| {
                        let from = (slice, (levels.0 + level).checked_sub(levels.1)?);
                        (slice < self::slices(&s) && from.1 < s.mipmap_level_count).then_some(from)
                    },
                };
                copy.check(name, &device, &queue);
                ran += 1;
            }
            println!("{name}: {ran} copies of whole surfaces, each slice and level Metal's");
        });
    }

    /// Slices of one texture onto its own, from the texture and from its view: each holds what its
    /// source held before the call, as an Apple M3 Max leaves them. Each slice and level is a copy
    /// between two barriers.
    #[test]
    fn every_device_copies_a_texture_s_slices_onto_its_own() {
        each_device(Label::WholeSurfacesWithin, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 4096, 1)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let array = TextureType::Type2DArray;
            let format = PixelFormat::R32Uint;
            let texture = made(name, &device, &of(array, format, [16, 16, 1], 4, 5));
            let texture = texture.expect("an array");
            // The view's slice 0 is the texture's slice 1, its level 0 the texture's level 1.
            let view = (texture.new_texture_view(format, array, 1..4, 1..5, Some(4096)))
                .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
            let cases = [
                ("one slice up", &texture, (0..4, 0..1), (1, 0), 0, 4),
                ("one slice down", &texture, (1..5, 0..2), (0, 0), 0, 8),
                ("levels of two others", &texture, (0..2, 1..4), (2, 1), 0, 6),
                ("onto itself", &texture, (0..5, 0..4), (0, 0), 0, 0),
                (
                    "its view's one slice down",
                    &view,
                    (0..4, 0..2),
                    (0, 1),
                    1,
                    8,
                ),
            ];
            for (case, from, (slices, levels), (to_slice, to_level), base, copies) in cases {
                let copy = Copy {
                    case,
                    from: &texture,
                    to: &texture,
                    call: &|encoder| {
                        encoder.copy_from_texture_slices_and_levels(
                            from,
                            slices.clone(),
                            levels.clone(),
                            &texture,
                            to_slice,
                            to_level,
                        )
                    },
                    lands: &|(slice, level)| {
                        let at = (
                            (slices.start + slice).checked_sub(to_slice)?,
                            (levels.start + level).checked_sub(to_level)?,
                        );
                        (slices.contains(&at.0) && levels.contains(&at.1))
                            .then_some((at.0 + base, at.1 + base))
                    },
                };
                assert_eq!(
                    copy.check(name, &device, &queue),
                    2 * copies,
                    "{name}: {case}: its barriers"
                );
            }
        });
    }

    /// What Metal's validation layer stops is refused before anything is recorded; counts of none
    /// copy nothing; a memoryless texture fails the command buffer where something is copied.
    #[test]
    fn every_device_refuses_whole_surfaces_that_do_not_match() {
        use PixelFormat::{R32Sint, R32Uint, RGBA8Unorm};
        use TextureType::{Cube, Type2D, Type2DArray, Type2DMultisample};
        each_device(Label::WholeSurfacesRefused, |name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            let make = |d: &TextureDescriptor| made(name, &device, d).expect("a texture");
            let array = make(&of(Type2DArray, R32Uint, [8, 8, 1], 2, 3));
            let other = make(&of(Type2DArray, R32Uint, [8, 8, 1], 2, 3));
            let cube = make(&of(Cube, R32Uint, [8, 8, 1], 2, 1));
            let small = make(&of(Type2DArray, R32Uint, [4, 4, 1], 1, 3));
            let odd = make(&of(Type2D, R32Uint, [3, 3, 1], 1, 1));
            let one_level = make(&of(Type2D, R32Uint, [16, 16, 1], 1, 1));
            let signed = make(&of(Type2DArray, R32Sint, [8, 8, 1], 2, 3));
            let one_sample = make(&of(Type2D, RGBA8Unorm, [8, 8, 1], 1, 1));
            let samples = {
                let mut d = of(Type2DMultisample, RGBA8Unorm, [8, 8, 1], 1, 1);
                d.sample_count = 4;
                d.usage = crate::TextureUsage::RENDER_TARGET;
                make(&d)
            };
            let region = |level, slice| Error::Refused(Refusal::TextureRegion { level, slice });
            let sizes = |source, destination| {
                Error::Refused(Refusal::TextureCopySize {
                    source,
                    destination,
                })
            };
            let formats = |source, destination| {
                Error::Refused(Refusal::TextureCopyMismatch {
                    source,
                    destination,
                })
            };
            let metrics = device.counters().metrics();
            let error = encoded(name, &queue, |encoder| {
                let mut copy = |from: &Texture, slices, levels, to: &Texture, slice, level| {
                    encoder
                        .copy_from_texture_slices_and_levels(from, slices, levels, to, slice, level)
                };
                let refused = [
                    (
                        copy(&array, 0..4, 0..2, &other, 0, 0),
                        region(1, 3),
                        "slices",
                    ),
                    (
                        copy(&array, 0..3, 0..3, &other, 0, 0),
                        region(2, 2),
                        "levels",
                    ),
                    (copy(&array, 0..2, 0..1, &other, 2, 0), region(0, 3), "to"),
                    (
                        copy(&array, 0..1, 0..2, &other, 0, u32::MAX),
                        region(u32::MAX, 0),
                        "the last level a number names",
                    ),
                    (copy(&cube, 0..7, 0..1, &other, 0, 0), region(0, 6), "faces"),
                    (
                        copy(&array, 0..3, 0..1, &small, 0, 0),
                        sizes([8, 8, 1], [4, 4, 1]),
                        "a smaller level",
                    ),
                    (
                        copy(&small, 0..1, 0..1, &array, 0, 0),
                        sizes([4, 4, 1], [8, 8, 1]),
                        "a larger level",
                    ),
                    (
                        copy(&array, 0..3, 0..2, &signed, 0, 0),
                        formats(R32Uint, R32Sint),
                        "formats",
                    ),
                    (
                        copy(&one_sample, 0..1, 0..1, &samples, 0, 0),
                        formats(RGBA8Unorm, RGBA8Unorm),
                        "sample counts",
                    ),
                    (
                        encoder.copy_from_texture_to_texture(&array, &odd),
                        sizes([8, 8, 1], [3, 3, 1]),
                        "no level of one size",
                    ),
                    (
                        encoder.copy_from_texture_to_texture(&one_level, &array),
                        sizes([16, 16, 1], [8, 8, 1]),
                        "a level past the last",
                    ),
                ];
                for (answer, want, case) in refused {
                    let error = answer.expect_err(case);
                    assert_eq!(error.to_string(), want.to_string(), "{name}: {case}");
                    assert_eq!(error.basis(), want.basis(), "{name}: {case}");
                }
                // None, in range, out of it and between textures that do not match.
                for (from, slices, levels, to, at) in [
                    (&array, 0..0, 0..2, &other, 0),
                    (&array, 0..3, 1..1, &other, 0),
                    (&array, 9..9, 0..2, &other, 9),
                    (&array, 0..3, 9..9, &signed, 9),
                ] {
                    encoder
                        .copy_from_texture_slices_and_levels(from, slices, levels, to, at, at)
                        .unwrap_or_else(|error| panic!("{name}: none: {error}"));
                }
            });
            assert_eq!(error, None, "{name}");
            let after = device.counters().metrics();
            assert_eq!(
                after.blit_barriers - metrics.blit_barriers,
                0,
                "{name}: nothing is recorded"
            );

            let memoryless = {
                let mut d = of(Type2D, RGBA8Unorm, [8, 8, 1], 2, 1);
                d.storage_mode = StorageMode::Memoryless;
                d.usage = crate::TextureUsage::RENDER_TARGET;
                make(&d)
            };
            let private = make(&of(Type2D, RGBA8Unorm, [8, 8, 1], 2, 1));
            let failed = Some(CommandBufferError::InvalidResource);
            let whole = encoded(name, &queue, |encoder| {
                (encoder.copy_from_texture_to_texture(&memoryless, &private))
                    .unwrap_or_else(|error| panic!("{name}: memoryless: {error}"));
            });
            assert_eq!(whole, failed, "{name}: a memoryless texture's copy");
            let none = encoded(name, &queue, |encoder| {
                encoder
                    .copy_from_texture_slices_and_levels(&memoryless, 0..0, 0..1, &private, 0, 0)
                    .unwrap_or_else(|error| panic!("{name}: memoryless: {error}"));
            });
            assert_eq!(none, None, "{name}: none of a memoryless texture's slices");
        });
    }

    /// Between textures of one heap whose bytes meet no copy command keeps an order; between two
    /// apart beside them, or one of them and a texture of no heap, each slice and level is a copy
    /// of its own; between two textures of no heap, whatever a heap's do, one copy is all.
    #[test]
    fn every_device_copies_whole_surfaces_of_a_heap_whose_memory_does_not_meet() {
        each_device(Label::WholeSurfacesHeap, |name, _, device| {
            let d = of(
                TextureType::Type2DArray,
                PixelFormat::RGBA8Unorm,
                [16, 16, 1],
                2,
                2,
            );
            let fit = (device.heap_texture_size_and_align(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let second = fit.size.next_multiple_of(fit.align);
            let len = second + fit.size;
            let block = (device.take_block(MemoryClass::Private, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len,
            };
            let texture = |offset| {
                (device.new_heap_texture_for_views(&d, heap, offset))
                    .unwrap_or_else(|error| panic!("{name}: at {offset}: {error}"))
            };
            let (first, apart, alias) = (texture(0), texture(second), texture(0));
            let queue = device.new_command_queue(4).expect("a queue");
            let counters = device.counters();
            let metrics = counters.metrics();
            let error = encoded(name, &queue, |encoder| {
                let answer = encoder.copy_from_texture_to_texture(&first, &alias);
                assert!(
                    matches!(answer, Err(Error::Unsupported(Gap::OverlappingCopy { .. }))),
                    "{name}: onto its alias: {answer:?}"
                );
            });
            assert_eq!(error, None, "{name}");
            let after = counters.metrics();
            assert_eq!(
                after.blit_barriers - metrics.blit_barriers,
                0,
                "{name}: barriers of a refused copy onto an alias"
            );
            let [plain, other] = [(); 2].map(|()| made(name, &device, &d).expect("a texture"));
            for (case, from, to, barriers) in [
                ("two textures of a heap apart", &first, &apart, 8),
                ("a heap's texture and one of none", &first, &plain, 8),
                ("a texture of no heap and a heap's", &plain, &apart, 8),
                ("two textures of no heap", &plain, &other, 2),
            ] {
                let copy = Copy {
                    case,
                    from,
                    to,
                    call: &|encoder| encoder.copy_from_texture_to_texture(from, to),
                    lands: &Some,
                };
                assert!(device.core().heap_ids.any_linked(), "{name}: {case}");
                assert_eq!(
                    copy.check(name, &device, &queue),
                    barriers,
                    "{name}: {case}: its barriers"
                );
            }
        });
    }
}
