//! A texture's contents saved and restored ([`Texture::contents_info`],
//! [`Texture::export_contents`], [`Texture::import_contents`]), under a device cfg, on every device
//! of the cfg's kind. Metal has no counterpart to compare with: what holds is that the bytes come
//! back bit for bit, that they are the texels Metal's own copies move, and what each refusal names.

#![cfg(any(m2v_gpu, m2v_cpu_icd))]

use crate::tests::command::on_device::each_device;
use crate::tests::labels::Label;
use crate::tests::skips::skipped;
use crate::{
    BlitOption, Buffer, BufferLayout, Device, DispatchType, Error, HeapRange, IndexClass, Limit,
    LoadAction, MemoryClass, PixelFormat, Refusal, Region, RenderPassDescriptor, StorageMode,
    StoreAction, Texture, TextureContentsCause, TextureContentsDiffers, TextureContentsInfo,
    TextureDescriptor, TexturePlace, TextureType, TextureUsage,
};
use metal2vulkan::metal::format::is_depth_stencil;
use std::collections::BTreeMap;
use std::time::Duration;

/// How long the device may take to run what a test committed.
const PATIENCE: Duration = Duration::from_secs(60);

/// The longest piece the runtime's docs state.
const PIECE: u64 = 4 << 20;

/// `len` bytes of `seed` that repeat nowhere a copy could hide a misplaced run.
fn noise(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let words = len.div_ceil(8);
    let mut bytes: Vec<u8> = (0..words)
        .flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes()
        })
        .collect();
    bytes.truncate(len);
    bytes
}

fn info(what: &str, texture: &Texture) -> TextureContentsInfo {
    (texture.contents_info())
        .unwrap_or_else(|error| panic!("{what}: {error}"))
        .unwrap_or_else(|| panic!("{what}: nothing to save"))
}

/// Every piece of `texture`, each in bytes of its own, checked against its info.
pub(super) fn save(what: &str, texture: &Texture) -> (TextureContentsInfo, Vec<Vec<u8>>) {
    let info = info(what, texture);
    let mut into = vec![0xa5; info.largest_piece as usize];
    let pieces: Vec<Vec<u8>> = (0..info.pieces)
        .map(|piece| {
            let len = (texture.export_contents(piece, &mut into))
                .unwrap_or_else(|error| panic!("{what}: piece {piece}: {error}"));
            into[..len as usize].to_vec()
        })
        .collect();
    let len: usize = pieces.iter().map(Vec::len).sum();
    let largest = pieces.iter().map(Vec::len).max().unwrap_or(0);
    assert_eq!(
        (len as u64, largest as u64),
        (info.len, info.largest_piece),
        "{what}: the info's lengths"
    );
    assert!(info.largest_piece <= PIECE, "{what}: {info:?}");
    (info, pieces)
}

/// Gives `texture` the `pieces`, the last first: any order serves.
pub(super) fn restore(
    what: &str,
    texture: &Texture,
    info: &TextureContentsInfo,
    pieces: &[Vec<u8>],
) {
    for (piece, bytes) in pieces.iter().enumerate().rev() {
        (texture.import_contents(info, piece as u32, bytes.as_slice().into()))
            .unwrap_or_else(|error| panic!("{what}: piece {piece}: {error}"));
    }
}

/// `bytes`, words of a depth, as ones Vulkan's copy into a depth takes: a `float` within [0, 1]
/// and no denormal, or a 24-bit code.
fn depths(format: PixelFormat, bytes: &mut [u8]) {
    for word in bytes.as_chunks_mut::<4>().0 {
        let code = u32::from_le_bytes(*word);
        *word = match format {
            PixelFormat::Depth24UnormStencil8 => (code & 0xff_ffff).to_le_bytes(),
            _ => (code as f32 / u32::MAX as f32).to_le_bytes(),
        };
    }
}

/// The depths' words in the contents of a texture of `d`, each run's start and length, of a small
/// texture whose pieces follow one another with no cut inside a level: of each level and slice the
/// depths, then the stencils.
fn depth_runs(d: &TextureDescriptor) -> Vec<(usize, usize)> {
    let stencils = match d.pixel_format {
        PixelFormat::Depth32Float => 0,
        PixelFormat::Depth24UnormStencil8 | PixelFormat::Depth32FloatStencil8 => 1,
        _ => return Vec::new(),
    };
    let slices = match d.texture_type {
        TextureType::Cube | TextureType::CubeArray => d.array_length * 6,
        _ => d.array_length,
    };
    let mut at = 0;
    (0..d.mipmap_level_count)
        .flat_map(|level| (0..slices).map(move |_| level))
        .map(|level| {
            let texels: u32 = [d.width, d.height, d.depth]
                .map(|axis| (axis >> level).max(1))
                .into_iter()
                .product();
            let texels = (texels * d.sample_count) as usize;
            let run = (at, 4 * texels);
            at += (4 + stencils) * texels;
            run
        })
        .collect()
}

/// The bytes of `pieces` of a texture of `d`, the bits a 24-bit depth's word has past the depth's
/// cleared: Vulkan leaves them undefined in the word a copy gives.
fn defined(d: &TextureDescriptor, pieces: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes = pieces.concat();
    if d.pixel_format == PixelFormat::Depth24UnormStencil8 {
        for (at, len) in depth_runs(d) {
            depths(d.pixel_format, &mut bytes[at..at + len]);
        }
    }
    bytes
}

/// Contents for a texture of `d` in pieces of `lens`: noise, of depths where they are.
pub(super) fn made(d: &TextureDescriptor, lens: &[usize]) -> Vec<Vec<u8>> {
    let mut bytes = noise(u64::from(d.pixel_format.as_raw()), lens.iter().sum());
    for (at, len) in depth_runs(d) {
        depths(d.pixel_format, &mut bytes[at..at + len]);
    }
    cut(&bytes, lens)
}

/// `bytes`, texels of `format`, with every code of one value as one code: of a signed normalized
/// channel -1's two, of a float channel every NaN, of a shared exponent the word with the largest
/// mantissa it can take. A device's copy may read a texel as its values
/// and write them again (`Texture::export_contents` says which does).
fn values(format: PixelFormat, bytes: &[u8]) -> Vec<u8> {
    use PixelFormat as P;
    let mut bytes = bytes.to_vec();
    match format {
        P::R8Snorm | P::RG8Snorm | P::RGBA8Snorm => {
            for byte in bytes.iter_mut().filter(|byte| **byte == 0x80) {
                *byte = 0x81;
            }
        }
        P::R16Snorm | P::RG16Snorm | P::RGBA16Snorm => {
            for half in bytes.as_chunks_mut::<2>().0 {
                if *half == [0, 0x80] {
                    *half = [1, 0x80];
                }
            }
        }
        P::R16Float | P::RG16Float | P::RGBA16Float => {
            for half in bytes.as_chunks_mut::<2>().0 {
                if u16::from_le_bytes(*half) & 0x7fff > 0x7c00 {
                    *half = 0x7e00_u16.to_le_bytes();
                }
            }
        }
        P::R32Float | P::RG32Float | P::RGBA32Float => {
            for word in bytes.as_chunks_mut::<4>().0 {
                if f32::from_le_bytes(*word).is_nan() {
                    *word = f32::NAN.to_le_bytes();
                }
            }
        }
        P::RG11B10Float => {
            for word in bytes.as_chunks_mut::<4>().0 {
                let mut texel = u32::from_le_bytes(*word);
                for (at, mantissa) in [(0, 6), (11, 6), (22, 5)] {
                    let channel = texel >> at & ((1 << (mantissa + 5)) - 1);
                    if channel > 31 << mantissa {
                        texel |= ((1 << mantissa) - 1) << at;
                    }
                }
                *word = texel.to_le_bytes();
            }
        }
        P::RGB9E5Float => {
            for word in bytes.as_chunks_mut::<4>().0 {
                let texel = u32::from_le_bytes(*word);
                let (mut exponent, mut mantissas) = (texel >> 27, texel & 0x7ff_ffff);
                let full = 1 << 8 | 1 << 17 | 1 << 26;
                while exponent > 0 && mantissas & full == 0 {
                    (exponent, mantissas) = (exponent - 1, mantissas << 1);
                }
                *word = (exponent << 27 | mantissas).to_le_bytes();
            }
        }
        _ => {}
    }
    bytes
}

fn cut(bytes: &[u8], lens: &[usize]) -> Vec<Vec<u8>> {
    let mut rest = bytes;
    (lens.iter())
        .map(|&len| {
            let (piece, after) = rest.split_at(len);
            rest = after;
            piece.to_vec()
        })
        .collect()
}

/// A Private texture's descriptor of each type `format` takes, with levels and slices where the
/// type has them, small: a depth or stencil format takes no 1D or 3D type.
fn shapes(format: PixelFormat) -> Vec<TextureDescriptor> {
    let of = |ty, width, height| {
        let mut d = TextureDescriptor::new(ty, format, width, height);
        d.storage_mode = StorageMode::Private;
        d
    };
    let (levels, slices) = (4, 3);
    let mut array = of(TextureType::Type2DArray, 24, 20);
    (array.mipmap_level_count, array.array_length) = (levels, slices);
    let mut cube = of(TextureType::Cube, 16, 16);
    cube.mipmap_level_count = levels;
    let mut cubes = of(TextureType::CubeArray, 8, 8);
    cubes.array_length = 2;
    let mut volume = of(TextureType::Type3D, 12, 8);
    (volume.depth, volume.mipmap_level_count) = (5, 3);
    let mut lines = of(TextureType::Type1DArray, 37, 1);
    lines.array_length = 4;
    let mut shapes = vec![of(TextureType::Type2D, 22, 12), array, cube, cubes];
    if !is_depth_stencil(format) {
        shapes.extend([volume, of(TextureType::Type1D, 41, 1), lines]);
    }
    shapes
}

/// The usages a texture of each is asked in: what decides its home layout, its formats and its
/// second plane.
const USAGES: [TextureUsage; 3] = [
    TextureUsage::SHADER_READ,
    TextureUsage::RENDER_TARGET,
    TextureUsage::empty(),
];

/// Every pixel format, in each usage, type and sample count the device makes it: contents given to
/// a texture come back from it bit for bit, and given to a second one made alike too, but for what
/// is counted and printed: the bytes that come back as another code of the same value
/// ([`values`]), and a multisample 24-bit depth's codes that come back as the next
/// (`Texture::SAMPLE_DEPTH_COPY_NOTE`). Of a 24-bit depth's word the 24 bits are compared, the rest
/// being the device's copy's.
#[test]
fn every_device_restores_the_contents_of_every_format() {
    each_device(Label::TextureContentsFormats, |name, _, device| {
        let (mut ran, mut samples, mut refused) = (0, 0, Vec::new());
        let (mut codes, mut moved) = (0, 0);
        // The bytes that came back as another code of the value given, by format, and the first
        // that did not of each shape.
        let (mut recoded, mut wrong) = (BTreeMap::new(), BTreeMap::new());
        for &format in PixelFormat::ALL {
            let mut asked = shapes(format);
            for sample_count in [2, 4, 8, 16] {
                let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, format, 13, 9);
                (d.storage_mode, d.sample_count) = (StorageMode::Private, sample_count);
                asked.push(d);
                (d.texture_type, d.array_length) = (TextureType::Type2DMultisampleArray, 2);
                asked.push(d);
            }
            for (d, usage) in (asked.iter()).flat_map(|d| USAGES.map(|usage| (d, usage))) {
                let d = TextureDescriptor { usage, ..*d };
                let Ok(texture) = device.new_texture_for_views(&d) else {
                    continue;
                };
                let what = format!(
                    "{name}: {format:?} {:?} of {} samples, usage {usage:?}",
                    d.texture_type, d.sample_count
                );
                let info = match texture.contents_info() {
                    Ok(info) => info.unwrap_or_else(|| panic!("{what}: nothing to save")),
                    Err(Error::Limit(Limit::TextureContentsSamples { counts, .. })) => {
                        assert_eq!(counts & d.sample_count, 0, "{what}: refused");
                        refused.push(format!("{format:?} at {}", d.sample_count));
                        continue;
                    }
                    Err(error) => panic!("{what}: {error}"),
                };
                // A new texture reads zero, whose pieces have the lengths.
                let (_, zeros) = save(&what, &texture);
                assert!(
                    defined(&d, &zeros).iter().all(|&byte| byte == 0),
                    "{what}: a new texture's contents"
                );
                let lens: Vec<usize> = zeros.iter().map(Vec::len).collect();
                let want = made(&d, &lens);
                restore(&what, &texture, &info, &want);
                let other = device.new_texture_for_views(&d).expect("made once already");
                restore(&what, &other, &info, &want);
                for (which, texture) in [("the texture", &texture), ("one made alike", &other)] {
                    let (again, got) = save(&what, texture);
                    assert_eq!(again, info, "{what}: {which}");
                    let mut bytes = defined(&d, &got);
                    for (at, len) in depth_runs(&d) {
                        if format == PixelFormat::Depth24UnormStencil8 && d.sample_count > 1 {
                            let given = want.concat();
                            let words = bytes[at..at + len].as_chunks_mut::<4>().0;
                            for (word, given) in words.iter_mut().zip(given[at..].as_chunks().0) {
                                codes += 1;
                                if u32::from_le_bytes(*word) == u32::from_le_bytes(*given) + 1 {
                                    (*word, moved) = (*given, moved + 1);
                                }
                            }
                        }
                    }
                    let given = want.concat();
                    let differ = bytes.iter().zip(&given).filter(|(a, b)| a != b).count();
                    if differ > 0 {
                        *recoded.entry(format!("{format:?}")).or_insert(0) += differ;
                    }
                    let [want, got] = [&given, &bytes].map(|b| cut(&values(format, b), &lens));
                    if let Some(first) = first_difference(&want, &got) {
                        let shape = format!("{format:?} {:?} x{}", d.texture_type, d.sample_count);
                        wrong
                            .entry(shape)
                            .or_insert(format!("{usage:?}: {which}: {first}"));
                    }
                }
                ran += 1;
                samples += u32::from(d.sample_count > 1);
            }
        }
        refused.sort();
        refused.dedup();
        assert!(ran > 0, "{name}: no format ran");
        assert!(wrong.is_empty(), "{name}: {wrong:#?}");
        println!("M2V-CONTENTS {name}: bytes of another code of one value: {recoded:?}");
        println!(
            "M2V-CONTENTS {name}: {ran} textures restored, {samples} of them \
             multisample, {moved} of {codes} of their 24-bit depths one code higher; of no image \
             to pass through: {}",
            refused.join(", ")
        );
    });
}

/// Every sample of a new multisample colour texture reads zero where another texture's samples lay:
/// of an sRGB format and its plain one, a render target at home in the attachment layout or the
/// general one, a target shaders read, and one of every usage.
#[test]
fn every_device_zeroes_every_sample_of_a_new_colour_texture() {
    each_device(Label::TextureContentsZeroed, |name, _, device| {
        // The memory a dropped texture gives back is what the next one takes.
        let _clock = device.core().pool.hold_idle_clock();
        let (mut ran, mut wrong) = (0, Vec::new());
        for format in [
            PixelFormat::RGBA8Unorm,
            PixelFormat::RGBA8UnormSRGB,
            PixelFormat::BGRA8UnormSRGB,
            PixelFormat::RGBA16Float,
        ] {
            for (sample_count, usage) in [2, 4, 8, 16].into_iter().flat_map(|n| {
                [
                    TextureUsage::RENDER_TARGET,
                    TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
                    TextureUsage::empty(),
                ]
                .map(|usage| (n, usage))
            }) {
                let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, format, 96, 64);
                (d.storage_mode, d.sample_count) = (StorageMode::Private, sample_count);
                d.usage = usage;
                let Ok(dirty) = device.new_texture_for_views(&d) else {
                    continue;
                };
                let what = format!("{name}: {format:?} of {sample_count} samples, usage {usage:?}");
                let info = match dirty.contents_info() {
                    Ok(info) => info.unwrap_or_else(|| panic!("{what}: nothing to save")),
                    Err(Error::Limit(Limit::TextureContentsSamples { .. })) => continue,
                    Err(error) => panic!("{what}: {error}"),
                };
                let lens: Vec<usize> = save(&what, &dirty).1.iter().map(Vec::len).collect();
                restore(&what, &dirty, &info, &made(&d, &lens));
                drop(dirty);
                idle(&what, &device);
                let texture = device.new_texture_for_views(&d).expect("made once already");
                let got = save(&what, &texture).1.concat();
                let texel = got.len() / (96 * 64);
                let sample = texel / sample_count as usize;
                let samples: Vec<usize> = (0..sample_count as usize)
                    .filter(|n| {
                        (got.chunks(texel))
                            .any(|t| t[n * sample..][..sample].iter().any(|b| *b != 0))
                    })
                    .collect();
                if !samples.is_empty() {
                    wrong.push(format!("{what}: samples {samples:?} not zero"));
                }
                ran += 1;
            }
        }
        println!("M2V-CONTENTS {name}: {ran} new multisample colour textures, zero but {wrong:?}");
        assert!(ran > 0, "{name}: nothing ran");
        assert!(wrong.is_empty(), "{wrong:#?}");
    });
}

/// `answer` is the refusal of multisample `texture`'s contents with no counts.
fn refused_with_no_counts<T: std::fmt::Debug>(
    what: &str,
    texture: &Texture,
    answer: Result<T, Error>,
) {
    let samples = texture.descriptor().sample_count;
    assert!(
        matches!(
            answer,
            Err(Error::Limit(Limit::TextureContentsSamples { sample_count, counts: 0 }))
                if sample_count == samples
        ),
        "{what}: {answer:?}"
    );
}

/// Whether the driver-bug row of multisample stencil copies applies to `device`, whose answer for
/// the contents of multisample `texture`, one with a stencil, is then the refusal with no counts.
pub(crate) fn refused_by_the_row(device: &Device, what: &str, texture: &Texture) -> bool {
    let core = device.core();
    let row = core.has_bug(crate::floor::DriverBug::MultisampleStencilCopy);
    if row {
        refused_with_no_counts(what, texture, texture.contents_info());
        skipped(
            what,
            "refused by the driver-bug row of multisample stencil copies",
        );
    }
    row
}

/// Where the driver-bug row of multisample stencil copies applies, by a stand-in for the driver's
/// on any device, the contents of a multisample texture with a stencil are refused, before a save
/// and at an export and an import alike, and nothing else's are: a depth's and a colour's of the
/// same samples, and a stencil's of one sample.
#[test]
fn every_device_refuses_a_multisample_stencil_s_contents_under_the_driver_bug_row() {
    each_device(Label::TextureContentsRow, |name, _, device| {
        let of = |format, sample_count| {
            let ty = match sample_count {
                1 => TextureType::Type2D,
                _ => TextureType::Type2DMultisample,
            };
            let mut d = TextureDescriptor::new(ty, format, 16, 8);
            (d.storage_mode, d.sample_count) = (StorageMode::Private, sample_count);
            d.usage = TextureUsage::RENDER_TARGET;
            (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{name}: {format:?} x{sample_count}: {error}"))
        };
        let stencils = [PixelFormat::Stencil8, PixelFormat::Depth32FloatStencil8];
        let stencils = stencils.map(|format| of(format, 4));
        // What a save of each is elsewhere, for the import under the row.
        let infos = stencils.each_ref().map(|texture| texture.contents_info());
        crate::device::lock(&device.core().stands.driver_bugs)
            .push(crate::floor::DriverBug::MultisampleStencilCopy);
        for (texture, info) in stencils.iter().zip(infos) {
            let what = format!("{name}: {:?}", texture.descriptor().pixel_format);
            assert!(refused_by_the_row(&device, &what, texture));
            let mut into = vec![0; 1 << 16];
            refused_with_no_counts(&what, texture, texture.export_contents(0, &mut into));
            if let Ok(info) = info {
                let info = info.unwrap_or_else(|| panic!("{what}: nothing to save"));
                let bytes = &into[..info.largest_piece as usize];
                let import = texture.import_contents(&info, 0, bytes.into());
                refused_with_no_counts(&what, texture, import);
            }
        }
        for (format, sample_count) in [
            (PixelFormat::Depth32Float, 4),
            (PixelFormat::RGBA8Unorm, 4),
            (PixelFormat::Stencil8, 1),
        ] {
            let what = format!("{name}: {format:?} of {sample_count} samples");
            let (_, pieces) = save(&what, &of(format, sample_count));
            assert!(pieces.concat().iter().all(|&byte| byte == 0), "{what}");
        }
    });
}

/// The first byte that differs, by its piece, with the words around it.
fn first_difference(want: &[Vec<u8>], got: &[Vec<u8>]) -> Option<String> {
    let (piece, (want, got)) = (want.iter().zip(got).enumerate()).find(|(_, (a, b))| a != b)?;
    let differ = want.iter().zip(got).filter(|(a, b)| a != b).count();
    let at = want.iter().zip(got).position(|(a, b)| a != b)?;
    let from = at / 16 * 16;
    let end = (from + 16).min(want.len());
    Some(format!(
        "piece {piece}, byte {at} of {}: {differ} differ; {:02x?} is {:02x?}",
        want.len(),
        &want[from..end],
        got.get(from..end)
    ))
}

fn idle(what: &str, device: &Device) {
    let idle = (device.wait_idle(PATIENCE)).unwrap_or_else(|error| panic!("{what}: {error}"));
    assert!(idle, "{what}: not idle");
}

/// The bytes a level of `d` has, by its format's block: a row's, the rows, the images.
fn level(d: &TextureDescriptor, block: [u32; 2], bytes: u32, level: u32) -> ([u32; 3], u64, u64) {
    let size = [d.width, d.height, d.depth].map(|axis| (axis >> level).max(1));
    let row = u64::from(size[0].div_ceil(block[0]) * bytes);
    (size, row, row * u64::from(size[1].div_ceil(block[1])))
}

/// The contents are the texels Metal's own copies move: a Shared or Managed texture filled level
/// by level by `replace_region` saves those bytes in that order, bits that a conversion would
/// change among them (NaNs of every kind, signed zeros, sRGB codes); a second one restored from
/// them answers them to `get_bytes`; and no upload made before the restore writes over it.
#[test]
fn every_device_saves_the_bytes_replace_region_gave_and_restores_them_for_get_bytes() {
    each_device(Label::TextureContentsBytes, |name, _, device| {
        let formats = [
            (PixelFormat::RGBA8Unorm, [1, 1], 4),
            (PixelFormat::RGBA8UnormSRGB, [1, 1], 4),
            (PixelFormat::R32Float, [1, 1], 4),
            (PixelFormat::RGBA16Float, [1, 1], 8),
            (PixelFormat::RGBA32Float, [1, 1], 16),
            (PixelFormat::R8Snorm, [1, 1], 1),
            (PixelFormat::BC1RGBA, [4, 4], 8),
            (PixelFormat::Depth32Float, [1, 1], 4),
        ];
        let mut ran = Vec::new();
        for (format, block, bytes) in formats {
            let depth = format == PixelFormat::Depth32Float;
            for (d, storage) in (shapes(format).into_iter())
                .flat_map(|d| [StorageMode::Shared, StorageMode::Managed].map(|mode| (d, mode)))
            {
                let d = TextureDescriptor {
                    storage_mode: storage,
                    usage: TextureUsage::SHADER_READ,
                    ..d
                };
                let Ok(texture) = device.new_texture_for_views(&d) else {
                    continue;
                };
                let what = format!("{name}: {format:?} {:?} {storage:?}", d.texture_type);
                let slices = match d.texture_type {
                    TextureType::Cube | TextureType::CubeArray => d.array_length * 6,
                    _ => d.array_length,
                };
                let mut written = Vec::new();
                let places: Vec<(u32, u32)> = (0..d.mipmap_level_count)
                    .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
                    .collect();
                for &(at, slice) in &places {
                    let (size, row, image) = level(&d, block, bytes, at);
                    let len = (image * u64::from(size[2])) as usize;
                    let mut texels = noise(u64::from(at * 97 + slice + 5), len);
                    let special = [0x7fc0_0001_u32, 0xffa0_0000, 0x8000_0000, 0x0000_0001];
                    match depth {
                        true => depths(format, &mut texels),
                        false => {
                            for (to, word) in texels.as_chunks_mut::<4>().0.iter_mut().zip(special)
                            {
                                *to = word.to_le_bytes();
                            }
                        }
                    }
                    let region = Region {
                        origin: [0; 3],
                        size,
                    };
                    (texture.replace_region(region, at, slice, (&texels[..]).into(), row, image))
                        .unwrap_or_else(|error| panic!("{what}: level {at}: {error}"));
                    written.extend_from_slice(&texels);
                }
                // The uploads above are not submitted: the save waits for them.
                let (info, pieces) = save(&what, &texture);
                let saved = pieces.concat();
                assert!(saved == written, "{what}: not the bytes given");
                let other = device.new_texture_for_views(&d).expect("made once already");
                // An older upload into the one restored, still owed as the restore comes.
                let ([width, height, deep], row, image) = level(&d, block, bytes, 0);
                let stale = vec![0; (image * u64::from(deep)) as usize];
                let region = Region {
                    origin: [0; 3],
                    size: [width, height, deep],
                };
                (other.replace_region(region, 0, 0, (&stale[..]).into(), row, image))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                restore(&what, &other, &info, &pieces);
                // A commit after it takes what was owed, had anything been.
                let queue = device.new_command_queue(1).expect("a queue");
                let empty = queue.command_buffer().expect("a command buffer");
                empty.commit().expect("a commit");
                idle(&what, &device);
                let mut read = Vec::new();
                for &(at, slice) in &places {
                    let (size, row, image) = level(&d, block, bytes, at);
                    let mut texels = vec![0; (image * u64::from(size[2])) as usize];
                    let region = Region {
                        origin: [0; 3],
                        size,
                    };
                    (other.get_bytes(&mut texels, row, image, region, at, slice))
                        .unwrap_or_else(|error| panic!("{what}: level {at}: {error}"));
                    read.extend_from_slice(&texels);
                }
                assert!(read == written, "{what}: get_bytes of the one restored");
                ran.push(format!("{format:?} {:?}", d.texture_type));
            }
        }
        ran.dedup();
        assert!(!ran.is_empty(), "{name}: nothing ran");
        println!(
            "M2V-CONTENTS {name}: Metal's own copies agree: {}",
            ran.join(", ")
        );
    });
}

/// A multisample stencil's and 16-bit depth's contents are what a blit copies out of the samples
/// in Metal's layout, whichever of the two wrote them, on a texture the runtime's own work
/// reaches with no usage of the texture's.
#[test]
fn every_device_saves_the_samples_a_blit_copies() {
    each_device(Label::TextureContentsSamples, |name, _, device| {
        (device.grant_indices(IndexClass::Texture, 4096, 2))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        const SIDE: u32 = 64;
        const SAMPLES: u32 = 4;
        let rows = [
            (
                PixelFormat::Stencil8,
                1,
                BlitOption::StencilFromDepthStencil,
            ),
            (
                PixelFormat::Depth16Unorm,
                2,
                BlitOption::DepthFromDepthStencil,
            ),
        ];
        for (index, (format, unit, option)) in (4096..).zip(rows) {
            let what = format!("{name}: {format:?}");
            let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
            d.sample_count = SAMPLES;
            d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Private;
            let texture = (device.new_texture(&d, Some(index)))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let len = u64::from(SIDE * SIDE * SAMPLES * unit);
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let buffer = (device.new_buffer(block.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(SIDE * SAMPLES * unit),
                bytes_per_image: len,
            };
            // 4 samples a texel in rows of 64: every code of 16 bits once in the 32 KiB of a
            // depth's words, and noise.
            let given = noise(u64::from(unit), len as usize);
            if format == PixelFormat::Stencil8 && refused_by_the_row(&device, &what, &texture) {
                continue;
            }
            let info = info(&what, &texture);
            assert_eq!((info.len, info.pieces), (len, 1), "{what}: {info:?}");
            restore(&what, &texture, &info, std::slice::from_ref(&given));
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let at = TexturePlace::default();
            let size = [SIDE, SIDE, 1];
            (blit.copy_from_texture_to_buffer_with_options(
                &texture, at, size, &buffer, layout, option,
            ))
            .unwrap_or_else(|error| panic!("{what}: {error}"));
            blit.end_encoding();
            command_buffer.commit().expect("a commit");
            idle(&what, &device);
            assert!(bytes_of(&buffer) == given, "{what}: the blit out of it");
            assert!(save(&what, &texture).1 == [given], "{what}: saved again");
        }
    });
}

fn bytes_of(buffer: &Buffer) -> Vec<u8> {
    let contents = buffer.contents().expect("a Shared buffer");
    // SAFETY: the buffer is alive, `length` bytes long, and no GPU work uses it.
    unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }.to_vec()
}

/// A colour's samples, one value a sample by their order, survive: contents whose texel names its
/// own place and sample come back, so no sample stands for another. The save and the restore are
/// of modules that share no code but the unit's place, which the blit's rows pin in Metal's
/// layout (`every_device_saves_the_samples_a_blit_copies`).
///
/// A large texture goes in bounded pieces, in any order, and the staging the device holds stays
/// within its regions, however long the save.
#[test]
fn every_device_saves_a_large_texture_in_bounded_pieces() {
    each_device(Label::TextureContentsLarge, |name, _, device| {
        let mut plain =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA16Float, 2048, 2047);
        plain.storage_mode = StorageMode::Private;
        let mut samples = plain;
        samples.texture_type = TextureType::Type2DMultisample;
        (samples.sample_count, samples.width) = (4, 1024);
        samples.usage = TextureUsage::RENDER_TARGET;
        for d in [plain, samples] {
            let what = format!("{name}: {:?}", d.texture_type);
            let texture = (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let len = u64::from(d.width * d.height * d.sample_count) * 8;
            let of = info(&what, &texture);
            assert!(
                of.len == len && u64::from(of.pieces) >= len.div_ceil(PIECE),
                "{what}: {of:?} of {len} bytes"
            );
            let lens: Vec<usize> = save(&what, &texture).1.iter().map(Vec::len).collect();
            let want = made(&d, &lens);
            let before = device.counters().metrics();
            restore(&what, &texture, &of, &want);
            let got = save(&what, &texture).1;
            let after = device.counters().metrics();
            let [want, got] = [want, got].map(|pieces| {
                (pieces.iter())
                    .map(|piece| values(d.pixel_format, piece))
                    .collect::<Vec<_>>()
            });
            assert_eq!(first_difference(&want, &got), None, "{what}");
            assert_eq!(
                after.bytes_copied - before.bytes_copied,
                2 * len,
                "{what}: the bytes the CPU moved"
            );
            assert_eq!(
                after.sample_copies - before.sample_copies,
                2 * u64::from(of.pieces) * u64::from(d.sample_count > 1),
                "{what}: the pieces of samples"
            );
            // One call at a time holds one span. A region is made while the completion thread has not
            // yet seen the calls before complete, up to the device's four.
            let held = device.counters().gauges().staging_bytes;
            assert!(held <= 64 << 20, "{what}: the staging held {held} bytes");
        }
    });
}

/// What each call refuses, and what the answer `None` is for.
#[test]
fn every_device_names_why_a_texture_has_no_contents_to_save() {
    each_device(Label::TextureContentsRefusals, |name, _, device| {
        (device.grant_indices(IndexClass::Texture, 4096, 8))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 16, 16);
        d.storage_mode = StorageMode::Private;
        d.usage = TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW;
        let texture = device.new_texture(&d, Some(4096)).expect("a texture");
        let of = info(name, &texture);
        let mut into = vec![0; of.len as usize];
        let refused = |result: Result<(), Error>, want: Refusal| match result {
            Err(Error::Refused(refusal)) => assert_eq!(refusal, want, "{name}"),
            other => panic!("{name}: {other:?}, not {want:?}"),
        };
        let none = |cause| Refusal::NoTextureContents { cause };

        // A view, and a texture over a buffer: another's.
        let view = texture
            .new_texture_view(
                PixelFormat::RGBA8Uint,
                TextureType::Type2D,
                0..1,
                0..1,
                Some(4097),
            )
            .expect("a view");
        refused(
            view.contents_info().map(drop),
            none(TextureContentsCause::View),
        );
        refused(
            view.export_contents(0, &mut into).map(drop),
            none(TextureContentsCause::View),
        );
        refused(
            view.import_contents(&of, 0, (&into[..]).into()),
            none(TextureContentsCause::View),
        );
        let pitch = (device.minimum_linear_texture_alignment(d.pixel_format))
            .expect("an alignment")
            .max(64);
        let block = device
            .take_block(MemoryClass::Shared, 65536)
            .expect("a block");
        let buffer = device
            .new_buffer(block.id, 0, 65536, None)
            .expect("a buffer");
        let shared = TextureDescriptor {
            storage_mode: StorageMode::Shared,
            usage: TextureUsage::SHADER_READ,
            ..d
        };
        let over = (buffer.new_texture(&shared, Some(4098), 0, pitch)).expect("over a buffer");
        refused(
            over.contents_info().map(drop),
            none(TextureContentsCause::OverBuffer),
        );

        // Memoryless holds nothing, and takes nothing.
        let mut memoryless = d;
        memoryless.storage_mode = StorageMode::Memoryless;
        memoryless.usage = TextureUsage::RENDER_TARGET;
        let memoryless = device
            .new_texture(&memoryless, Some(4099))
            .expect("a texture");
        assert_eq!(memoryless.contents_info().ok(), Some(None), "{name}");
        refused(
            memoryless.export_contents(0, &mut into).map(drop),
            Refusal::TextureContentsPiece {
                piece: 0,
                len: of.len,
                needs: None,
            },
        );
        refused(
            memoryless.import_contents(&of, 0, (&into[..]).into()),
            none(TextureContentsCause::Memoryless),
        );

        // The pieces and their bytes.
        let piece = |piece, len, needs| Refusal::TextureContentsPiece { piece, len, needs };
        refused(
            texture.export_contents(1, &mut into).map(drop),
            piece(1, of.len, None),
        );
        let short = of.len - 1;
        refused(
            (texture.export_contents(0, &mut into[1..])).map(drop),
            piece(0, short, Some(of.len)),
        );
        refused(
            texture.import_contents(&of, 0, (&into[1..]).into()),
            piece(0, short, Some(of.len)),
        );

        // Contents of a texture made otherwise.
        use TextureContentsDiffers as Differs;
        let made = |change: &dyn Fn(&mut TextureDescriptor)| {
            let mut d = d;
            change(&mut d);
            let texture = (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"));
            info(name, &texture)
        };
        let rows: [(Differs, TextureContentsInfo); 6] = [
            (
                Differs::PixelFormat,
                made(&|d| d.pixel_format = PixelFormat::BGRA8Unorm),
            ),
            (
                Differs::TextureType,
                made(&|d| d.texture_type = TextureType::Type2DArray),
            ),
            (Differs::Size, made(&|d| d.height = 8)),
            (Differs::Levels, made(&|d| d.mipmap_level_count = 2)),
            (Differs::Form, {
                let mut other = of;
                other.form[0] ^= 0x80;
                other
            }),
            (Differs::Held, {
                let mut other = of;
                other.form[36] ^= 1;
                other
            }),
        ];
        for (differs, info) in rows {
            refused(
                texture.import_contents(&info, 0, (&into[..]).into()),
                Refusal::TextureContentsDiffer { differs },
            );
        }
        // Its usage and its storage mode are its own.
        let other = TextureDescriptor {
            storage_mode: StorageMode::Managed,
            usage: TextureUsage::SHADER_READ,
            ..d
        };
        let other = device.new_texture_for_views(&other).expect("a texture");
        (other.import_contents(&of, 0, (&into[..]).into()))
            .unwrap_or_else(|error| panic!("{name}: {error}"));

        // Work in flight, until it retires.
        let queue = device.new_command_queue(2).expect("a queue");
        let release = device.new_shared_event().expect("an event");
        let held = queue.command_buffer().expect("a command buffer");
        (held.encode_wait_for_event(release.as_event(), 1)).expect("a wait");
        held.commit().expect("a commit");
        let flying = Refusal::ContentsInFlight { command_buffers: 1 };
        assert!(!device.wait_idle(Duration::from_millis(50)).expect("a wait"));
        refused(texture.export_contents(0, &mut into).map(drop), flying);
        refused(texture.import_contents(&of, 0, (&into[..]).into()), flying);
        assert_eq!(info(name, &texture), of, "{name}: asked in flight");
        release.set_signaled_value(1);
        idle(name, &device);
        (texture.export_contents(0, &mut into)).unwrap_or_else(|error| panic!("{name}: {error}"));
    });
}

/// A tiled texture ([`Buffer::new_tiled_texture`]) owes a fill from its making and from each
/// announcement: nothing to save, and the one made again in its place reads its buffer with no
/// call. Once a use took the fill its texels are its own: they are saved, and a restore leaves no
/// fill owed over them.
#[test]
fn every_device_saves_a_tiled_texture_only_once_it_is_filled() {
    each_device(Label::TextureContentsTiled, |name, _, device| {
        (device.grant_indices(IndexClass::Texture, 4096, 2))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 16, 16);
        d.usage = TextureUsage::SHADER_READ;
        let pitch = (device.minimum_linear_texture_alignment(d.pixel_format))
            .expect("an alignment")
            .max(64);
        let len = 16 * pitch;
        let block = device
            .take_block(MemoryClass::Shared, 65536)
            .expect("a block");
        let buffer = device.new_buffer(block.id, 0, len, None).expect("a buffer");
        let write = |seed| {
            let bytes = noise(seed, len as usize);
            let to = buffer.contents().expect("host bytes");
            // SAFETY: the buffer holds `len` bytes, and no command reads them meanwhile.
            unsafe {
                to.as_ptr()
                    .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
            };
            let rows = bytes.chunks_exact(pitch as usize);
            rows.flat_map(|row| row[..64].to_vec()).collect::<Vec<u8>>()
        };
        let mut scratch = d;
        scratch.storage_mode = StorageMode::Shared;
        let scratch = device.new_texture_for_views(&scratch).expect("a texture");
        let queue = device.new_command_queue(2).expect("a queue");
        let read = |texture: &Texture| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let at = TexturePlace::default();
            (blit.copy_from_texture(texture, at, [16, 16, 1], &scratch, at)).expect("a copy");
            blit.end_encoding();
            command_buffer.commit().expect("a commit");
            idle(name, &device);
            let mut texels = vec![0; 1024];
            let region = Region {
                origin: [0; 3],
                size: [16, 16, 1],
            };
            (scratch.get_bytes(&mut texels, 64, 1024, region, 0, 0)).expect("bytes");
            texels
        };
        let first = write(1);
        let texture = (buffer.new_tiled_texture(&d, Some(4096), 0, pitch)).expect("a texture");
        assert_eq!(texture.contents_info().ok(), Some(None), "{name}: as made");
        assert!(read(&texture) == first, "{name}: its first use");
        let (info, pieces) = save(name, &texture);
        assert!(pieces.concat() == first, "{name}: its own texels");
        // The buffer moves on, and no use takes it.
        let second = write(2);
        assert!(save(name, &texture).1 == pieces, "{name}: still its own");
        // Made again, it owes the fill; the restore in its place leaves none owed.
        let again = (buffer.new_tiled_texture(&d, Some(4097), 0, pitch)).expect("a texture");
        restore(name, &again, &info, &pieces);
        assert!(read(&again) == first, "{name}: restored, then used");
        texture.did_modify_data().expect("an announcement");
        assert_eq!(
            texture.contents_info().ok(),
            Some(None),
            "{name}: announced"
        );
        assert!(read(&texture) == second, "{name}: filled again");
    });
}

/// Two textures over the same bytes of a heap: the one written last holds its contents, and the
/// other holds nothing to save; restored alone into the two made again, the first reads back.
#[test]
fn every_device_saves_the_last_written_of_two_textures_over_the_same_heap_bytes() {
    each_device(Label::TextureContentsAliased, |name, _, device| {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
        d.storage_mode = StorageMode::Private;
        d.usage = TextureUsage::RENDER_TARGET;
        let fit = (device.heap_texture_size_and_align(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let len = fit.size.next_multiple_of(65536);
        let queue = device.new_command_queue(2).expect("a queue");
        let clear = |texture: &Texture, red: f64| {
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let color = &mut pass.color_attachments[0];
            color.texture = Some(texture.clone());
            (color.load_action, color.store_action) = (LoadAction::Clear, StoreAction::Store);
            color.clear_color.red = red;
            (command_buffer.render_command_encoder(&pass))
                .expect("a pass")
                .end_encoding();
            command_buffer.commit().expect("a commit");
            idle(name, &device);
        };
        let pair = || {
            let block = device
                .take_block(MemoryClass::Private, len)
                .expect("a block");
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len,
            };
            let of = || {
                (device.new_heap_texture_for_views(&d, heap, 0))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            (of(), of(), block)
        };
        let (a, b, _held) = pair();
        assert_eq!(b.contents_info().ok(), Some(None), "{name}: never written");
        clear(&a, 1.0);
        assert_eq!(b.contents_info().ok(), Some(None), "{name}: under another");
        clear(&b, 0.0);
        assert_eq!(a.contents_info().ok(), Some(None), "{name}: written over");
        clear(&a, 1.0);
        assert_eq!(b.contents_info().ok(), Some(None), "{name}: written over");
        let (info, pieces) = save(name, &a);
        let red = |bytes: &[Vec<u8>]| {
            let bytes = bytes.concat();
            bytes.len() == 64 * 64 * 4
                && bytes.as_chunks::<4>().0.iter().all(|texel| texel[0] == 255)
        };
        assert!(red(&pieces), "{name}: the texels saved");
        let (a, b, _again) = pair();
        restore(name, &a, &info, &pieces);
        assert_eq!(b.contents_info().ok(), Some(None), "{name}: restored under");
        assert!(red(&save(name, &a).1), "{name}: restored");
        clear(&b, 0.0);
        assert_eq!(a.contents_info().ok(), Some(None), "{name}: written over");
    });
}

/// The textures of a heap that hold nothing are the same after a restore as before it, so a second
/// save agrees with the first: every resource made again, the block's bytes given back, each
/// texture's contents or its nothing. A buffer written last over a texture keeps its bytes through
/// the restore and through a second one.
///
/// - Two textures over the same bytes, one written after the other: the first holds nothing.
/// - A texture under a buffer written last, the buffer live: it holds nothing.
/// - The same with the buffer released before the save: its bytes are still not the texture's.
/// - Two textures that overlap in part, both written: the first holds nothing.
#[test]
fn every_device_finds_the_same_textures_of_a_heap_empty_after_a_restore() {
    each_device(Label::TextureContentsHeaps, |name, _, device| {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 256, 256);
        d.storage_mode = StorageMode::Private;
        d.usage = TextureUsage::RENDER_TARGET;
        let fit = (device.heap_texture_size_and_align(&d))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let half = (fit.size / 2).next_multiple_of(fit.align.max(65536));
        assert!(half < fit.size, "{name}: {fit:?}");
        let len = (half + fit.size).next_multiple_of(65536);
        let queue = device.new_command_queue(4).expect("a queue");
        let shared = device
            .take_block(MemoryClass::Shared, len)
            .expect("a block");
        let host = device
            .new_buffer(shared.id, 0, len, None)
            .expect("a buffer");
        // The bytes of a block, out to the host or back, as a consumer moves them: a buffer over
        // the block, which is no resource of the heap.
        let bytes = |block: &crate::Block, back: bool| {
            let whole = device.new_buffer(block.id, 0, len, None).expect("a buffer");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let (from, to) = match back {
                true => (&host, &whole),
                false => (&whole, &host),
            };
            blit.copy_from_buffer_to_buffer(from, 0, to, 0, len)
                .expect("a copy");
            blit.end_encoding();
            command_buffer.commit().expect("a commit");
            idle(name, &device);
        };
        // The textures' places, whether a buffer lies over the first, and whether it is released.
        let cases: [(&str, &[u64], bool, bool); 4] = [
            ("two over the same bytes", &[0, 0], false, false),
            ("under a live buffer", &[0], true, false),
            ("under a released buffer", &[0], true, true),
            ("two that overlap in part", &[0, half], false, false),
        ];
        for (case, places, over, released) in cases {
            let what = format!("{name}: {case}");
            let make = |over: bool| {
                let block = device
                    .take_block(MemoryClass::Private, len)
                    .expect("a block");
                let heap = HeapRange {
                    block: block.id,
                    offset: 0,
                    len,
                };
                let textures: Vec<Texture> = (places.iter())
                    .map(|&at| {
                        (device.new_heap_texture_for_views(&d, heap, at))
                            .unwrap_or_else(|error| panic!("{what}: {error}"))
                    })
                    .collect();
                let buffer = over.then(|| {
                    (device.new_heap_buffer(heap, 0, 65536))
                        .unwrap_or_else(|error| panic!("{what}: {error}"))
                });
                (textures, buffer, block)
            };
            let (mut textures, mut buffer, mut block) = make(over);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            for texture in &textures {
                let mut pass = RenderPassDescriptor::default();
                let color = &mut pass.color_attachments[0];
                color.texture = Some(texture.clone());
                (color.load_action, color.store_action) = (LoadAction::Clear, StoreAction::Store);
                color.clear_color.red = 1.0;
                (command_buffer.render_command_encoder(&pass))
                    .expect("a pass")
                    .end_encoding();
            }
            if let Some(buffer) = &buffer {
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                blit.fill_buffer(buffer, 0..65536, 0x5a).expect("a fill");
                blit.end_encoding();
            }
            command_buffer.commit().expect("a commit");
            idle(&what, &device);
            drop(command_buffer);
            if released {
                buffer = None;
            }
            let held = |textures: &[Texture]| -> Vec<bool> {
                (textures.iter())
                    .map(|texture| {
                        (texture.contents_info())
                            .unwrap_or_else(|error| panic!("{what}: {error}"))
                            .is_some()
                    })
                    .collect()
            };
            let first = held(&textures);
            let want: &[bool] = match places.len() {
                1 => &[false],
                _ => &[false, true],
            };
            assert_eq!(first, want, "{what}: before a save");
            for round in ["the first restore", "the second"] {
                let saved: Vec<_> = (textures.iter().zip(&first))
                    .map(|(texture, &some)| some.then(|| save(&what, texture)))
                    .collect();
                bytes(&block, false);
                (textures, buffer, block) = make(buffer.is_some());
                bytes(&block, true);
                for (texture, saved) in textures.iter().zip(&saved) {
                    match saved {
                        Some((info, pieces)) => restore(&what, texture, info, pieces),
                        None => (texture.import_nothing())
                            .unwrap_or_else(|error| panic!("{what}: {error}")),
                    }
                }
                assert_eq!(held(&textures), first, "{what}: after {round}");
                for (texture, saved) in textures.iter().zip(&saved) {
                    if let Some((_, pieces)) = saved {
                        assert!(save(&what, texture).1 == *pieces, "{what}: after {round}");
                    }
                }
                if buffer.is_some() {
                    bytes(&block, false);
                    assert!(
                        bytes_of(&host)[..65536].iter().all(|&byte| byte == 0x5a),
                        "{what}: the live buffer's bytes after {round}"
                    );
                }
            }
        }
    });
}

/// A 32-bit float depth keeps, through a save and a restore, what a pass left in it, but for a
/// value below the least normal `float` and `-0.0`, which either route of the restore may store
/// as `+0.0`: Vulkan's copy into a depth of one sample, a fragment's depth into one of more. What
/// the pass left and what came back is printed for each.
#[test]
fn every_device_restores_the_float_depths_a_pass_left() {
    each_device(Label::TextureContentsDepths, |name, _, device| {
        let least = f64::from(f32::MIN_POSITIVE);
        let values = [
            least,
            least / 3.0,
            f64::from(f32::from_bits(1)),
            -0.0,
            0.0,
            1.0,
        ];
        let mut lines = Vec::new();
        for (sample_count, value) in [1, 4].into_iter().flat_map(|n| values.map(|v| (n, v))) {
            let ty = match sample_count {
                1 => TextureType::Type2D,
                _ => TextureType::Type2DMultisample,
            };
            let mut d = TextureDescriptor::new(ty, PixelFormat::Depth32Float, 16, 16);
            (d.storage_mode, d.sample_count) = (StorageMode::Private, sample_count);
            d.usage = TextureUsage::RENDER_TARGET;
            let texture = (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let z = &mut pass.depth_attachment;
            z.texture = Some(texture.clone());
            (z.load_action, z.store_action) = (LoadAction::Clear, StoreAction::Store);
            z.clear_depth = value;
            (command_buffer.render_command_encoder(&pass))
                .expect("a pass")
                .end_encoding();
            command_buffer.commit().expect("a commit");
            idle(name, &device);
            let (info, pieces) = save(name, &texture);
            let other = device.new_texture_for_views(&d).expect("made once already");
            restore(name, &other, &info, &pieces);
            let again = save(name, &other).1;
            let word = |pieces: &[Vec<u8>]| {
                u32::from_le_bytes([pieces[0][0], pieces[0][1], pieces[0][2], pieces[0][3]])
            };
            let (left, back) = (word(&pieces), word(&again));
            let one = |pieces: &[Vec<u8>], word: u32| {
                (pieces[0].as_chunks::<4>().0.iter()).all(|to| *to == word.to_le_bytes())
            };
            let least = f32::from_bits(left).abs() < f32::MIN_POSITIVE;
            let kept = back == left || (least && back == 0);
            let kept = kept && one(&pieces, left) && one(&again, back);
            lines.push((sample_count, value, left, back, kept));
        }
        for (samples, value, held, again, _) in &lines {
            println!(
                "M2V-DEPTHS {name}: {samples} samples, cleared to {value:e} \
                 ({:#010x}): held {held:#010x}, restored {again:#010x}",
                (*value as f32).to_bits()
            );
        }
        assert!(
            lines.iter().all(|&(.., kept)| kept),
            "{name}: a depth a pass left was not restored: {lines:?}"
        );
    });
}

/// Every slice of a multisample depth array a pass cleared comes back, whatever the order of the
/// pieces: a move that writes a slice's clear out must not reach a slice imported before it. The
/// `float` depth's slices are longer than a piece, whose moves then keep the slice's texels.
#[test]
fn every_device_restores_every_slice_of_a_cleared_depth_array() {
    each_device(Label::TextureContentsSlices, |name, _, device| {
        let mut ran = Vec::new();
        for format in [PixelFormat::Depth32Float, PixelFormat::Depth32FloatStencil8] {
            for (sample_count, value) in [4, 8, 16].into_iter().flat_map(|n| [(n, 0.0), (n, 1.0)]) {
                let ty = TextureType::Type2DMultisampleArray;
                let height = match format {
                    PixelFormat::Depth32Float => PIECE as usize / (256 * 4 * sample_count) + 1,
                    _ => 9,
                };
                let mut d = TextureDescriptor::new(ty, format, 256, height as u32);
                (d.storage_mode, d.sample_count) = (StorageMode::Private, sample_count as u32);
                (d.array_length, d.usage) = (3, TextureUsage::RENDER_TARGET);
                let Ok(texture) = device.new_texture_for_views(&d) else {
                    continue;
                };
                let what =
                    format!("{name}: {format:?} of {sample_count} samples, cleared to {value}");
                let info = match texture.contents_info() {
                    Ok(info) => info.unwrap_or_else(|| panic!("{what}: nothing to save")),
                    Err(Error::Limit(Limit::TextureContentsSamples { .. })) => continue,
                    Err(error) => panic!("{what}: {error}"),
                };
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                for slice in 0..3 {
                    let mut pass = RenderPassDescriptor::default();
                    let z = &mut pass.depth_attachment;
                    (z.texture, z.slice) = (Some(texture.clone()), slice);
                    (z.load_action, z.store_action) = (LoadAction::Clear, StoreAction::Store);
                    z.clear_depth = value;
                    (command_buffer.render_command_encoder(&pass))
                        .expect("a pass")
                        .end_encoding();
                }
                command_buffer.commit().expect("a commit");
                idle(&what, &device);
                let other = device.new_texture_for_views(&d).expect("made once already");
                let lens: Vec<usize> = save(&what, &other).1.iter().map(Vec::len).collect();
                let want = made(&d, &lens);
                restore(&what, &texture, &info, &want);
                let got = cut(&defined(&d, &save(&what, &texture).1), &lens);
                let differ = first_difference(&want, &got);
                assert!(differ.is_none(), "{what}: {}", differ.unwrap_or_default());
                ran.push(format!("{format:?} x{sample_count}"));
            }
        }
        assert!(!ran.is_empty(), "{name}: no format ran");
        println!(
            "M2V-CONTENTS {name}: arrays cleared and restored: {}",
            ran.join(", ")
        );
    });
}

/// A program that saves nothing makes nothing of it: no set, pipeline or image of the runtime's
/// own; and what a save makes is bounded and goes, its images as each piece's work ends.
#[test]
fn every_device_keeps_nothing_of_a_save_but_its_pipelines() {
    each_device(Label::TextureContentsKept, |name, _, device| {
        let mut d = TextureDescriptor::new(
            TextureType::Type2DMultisample,
            PixelFormat::RGBA8Unorm,
            64,
            64,
        );
        (d.sample_count, d.usage) = (4, TextureUsage::RENDER_TARGET);
        d.storage_mode = StorageMode::Private;
        let texture = device.new_texture_for_views(&d).expect("a texture");
        let gauges = || device.counters().gauges();
        assert_eq!(gauges().pipelines, 0, "{name}: before a save");
        let (info, pieces) = save(name, &texture);
        restore(name, &texture, &info, &pieces);
        assert_eq!(gauges().pipelines, 2, "{name}: the kernel and the draw");
        for _ in 0..20 {
            let (info, pieces) = save(name, &texture);
            restore(name, &texture, &info, &pieces);
        }
        assert_eq!(gauges().pipelines, 2, "{name}: made once");
        let deadline = std::time::Instant::now() + PATIENCE;
        while gauges().textures != 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "{name}: {} textures live",
                gauges().textures
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        (command_buffer.compute_command_encoder(DispatchType::Serial))
            .expect("an encoder")
            .end_encoding();
        command_buffer.commit().expect("a commit");
        idle(name, &device);
    });
}
