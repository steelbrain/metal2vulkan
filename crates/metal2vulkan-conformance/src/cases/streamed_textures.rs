//! Pictures that arrive in parts while frames draw what is there: levels from the smallest up, pages of
//! an array dealt again, and a table of hundreds of pictures some of which change for each frame.
//!
//! - `compressed-levels-streamed-in-while-drawn`: the five levels of a block-compressed picture, one a
//!   frame, drawn through a sampler whose lowest level is the last to come, or through a view of the
//!   levels there.
//! - `picture-moved-into-a-larger-one-with-its-levels`: a new texture for each frame, twice as large,
//!   whose lower levels are copies of the last one's levels and whose first level is uploaded.
//! - `pages-of-an-array-dealt-again`: twenty-four pages that share the eight slices of an array, three
//!   of them given to other pages before each frame, and the table that says which page has one.
//! - `hundreds-of-pictures-through-a-table`: four hundred textures and eight samplers in one argument
//!   buffer, twenty textures uploaded again before each frame, named one by one or as their heap.
//!
//! Each frame is a command buffer, committed as soon as it is encoded. Every sample lies at a texel's
//! centre, every level asked for is a whole number, and every compressed texel is one of its block's
//! two ends, whose channels each decoder answers alike.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a few rectangles over 64 by 32 pixels, and each slot a draw names holds a
//! texture that lives.

use super::frame_targets::pass;
use super::gpu_frames::rectangles;
use super::stage_frames::Frames;
use crate::case::{Abort, ArgumentSlot, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::heap_query::HeapSpec;
use crate::render::{
    ColorState, PassColor, RenderPipelineSpec, RenderStep, RenderWork, StepResource, TargetShape,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture::TextureRequest;
use crate::texture_query::Storage;
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::values::HazardTrackingMode;
use metal2vulkan::metal::{
    PixelFormat, RenderStages, ResourceUsage, SamplerAddressMode, SamplerMipFilter, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("compressed-levels-streamed-in-while-drawn", levels).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::CompressedTexelDecode,
        ]),
        Scene::new("picture-moved-into-a-larger-one-with-its-levels", moved)
            .announcing(&[Degradation::PixelSamplerScaling]),
        Scene::new("pages-of-an-array-dealt-again", pages)
            .announcing(&[Degradation::PixelSamplerScaling]),
        Scene::new("hundreds-of-pictures-through-a-table", hundreds)
            .announcing(&[Degradation::ArgumentPixelSamplerScaling]),
    ]
}

const FIXTURE: &str = "stream_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SCREEN: [u32; 2] = [64, 32];
/// Pieces of a frame.
const PIECES: u32 = 16;

/// A number below 2^24 made of `n`, whose low bits take every bit of `n`.
const fn mixed(n: u32) -> u32 {
    n.wrapping_add(1).wrapping_mul(0x9e37_79b1) >> 8
}

/// The texels of a picture of `size`, opaque.
fn texels(seed: u32, size: [u32; 2]) -> Vec<u8> {
    (0..size[0] * size[1])
        .flat_map(|at| (0xff00_0000 | mixed(seed * 65536 + at)).to_le_bytes())
        .collect()
}

/// `count` pieces of the frame `frame`, each of the slot `slot` gives it and at one of the first
/// `levels` levels of pictures whose first level is `side` texels a side, inside that level.
pub(super) fn pieces(
    frame: u32,
    count: u32,
    [side, levels]: [u32; 2],
    slot: impl Fn(u32) -> u32,
) -> Vec<u32> {
    (0..count)
        .flat_map(|n| {
            let k = frame * count + n;
            let level = k * 3 % levels;
            let most = side >> level;
            let size = [(3 + k * 5 % 14).min(most), (2 + k * 7 % 11).min(most)];
            let at = [
                k * 23 % (SCREEN[0] - size[0] + 1),
                k * 11 % (SCREEN[1] - size[1] + 1),
            ];
            let texel = [k * 3 % (most - size[0] + 1), k * 5 % (most - size[1] + 1)];
            let from = [0, 1].map(|axis| texel[axis].wrapping_sub(at[axis]));
            [
                at[0],
                at[1],
                size[0],
                size[1],
                from[0],
                from[1],
                1 << level,
                slot(k),
            ]
        })
        .collect()
}

/// The pipeline of pieces drawn by `fragment`.
fn drawn_by(b: &mut Bench<'_>, fragment: &str) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT))];
    b.pipeline(
        FIXTURE,
        &RenderPipelineSpec::new("sfd_piece", fragment, &colors),
    )
}

/// The sampler of the nearest texel of the nearest level from `lowest` on.
pub(super) fn nearest(b: &mut Bench<'_>, lowest: u32) -> Result<Handle, Abort> {
    let mut sampler = SamplerSpec::new();
    sampler.mip_filter = SamplerMipFilter::Nearest;
    sampler.lod_min_clamp = lowest as f32;
    b.sampler(&sampler)
}

/// `count` levels of a 2D texture of `format` from `first`, as a texture.
pub(super) fn of_levels(
    b: &mut Bench<'_>,
    texture: Handle,
    format: PixelFormat,
    [first, count]: [u32; 2],
) -> Result<Handle, Abort> {
    let shape = ParentShape::texture_2d(format, u64::from(first + count));
    let view = ViewRequest::whole(ViewCall::LevelsSlices, &shape, format);
    b.view(texture, &view.levels(first.into(), count.into()))
}

/// The upload of `bytes` as all of `texture`, of `size` texels.
pub(super) fn upload(
    b: &mut Bench<'_>,
    texture: Handle,
    size: [u32; 2],
    row_pitch: u32,
    bytes: &[u8],
) -> Result<RenderWork, Abort> {
    // A row of blocks is four rows of texels, and the call counts the latter.
    let mut held = bytes.to_vec();
    held.resize((row_pitch * size[1]) as usize, 0);
    Ok(RenderWork::WriteTexture {
        from: b.buffer(&held)?,
        offset: 0,
        row_pitch,
        size,
        texture,
    })
}

/// The steps that draw `count` pieces of `list` by `pipeline`, which `binds` what its fragments read.
pub(super) fn drawing(
    b: &mut Bench<'_>,
    pipeline: Handle,
    list: &[u32],
    binds: impl IntoIterator<Item = RenderStep>,
) -> Result<Vec<RenderStep>, Abort> {
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(b.words(list)?, 0),
        RenderStep::vertex_buffer(b.words(&SCREEN)?, 1),
    ];
    steps.extend(binds);
    steps.push(rectangles(list.len() as u32 / 8));
    Ok(steps)
}

/// The eight bytes of a colour block whose texels are each one of two ends, whose channels are all or
/// nothing.
fn color_block(h: u32) -> [u8; 8] {
    let end = |bits: u32| {
        let channel = |bit: u32, mask: u16| if bits >> bit & 1 == 1 { mask } else { 0 };
        channel(0, 0xf800) | channel(1, 0x07e0) | channel(2, 0x001f)
    };
    let picks: u32 = (0..16).map(|t| (mixed(h + t) & 1) << (2 * t)).sum();
    let [a, b] = [end(h), end(h >> 3)].map(u16::to_le_bytes);
    let picks = picks.to_le_bytes();
    [
        a[0], a[1], b[0], b[1], picks[0], picks[1], picks[2], picks[3],
    ]
}

/// The eight bytes of a block of one channel whose texels are each one of two ends.
fn channel_block(h: u32) -> [u8; 8] {
    let picks: u64 = (0..16)
        .map(|t| u64::from(mixed(h + 32 + t) & 1) << (3 * t))
        .sum();
    let picks = picks.to_le_bytes();
    let [a, b] = [(h >> 8) as u8, (h >> 16) as u8];
    [
        a, b, picks[0], picks[1], picks[2], picks[3], picks[4], picks[5],
    ]
}

/// The blocks of a level of `side` texels a side in `format`, and the bytes of a row of them.
fn blocks(format: PixelFormat, level: u32, side: u32) -> (u32, Vec<u8>) {
    let across = side / 4;
    let of = |n: u32| mixed(level * 4096 + n);
    let bytes: Vec<u8> = (0..across * across)
        .flat_map(|n| match format {
            PixelFormat::BC1RGBA => color_block(of(n)).to_vec(),
            PixelFormat::BC3RGBA => [channel_block(of(n)), color_block(of(n))].concat(),
            _ => [channel_block(of(n)), channel_block(of(n + 2048))].concat(),
        })
        .collect();
    (bytes.len() as u32 / across, bytes)
}

fn levels(b: &mut Bench<'_>) {
    const SIDE: u32 = 64;
    const LEVELS: u32 = 5;
    for (name, format, viewed) in [
        ("bc1", PixelFormat::BC1RGBA, false),
        ("bc1-by-views", PixelFormat::BC1RGBA, true),
        ("bc3", PixelFormat::BC3RGBA, false),
        ("bc5-by-views", PixelFormat::BC5RGUnorm, true),
    ] {
        b.row(name, |b| {
            let draws = drawn_by(b, "sfd_sample")?;
            let mut request = TextureRequest::read_2d(format.as_raw(), SIDE, SIDE).levels(LEVELS);
            request.private = true;
            let picture = b.texture(&request)?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut frames = Frames::default();
            for frame in 0..LEVELS {
                let level = LEVELS - 1 - frame;
                let one = of_levels(b, picture, format, [level, 1])?;
                let (row_pitch, bytes) = blocks(format, level, SIDE >> level);
                let shown = match viewed {
                    true => of_levels(b, picture, format, [level, LEVELS - level])?,
                    false => picture,
                };
                let sampler = nearest(b, if viewed { 0 } else { level })?;
                let list = pieces(frame, PIECES, [SIDE, 4], |_| 0);
                let binds = [
                    RenderStep::FragmentTexture {
                        texture: shown,
                        index: 0,
                    },
                    RenderStep::FragmentSampler { sampler, index: 0 },
                ];
                let steps = drawing(b, draws, &list, binds)?;
                let work = vec![
                    upload(b, one, [SIDE >> level; 2], row_pitch, &bytes)?,
                    pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                    frames.copy(b, format!("frame-{frame}"), screen)?,
                ];
                frames.push(work);
            }
            frames.run_as_encoded(b)
        });
    }
}

fn moved(b: &mut Bench<'_>) {
    const FRAMES: u32 = 6;
    b.row("six-frames", |b| {
        let draws = drawn_by(b, "sfd_sample")?;
        let sampler = nearest(b, 0)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        let mut last = None;
        for frame in 0..FRAMES {
            let side = 4 << frame;
            let shape = TargetShape::chain(frame + 1);
            let picture = b.target(&TargetSpec::read(FORMAT, [side; 2]).shaped(shape))?;
            let mut work = Vec::new();
            if let Some(last) = last {
                for level in 0..frame {
                    let size = [(side / 2) >> level; 2];
                    work.push(RenderWork::CopyTexture {
                        from: of_levels(b, last, FORMAT, [level, 1])?,
                        from_origin: [0, 0],
                        size,
                        into: of_levels(b, picture, FORMAT, [level + 1, 1])?,
                        into_origin: [0, 0],
                    });
                }
            }
            last = Some(picture);
            work.push(upload(
                b,
                picture,
                [side; 2],
                4 * side,
                &texels(frame, [side; 2]),
            )?);
            let list = pieces(frame, PIECES, [side, frame + 1], |_| 0);
            let binds = [
                RenderStep::FragmentTexture {
                    texture: picture,
                    index: 0,
                },
                RenderStep::FragmentSampler { sampler, index: 0 },
            ];
            let steps = drawing(b, draws, &list, binds)?;
            work.push(pass(
                vec![PassColor::cleared(screen, [0.0; 4])],
                None,
                steps,
            ));
            work.push(frames.copy(b, format!("frame-{frame}"), screen)?);
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn pages(b: &mut Bench<'_>) {
    const FRAMES: u32 = 6;
    const PAGES: u32 = 24;
    const SLICES: u32 = 8;
    const SIDE: u32 = 16;
    /// What the table holds for a page with no slice.
    const NONE: u32 = 255;
    b.row("six-frames", |b| {
        let draws = drawn_by(b, "sfd_page")?;
        let sampler = nearest(b, 0)?;
        let shape = TargetShape::array(SLICES).leveled(2);
        let whole = ParentShape::texture_2d(FORMAT, 2).array(SLICES.into());
        let array = b.target(&TargetSpec::read(FORMAT, [SIDE; 2]).shaped(shape))?;
        let table = b.words(&[NONE; PAGES as usize])?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut held = [NONE; PAGES as usize];
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let mut work = Vec::new();
            // The first frame fills the array but for a slice, and each after it deals three again.
            let deals = if frame == 0 {
                0..7
            } else {
                3 * frame + 4..3 * frame + 7
            };
            for deal in deals {
                let [page, slice] = [deal * 7 % PAGES, deal * 5 % SLICES];
                for holder in &mut held {
                    if *holder == slice {
                        *holder = NONE;
                    }
                }
                held[page as usize] = slice;
                for level in 0..2 {
                    let view = ViewRequest::whole(ViewCall::LevelsSlices, &whole, FORMAT)
                        .levels(level.into(), 1)
                        .slices(TextureType::Type2D, slice.into(), 1);
                    let view = b.view(array, &view)?;
                    let size = [SIDE >> level; 2];
                    let texels = texels(100 + 2 * (page + PAGES * frame) + level, size);
                    work.push(upload(b, view, size, 4 * size[0], &texels)?);
                }
            }
            work.push(RenderWork::CopyBuffer {
                from: b.words(&held)?,
                from_offset: 0,
                into: table,
                into_offset: 0,
                length: u64::from(4 * PAGES),
            });
            let list = pieces(frame, 40, [SIDE, 2], |k| k * 5 % PAGES);
            let binds = [
                RenderStep::FragmentTexture {
                    texture: array,
                    index: 0,
                },
                RenderStep::FragmentSampler { sampler, index: 0 },
                RenderStep::fragment_buffer(table, 0),
            ];
            let steps = drawing(b, draws, &list, binds)?;
            work.push(pass(
                vec![PassColor::cleared(screen, [0.0; 4])],
                None,
                steps,
            ));
            work.push(frames.copy(b, format!("frame-{frame}"), screen)?);
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

/// The two axes' modes of the table's samplers.
const MODES: [[SamplerAddressMode; 2]; 8] = {
    use SamplerAddressMode::{ClampToEdge, ClampToZero, MirrorRepeat, Repeat};
    [
        [ClampToEdge, ClampToEdge],
        [Repeat, Repeat],
        [MirrorRepeat, MirrorRepeat],
        [ClampToZero, ClampToZero],
        [Repeat, ClampToEdge],
        [ClampToEdge, MirrorRepeat],
        [ClampToZero, Repeat],
        [MirrorRepeat, ClampToZero],
    ]
};

fn hundreds(b: &mut Bench<'_>) {
    const FRAMES: u32 = 4;
    const PICTURES: u32 = 400;
    const SIDE: u32 = 8;
    /// A multiple of every size Metal aligns a texture to.
    const PLACE: u64 = 1 << 16;
    for (name, in_a_heap) in [("named-one-by-one", false), ("named-as-a-heap", true)] {
        b.row(name, |b| {
            let draws = drawn_by(b, "sfd_table")?;
            let heap = match in_a_heap {
                true => {
                    let length = PLACE * u64::from(PICTURES);
                    let spec = HeapSpec::placement(length, Storage::Private);
                    Some(b.heap(&spec.tracked(HazardTrackingMode::Tracked))?)
                }
                false => None,
            };
            let mut slots = Vec::new();
            let mut textures = Vec::new();
            let mut uploads = Vec::new();
            for picture in 0..PICTURES {
                let spec = TargetSpec::read(FORMAT, [SIDE; 2]);
                let texture = b.target(&match heap {
                    Some(heap) => spec.placed(heap, u64::from(picture) * PLACE),
                    None => spec,
                })?;
                let texels = texels(1000 + picture, [SIDE; 2]);
                uploads.push(upload(b, texture, [SIDE; 2], 4 * SIDE, &texels)?);
                slots.push(ArgumentSlot::Texture(texture));
                textures.push(texture);
            }
            b.render(&uploads)?;
            for [s, t] in MODES {
                let mut sampler = SamplerSpec::new().for_argument_buffer();
                sampler.s_address_mode = s;
                sampler.t_address_mode = t;
                slots.push(ArgumentSlot::Sampler(b.sampler(&sampler)?));
            }
            let table = b.arguments(&slots)?;
            let reached = match heap {
                Some(heap) => RenderStep::UseHeapInStages {
                    heap,
                    stages: RenderStages::FRAGMENT,
                },
                None => RenderStep::UseResourcesInStages {
                    resources: (textures.iter().copied())
                        .map(StepResource::Texture)
                        .collect(),
                    usage: ResourceUsage::READ,
                    stages: RenderStages::FRAGMENT,
                },
            };
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut frames = Frames::default();
            for frame in 0..FRAMES {
                let mut work = Vec::new();
                for n in 20 * frame..20 * frame + 20 {
                    let picture = n * 37 % PICTURES;
                    let texels = texels(2000 + n, [SIDE; 2]);
                    let texture = textures[picture as usize];
                    work.push(upload(b, texture, [SIDE; 2], 4 * SIDE, &texels)?);
                }
                let mut list = pieces(frame, 150, [32, 1], |k| k * 37 % PICTURES);
                // Moved so that a piece reaches past its picture's edges each way.
                for piece in list.as_chunks_mut::<8>().0 {
                    piece[4] = piece[4].wrapping_sub(12);
                    piece[5] = piece[5].wrapping_sub(12);
                }
                let binds = [RenderStep::fragment_buffer(table, 0), reached.clone()];
                let steps = drawing(b, draws, &list, binds)?;
                work.push(pass(
                    vec![PassColor::cleared(screen, [0.0; 4])],
                    None,
                    steps,
                ));
                work.push(frames.copy(b, format!("frame-{frame}"), screen)?);
                frames.push(work);
            }
            frames.run_as_encoded(b)
        });
    }
}
