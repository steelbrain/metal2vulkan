//! `atomic_min` and `atomic_max` of `ulong` textures: a depth in a texel's high 32 bits and a number in
//! its low ones, which many threads offer it at once.
//!
//! - `ulong-texels-raced-and-read-as-two-words`: each texel takes the greatest, or the least, of what
//!   sixty-four threads or more offer it, one depth in sixteen theirs, so that the number decides
//!   between equal depths. A later kernel of the command buffer reads each texel as `uint2` and as
//!   `ulong`, a fragment function of the next as `uint2`. Of a 2D texture, a level and slice of a 2D
//!   array through a view, and a 2D array's slices. The draws have a command buffer of their own:
//!   behind a kernel of theirs that updates a texture by atomics, of `uint` or `ulong`, Metal's
//!   driver draws from the texels of before in some runs (`driver`), though it tracks the texture.
//! - `ulong-texels-updated-and-read-in-one-function`: a threadgroup writes texels, reads another
//!   thread's, updates four of them and reads again, with a barrier between, of a 2D texture and of a
//!   texture buffer, made with `ShaderAtomic` usage and without.
//! - `ulong-texels-updated-through-an-argument-buffer`: two of an argument buffer's four textures
//!   updated, one at its second level read and stored again, and the other two read, one of them made
//!   without `ShaderAtomic` usage.
//! - `ulong-texels-of-a-texture-buffer-in-an-argument-buffer`: 64 threads offer a texture buffer's
//!   eight texels a word each.
//!
//! Every value is a whole number, and a maximum and a minimum take no order, so one answer is right.
//!
//! # Why this family is safe
//!
//! A command is one dispatch of 65,536 threads at most, or one triangle, without a loop. Each texel a
//! thread reaches lies in its texture, by the fixture's arithmetic, each texture a function updates is
//! made with `ShaderAtomic` usage, and each one it reaches is set or declared.

use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ, USAGE_WRITE};
use crate::render::{
    ColorState, Dispatch, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, TextureSwizzleChannels, TextureType, TextureUsage,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: 64-bit atomics, from Apple9
        Scene::new("ulong-texels-raced-and-read-as-two-words", raced),
        // Row: 64-bit atomics, from Apple9
        Scene::new("ulong-texels-updated-and-read-in-one-function", grouped),
        // Row: 64-bit atomics, from Apple9
        // Row: Argument buffers tier 2, from Apple6
        Scene::new("ulong-texels-updated-through-an-argument-buffer", held),
        // Row: 64-bit atomics, from Apple9
        // Row: Argument buffers tier 2, from Apple6
        Scene::new(
            "ulong-texels-of-a-texture-buffer-in-an-argument-buffer",
            held_line,
        ),
    ]
}

const FIXTURE: &str = "forms/word_texels";
const FORMAT: PixelFormat = PixelFormat::RG32Uint;
const TEXEL: u32 = 8;

/// The usage of a texture a function updates.
fn updated() -> TextureUsage {
    TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE | TextureUsage::SHADER_ATOMIC
}

/// A square of `side` texels, `levels` levels and `slices` slices, each byte `begun`.
fn texture(
    b: &mut Bench<'_>,
    [side, levels, slices]: [u32; 3],
    usage: TextureUsage,
    begun: impl Fn(usize) -> u8,
) -> Result<Handle, Abort> {
    let bytes: Vec<u8> = (0..(TEXEL * side * side) as usize).map(begun).collect();
    let uploads: Vec<Upload<'_>> = (0..levels * slices)
        .map(|at| {
            let (level, slice) = (at / slices, at % slices);
            let side = side >> level;
            Upload {
                level,
                slice,
                origin: [0; 3],
                size: [side, side, 1],
                bytes: &bytes[..(TEXEL * side * side) as usize],
                row_pitch: TEXEL * side,
                rows: side,
                image_pitch: 0,
            }
        })
        .collect();
    let mut request = TextureRequest::read_2d(FORMAT.as_raw(), side, side)
        .levels(levels)
        .used(usage)
        .loaded(&uploads);
    if slices > 1 {
        (request.texture_type, request.slices) = (TextureType::Type2DArray, slices);
    }
    b.texture(&request)
}

/// One level and slice of `texture` as a 2D texture.
fn plane(b: &mut Bench<'_>, texture: Handle, [level, slice]: [u32; 2]) -> Result<Handle, Abort> {
    b.view(
        texture,
        &ViewRequest {
            call: ViewCall::LevelsSlices,
            format: FORMAT,
            texture_type: TextureType::Type2D,
            first_level: u64::from(level),
            level_count: 1,
            first_slice: u64::from(slice),
            slice_count: 1,
            swizzle: TextureSwizzleChannels::DEFAULT,
        },
    )
}

/// `entry` over `threads` threads of `texture`, whose planes are squares of `side`, and then each of
/// `planes` read by a kernel of the same command buffer and by a draw of the next.
fn race(
    b: &mut Bench<'_>,
    (entry, threads): (&'static str, u32),
    (texture, side): (Handle, u32),
    planes: &[Handle],
) -> Result<(), Abort> {
    let sides = b.words(&[side])?;
    let words = b.kernel(FIXTURE, "wt_words")?;
    let seen = PixelFormat::RGBA32Uint;
    let colors = [Some(ColorState::new(seen))];
    let drawn = b.pipeline(
        FIXTURE,
        &RenderPipelineSpec::new("wt_cover", "wt_seen", &colors),
    )?;
    let mut work = vec![RenderWork::Dispatch(Dispatch {
        pipeline: b.kernel(FIXTURE, entry)?,
        buffers: vec![(sides, 0)],
        textures: vec![texture],
        grid: [threads, 1, 1],
        threads: [64, 1, 1],
    })];
    let length = 16 * side * side;
    let mut passes = Vec::new();
    let mut answers = Vec::new();
    for &plane in planes {
        let into = b.zeroed(length as usize)?;
        let target = b.target(&TargetSpec::read(seen, [side; 2]))?;
        work.push(RenderWork::Dispatch(Dispatch {
            pipeline: words,
            buffers: vec![(into, 0), (sides, 0)],
            textures: vec![plane, plane],
            grid: [side, side, 1],
            threads: [8, 8, 1],
        }));
        let color = PassColor::cleared(target, [0.0; 4]);
        passes.push(RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(
            vec![
                RenderStep::Pipeline(drawn),
                RenderStep::FragmentTexture {
                    texture: plane,
                    index: 0,
                },
                draw(PrimitiveType::Triangle, 3),
            ],
        )));
        answers.push((into, target));
    }
    b.render(&work)?;
    b.render(&passes)?;
    for (at, (into, target)) in answers.into_iter().enumerate() {
        let read = b.read(into, length as usize)?;
        b.shows(&format!("kernel-{at}"), read, Element::U32, 4 * side);
        let texels = b.texels_at(
            target,
            (ReadAt::BASE, Plane::Whole),
            [side; 2],
            Element::U32,
            4,
        )?;
        b.shows(&format!("draw-{at}"), texels, Element::U32, 4 * side);
    }
    Ok(())
}

fn raced(b: &mut Bench<'_>) {
    b.row("greatest", |b| {
        let kept = texture(b, [8, 1, 1], updated(), |_| 0)?;
        race(b, ("wt_race", 4096), (kept, 8), &[kept])
    });
    b.row("least", |b| {
        let kept = texture(b, [8, 1, 1], updated(), |_| 0xff)?;
        race(b, ("wt_race_least", 4096), (kept, 8), &[kept])
    });
    b.row("greatest-of-a-larger-one", |b| {
        let kept = texture(b, [32, 1, 1], updated(), |_| 0)?;
        race(b, ("wt_race", 65536), (kept, 32), &[kept])
    });
    b.row("one-level-and-slice", |b| {
        let kept = texture(b, [32, 3, 2], updated(), |_| 0)?;
        let one = plane(b, kept, [2, 1])?;
        let beside = plane(b, kept, [2, 0])?;
        race(b, ("wt_race", 4096), (one, 8), &[one, beside])
    });
    b.row("slices", |b| {
        let kept = texture(b, [8, 1, 3], updated(), |_| 0)?;
        let planes = (0..3)
            .map(|slice| plane(b, kept, [0, slice]))
            .collect::<Result<Vec<_>, _>>()?;
        race(b, ("wt_race_slices", 4096), (kept, 8), &planes)
    });
}

fn grouped(b: &mut Bench<'_>) {
    const THREADS: u32 = 64;
    b.row("texture", |b| {
        let kept = texture(b, [8, 1, 1], updated(), |_| 0)?;
        in_one_function(b, "wt_group", kept, THREADS)?;
        b.shows_texels("texels", kept, [8; 2], Element::U32, 2)
    });
    let plain = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
    for (name, usage) in [
        ("texture-buffer", updated()),
        ("texture-buffer-made-for-no-atomic", plain),
    ] {
        b.row(name, |b| {
            let bytes = b.zeroed((TEXEL * THREADS) as usize)?;
            let run = u64::from(TEXEL * THREADS);
            let line = TextureRequest::texel_buffer(FORMAT.as_raw(), THREADS, bytes, 0, run);
            let kept = b.texture(&line.used(usage))?;
            in_one_function(b, "wt_line", kept, THREADS)?;
            let texels = b.read(bytes, run as usize)?;
            b.shows("texels", texels, Element::U32, 2 * 8);
            Ok(())
        });
    }
}

/// `entry` over `threads` threads in threadgroups of eight, and the two words each thread read twice.
fn in_one_function(
    b: &mut Bench<'_>,
    entry: &'static str,
    kept: Handle,
    threads: u32,
) -> Result<(), Abort> {
    let out = b.zeroed((16 * threads) as usize)?;
    let pipeline = b.kernel(FIXTURE, entry)?;
    b.render(&[RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers: vec![(out, 0)],
        textures: vec![kept],
        grid: [threads, 1, 1],
        threads: [8, 1, 1],
    })])?;
    let read = b.read(out, (16 * threads) as usize)?;
    b.shows("read", read, Element::U32, 4 * 8);
    Ok(())
}

fn held(b: &mut Bench<'_>) {
    const SIDE: u32 = 8;
    b.row("four-textures", |b| {
        let plain = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let begun = |scale: usize| move |at: usize| (at * scale + scale) as u8;
        let textures = [
            texture(b, [SIDE, 2, 1], updated(), |_| 0)?,
            texture(b, [SIDE, 1, 1], updated(), |_| 0)?,
            texture(b, [SIDE, 1, 1], plain, begun(3))?,
            texture(b, [SIDE, 1, 1], updated(), begun(5))?,
        ];
        let arguments = b.arguments(&textures.map(ArgumentSlot::Texture))?;
        let sides = b.words(&[SIDE])?;
        let length = TEXEL * SIDE * SIDE;
        let out = b.zeroed(length as usize)?;
        let kernel = b.kernel(FIXTURE, "wt_held")?;
        let at = |buffer, index| ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        };
        b.compute(&[
            ComputeStep::UseResources {
                resources: textures.map(PassResource::Texture).to_vec(),
                usage: USAGE_READ | USAGE_WRITE,
            },
            ComputeStep::Pipeline(kernel),
            at(arguments, 0),
            at(sides, 1),
            at(out, 2),
            ComputeStep::DispatchThreads {
                grid: [4096, 1, 1],
                threads: [64, 1, 1],
            },
        ])?;
        let read = b.read(out, length as usize)?;
        b.shows("read", read, Element::U32, 2 * SIDE);
        for (at, texture) in textures.into_iter().enumerate() {
            b.shows_texels(
                &format!("texture-{at}"),
                texture,
                [SIDE; 2],
                Element::U32,
                2,
            )?;
        }
        let second = (ReadAt::new(1, 0), Plane::Whole);
        let texels = b.texels_at(textures[0], second, [SIDE / 2; 2], Element::U32, 2)?;
        b.shows("texture-0-level-1", texels, Element::U32, SIDE);
        Ok(())
    });
}

fn held_line(b: &mut Bench<'_>) {
    const TEXELS: u32 = 8;
    b.row("texture-buffer", |b| {
        let run = TEXEL * TEXELS;
        let bytes = b.zeroed(run as usize)?;
        let line = TextureRequest::texel_buffer(FORMAT.as_raw(), TEXELS, bytes, 0, u64::from(run));
        let line = b.texture(&line.used(updated()))?;
        let arguments = b.arguments(&[ArgumentSlot::Texture(line)])?;
        let kernel = b.kernel(FIXTURE, "wt_held_line")?;
        b.compute(&[
            ComputeStep::UseResources {
                resources: vec![PassResource::Texture(line)],
                usage: USAGE_READ | USAGE_WRITE,
            },
            ComputeStep::Pipeline(kernel),
            ComputeStep::Buffer {
                buffer: arguments,
                offset: 0,
                index: 0,
            },
            ComputeStep::DispatchThreads {
                grid: [64, 1, 1],
                threads: [64, 1, 1],
            },
        ])?;
        let texels = b.read(bytes, run as usize)?;
        b.shows("texels", texels, Element::U32, 2 * TEXELS);
        Ok(())
    });
}
