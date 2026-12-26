//! One long function that an entry applies several times in a row, in the forms the applications
//! differ in.
//!
//! - `a-function-applied-five-times`: five applications a thread or a pixel, which differ in a
//!   constant, read the one before's result, take a lane of a vector each, hold an array of their
//!   own, read a texel and write a word at a stride behind a branch, or sample at an offset of
//!   their own in a fragment function of two targets.
//!
//! The entries are heavier than the size past which the translator writes the applications once, as
//! a loop: each result says which application it is. Everything is 32-bit integers.
//!
//! # Why this family is safe
//!
//! Each thread computes some thirty thousand instructions, and there are at most 256. Each access
//! lies inside its buffer or its texture; the sampler clamps to the texture's edge. A word is
//! stored for one value in 2^32 of the work, which no thread of these seeds meets.

use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, Dispatch, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("a-function-applied-five-times", applied)]
}

const FIXTURE: &str = "shader_programs/repeated_work";
const THREADS: u32 = 64;
/// The applications of an entry, and the words a thread writes.
const TIMES: u32 = 5;
const WORDS: PixelFormat = PixelFormat::R32Uint;

fn applied(b: &mut Bench<'_>) {
    for (name, entry, each) in [
        ("constants", "rw_constants", TIMES),
        ("chained", "rw_chained", 1),
        ("switched", "rw_switched", 1),
        ("lanes", "rw_lanes", TIMES),
        ("arrays", "rw_arrays", TIMES),
    ] {
        b.row(name, |b| kernel(b, entry, each, Vec::new()));
    }
    b.row("texels", |b| {
        let from = texture(b, [THREADS, TIMES])?;
        kernel(b, "rw_texels", TIMES, vec![from])
    });
    b.row("offsets", offsets);
}

/// A texture of `size` whose texels are codes of their own.
fn texture(b: &mut Bench<'_>, size: [u32; 2]) -> Result<Handle, Abort> {
    let codes: Vec<u32> = (0..size[0] * size[1])
        .map(|at| at.wrapping_mul(0x9e37_79b9) ^ at)
        .collect();
    let texture = b.target(&TargetSpec::read(WORDS, size))?;
    let from = b.words(&codes)?;
    b.render(&[RenderWork::WriteTexturePlane {
        from,
        offset: 0,
        row_pitch: 4 * size[0],
        size,
        texture,
        plane: Plane::Whole,
        at: ReadAt::default(),
    }])?;
    Ok(texture)
}

/// `entry` over [`THREADS`] threads, each writing `each` words.
fn kernel(b: &mut Bench<'_>, entry: &str, each: u32, textures: Vec<Handle>) -> Result<(), Abort> {
    let pipeline = b.kernel(FIXTURE, entry)?;
    let bytes = 4 * (THREADS * each) as usize;
    let out = b.zeroed(bytes)?;
    let seeds = b.words(&[7, 1000, 77_777, 0xffff_ffe0, 5, 6, 0x8000_0000, 9])?;
    let seldom = b.zeroed(12)?;
    b.render(&[RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers: vec![(out, 0), (seeds, 0), (seldom, 0)],
        textures,
        grid: [THREADS, 1, 1],
        threads: [32, 1, 1],
    })])?;
    let words = b.read(out, bytes)?;
    b.shows("words", words, Element::U32, each);
    Ok(())
}

fn offsets(b: &mut Bench<'_>) -> Result<(), Abort> {
    const SIZE: [u32; 2] = [16, 16];
    const OUT: PixelFormat = PixelFormat::RGBA32Uint;
    let from = texture(b, SIZE)?;
    let colors = [Some(ColorState::new(OUT)), Some(ColorState::new(OUT))];
    let spec = RenderPipelineSpec::new("rw_vertex", "rw_offsets", &colors);
    let pipeline = b.pipeline(FIXTURE, &spec)?;
    let into = [
        b.target(&TargetSpec::read(OUT, SIZE))?,
        b.target(&TargetSpec::read(OUT, SIZE))?,
    ];
    let seldom = b.zeroed(4)?;
    let steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::fragment_buffer(seldom, 0),
        RenderStep::FragmentTexture {
            texture: from,
            index: 0,
        },
        draw(PrimitiveType::Triangle, 3),
    ];
    let colors = into.map(|target| PassColor::cleared(target, [0.0; 4]));
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(colors.to_vec()).drawing(steps),
    )])?;
    for (name, target) in ["first", "second"].into_iter().zip(into) {
        b.shows_texels(name, target, SIZE, Element::U32, 4)?;
    }
    Ok(())
}
