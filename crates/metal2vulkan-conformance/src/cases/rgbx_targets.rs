//! Render targets of `RGBX8Unorm`, `RGBX16Float` and `RGBX32Float`: every bit Metal stores, X's
//! among them.
//!
//! Metal stores X as the bits of the green field it stores beside it, and a read of the fourth
//! field, a blend's among them, takes alpha as one. The rows ask where the two could part:
//!
//! - a clear, and a clear beside a draw;
//! - draws under each kind of write mask and, on the two formats Metal blends, under blends, over
//!   texels a copy filled with an X that is their green. Each draw covers six of the target's eight
//!   columns;
//! - a draw over texels whose X a copy made another: Metal's pass stores green there too, in the two
//!   columns it draws nothing to;
//! - the resolve of four samples, unblended and blended;
//! - the levels `generateMipmaps` makes of a drawn level, and the first of one a copy gave another X;
//! - what a fragment function reads of the attachment after a clear, a copy and a draw of the pass,
//!   as `half4` from the 8-bit format, whose `float` is each device's own conversion.
//!
//! Every answer is exact: a colour is a whole code of the 8-bit format or a small multiple of a
//! power of two, a source's alpha a multiple of a quarter, and each blend and average of them lands
//! on such a value again, so none rests on a device's rounding.
//!
//! Row: none, core Metal. The formats are Apple SPI; the calls are public.
//!
//! Nothing here can fault a GPU: targets of the case's own extent, one full-screen triangle a draw,
//! no loop, and every fetch inside its buffer.

use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    Blend, ColorState, PassColor, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::{BlendFactor, BlendOperation, ColorWriteMask, PixelFormat};

use super::extended_range_targets::{half_bits, shape, FILLS, FILL_FLOAT, VERTEX};

/// The fixture whose functions fill colour 0 and read it into colour 1.
const FETCH: &str = "pfx_fetch";
const SIDE: u32 = 8;
const SIZE: [u32; 2] = [SIDE; 2];
/// The columns a draw over a copy's texels covers.
const DRAWN: u64 = 6;

/// The family's cases, one a format.
pub fn all() -> [Scene; 3] {
    [
        // Row: none, core Metal
        Scene::new("rgbx8-targets", |b| rows(b, PixelFormat::RGBX8Unorm)),
        // Row: none, core Metal
        Scene::new("rgbx16-float-targets", |b| {
            rows(b, PixelFormat::RGBX16Float)
        }),
        // Row: none, core Metal
        Scene::new("rgbx32-float-targets", |b| {
            rows(b, PixelFormat::RGBX32Float)
        }),
    ]
    .map(|scene| scene.announcing(&[Degradation::UnorderedFetchWithinDraw]))
}

/// How the format holds a channel.
fn element(format: PixelFormat) -> Element {
    match format {
        PixelFormat::RGBX8Unorm => Element::U8,
        PixelFormat::RGBX16Float => Element::U16,
        _ => Element::U32,
    }
}

/// Channel `channel` of texel or sample `at` of the picture `seed`: a code that is a multiple of
/// `step`, over 255, for the 8-bit format, and an odd number of sixteenths between -4 and 4 for a
/// float one.
fn value(format: PixelFormat, (seed, step): (u32, u32), at: u32, channel: u32) -> f32 {
    let mixed = at * 7 + channel * 29 + seed * 11;
    match format {
        PixelFormat::RGBX8Unorm => (step * (mixed % (256 / step))) as f32 / 255.0,
        _ => (2 * (mixed % 64)) as f32 / 16.0 - 63.0 / 16.0,
    }
}

/// The drawn `float4`s of picture `seed`, `count` of them, alpha a multiple of a quarter.
fn drawn(format: PixelFormat, picture: (u32, u32), count: u32) -> Vec<f32> {
    (0..count)
        .flat_map(|at| {
            let [r, g, b] = [0, 1, 2].map(|channel| value(format, picture, at, channel));
            [r, g, b, ((at + at / SIDE) % 5) as f32 / 4.0]
        })
        .collect()
}

/// The bytes of one texel of `format`.
fn encoded(format: PixelFormat, channels: [f32; 4]) -> Vec<u8> {
    channels
        .iter()
        .flat_map(|&x| match format {
            PixelFormat::RGBX8Unorm => vec![(x * 255.0).round() as u8],
            PixelFormat::RGBX16Float => half_bits(x).to_le_bytes().to_vec(),
            _ => x.to_le_bytes().to_vec(),
        })
        .collect()
}

/// The X a copy gives a texel.
#[derive(Clone, Copy)]
enum X {
    /// Its green.
    Green,
    /// One less its green.
    Other,
}

/// The texels a copy fills a target with.
fn copied(format: PixelFormat, x: X, texel: impl Fn(u32) -> [f32; 3]) -> Vec<u8> {
    (0..SIDE * SIDE)
        .flat_map(|at| {
            let [r, g, b] = texel(at);
            let x = match x {
                X::Green => g,
                X::Other => 1.0 - g,
            };
            encoded(format, [r, g, b, x])
        })
        .collect()
}

/// The colour under a draw at texel `at`.
fn under(format: PixelFormat, at: u32) -> [f32; 3] {
    [0, 1, 2].map(|channel| value(format, (1, 4), at, channel))
}

/// One write mask and blend.
type State = (&'static str, ColorWriteMask, Option<Blend>);

fn states() -> Vec<State> {
    use BlendFactor as F;
    use BlendOperation as O;
    const ALL: ColorWriteMask = ColorWriteMask::ALL;
    const GREEN: ColorWriteMask = ColorWriteMask::GREEN;
    const NO_GREEN: ColorWriteMask = ColorWriteMask::RED
        .union(ColorWriteMask::BLUE)
        .union(ColorWriteMask::ALPHA);
    let blend = |rgb, alpha| Some(Blend::separate(rgb, alpha));
    let over = (F::SourceAlpha, F::OneMinusSourceAlpha, O::Add);
    let one_over = (F::One, F::OneMinusSourceAlpha, O::Add);
    let keep = (F::Zero, F::One, O::Add);
    vec![
        ("stored", ALL, None),
        ("stored-green", GREEN, None),
        ("stored-alpha", ColorWriteMask::ALPHA, None),
        ("stored-but-green", NO_GREEN, None),
        ("straight", ALL, blend(over, over)),
        ("straight-green", GREEN, blend(over, over)),
        ("straight-alpha", ColorWriteMask::ALPHA, blend(over, over)),
        ("straight-but-green", NO_GREEN, blend(over, over)),
        ("premultiplied", ALL, blend(one_over, one_over)),
        ("alpha-kept", ALL, blend(over, keep)),
        (
            "added",
            ALL,
            blend((F::SourceAlpha, F::One, O::Add), (F::One, F::One, O::Add)),
        ),
        (
            "by-the-destinations-alpha",
            ALL,
            blend(
                (F::DestinationAlpha, F::OneMinusSourceAlpha, O::Add),
                (F::DestinationAlpha, F::Zero, O::Add),
            ),
        ),
        (
            "by-one-minus-the-destinations-alpha",
            ALL,
            blend(
                (F::OneMinusDestinationAlpha, F::DestinationAlpha, O::Add),
                (F::One, F::Zero, O::Add),
            ),
        ),
        (
            "taken-away",
            ALL,
            blend((F::SourceAlpha, F::One, O::ReverseSubtract), keep),
        ),
        (
            "smaller",
            ALL,
            blend((F::One, F::One, O::Min), (F::One, F::One, O::Max)),
        ),
        (
            "larger",
            ALL,
            blend((F::One, F::One, O::Max), (F::One, F::One, O::Min)),
        ),
    ]
}

/// The steps that draw `values` over rows of `SIDE` texels of `samples` samples.
fn drawing(
    b: &mut Bench<'_>,
    pipeline: Handle,
    values: &[f32],
    samples: u32,
) -> Result<Vec<RenderStep>, Abort> {
    let values = b.floats(values)?;
    let extent = b.buffer(&shape(SIDE, samples))?;
    Ok(vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::fragment_buffer(values, 0),
        RenderStep::fragment_buffer(extent, 1),
    ])
}

/// A target of `format` holding `texels`, which a copy fills.
fn filled(b: &mut Bench<'_>, spec: &TargetSpec, texels: &[u8]) -> Result<Handle, Abort> {
    let texture = b.target(spec)?;
    let from = b.buffer(texels)?;
    b.render(&[RenderWork::WriteTexture {
        from,
        offset: 0,
        row_pitch: SIDE * 4 * element(spec.format).size(),
        size: SIZE,
        texture,
    }])?;
    Ok(texture)
}

/// The colour a clear gives: a value of picture 9 a channel, and an alpha that is none of them.
fn cleared(format: PixelFormat) -> [f64; 4] {
    let [r, g, b] = [0, 1, 2].map(|channel| f64::from(value(format, (9, 16), 3, channel)));
    [r, g, b, 0.25]
}

fn rows(b: &mut Bench<'_>, format: PixelFormat) {
    let held = element(format);
    let plain = TargetSpec::read(format, SIZE);
    for (name, draws) in [("cleared", false), ("cleared-and-drawn", true)] {
        b.row(name, |b| {
            let target = b.target(&plain)?;
            let mut steps = Vec::new();
            if draws {
                let colors = [Some(ColorState::new(format))];
                let spec = RenderPipelineSpec::new(VERTEX, FILL_FLOAT, &colors);
                let pipeline = b.pipeline(FILLS, &spec)?;
                steps = drawing(b, pipeline, &drawn(format, (2, 4), SIDE * SIDE), 1)?;
                steps.push(RenderStep::Scissor(ScissorBox::new(0, 0, DRAWN, 8)));
                steps.push(RenderStep::triangle());
            }
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, cleared(format))]);
            b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
            b.shows_texels("texels", target, SIZE, held, 4)
        });
    }
    // Metal blends no `RGBX32Float`: its validation refuses the state.
    let blends = format != PixelFormat::RGBX32Float;
    for (name, mask, blend) in states() {
        if blend.is_none() || blends {
            b.row(name, |b| over_a_copy(b, format, (mask, blend), X::Green));
        }
    }
    b.row("stored-beside-another-x", |b| {
        over_a_copy(b, format, (ColorWriteMask::ALL, None), X::Other)
    });
    b.row("resolved", |b| resolved(b, format, false));
    if blends {
        b.row("blended-and-resolved", |b| resolved(b, format, true));
    }
    b.row("levels-of-a-drawn-one", |b| levels(b, format, false));
    b.row("levels-of-a-copied-one", |b| levels(b, format, true));
    let whole = match format {
        PixelFormat::RGBX8Unorm => "pfx_fetch_read_half",
        _ => "pfx_fetch_read",
    };
    for (name, from, entry) in [
        ("read-after-a-clear", From::Clear, whole),
        ("read-after-a-copy", From::Copy, whole),
        ("read-after-a-draw", From::Draw, whole),
        ("read-as-half", From::Copy, "pfx_fetch_read_half"),
    ] {
        b.row(name, |b| read(b, format, from, entry));
    }
}

/// A draw under a write mask and a blend over texels a copy filled, but for the last two columns.
fn over_a_copy(
    b: &mut Bench<'_>,
    format: PixelFormat,
    (mask, blend): (ColorWriteMask, Option<Blend>),
    x: X,
) -> Result<(), Abort> {
    let mut state = ColorState::new(format).masked(mask);
    if let Some(blend) = blend {
        state = state.blended(blend);
    }
    let colors = [Some(state)];
    let spec = RenderPipelineSpec::new(VERTEX, FILL_FLOAT, &colors);
    let pipeline = b.pipeline(FILLS, &spec)?;
    let texels = copied(format, x, |at| under(format, at));
    let target = filled(b, &TargetSpec::read(format, SIZE), &texels)?;
    let mut steps = drawing(b, pipeline, &drawn(format, (2, 4), SIDE * SIDE), 1)?;
    steps.push(RenderStep::Scissor(ScissorBox::new(0, 0, DRAWN, 8)));
    steps.push(RenderStep::triangle());
    let pass = RenderPass::clearing(vec![PassColor::loaded(target)]);
    b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
    b.shows_texels("texels", target, SIZE, element(format), 4)
}

/// Four samples a pixel, each its own value, over a clear, resolved.
fn resolved(b: &mut Bench<'_>, format: PixelFormat, blended: bool) -> Result<(), Abort> {
    const SAMPLES: u32 = 4;
    let mut state = ColorState::new(format);
    if blended {
        use BlendFactor as F;
        let over = (F::SourceAlpha, F::OneMinusSourceAlpha, BlendOperation::Add);
        state = state.blended(Blend::separate(over, over));
    }
    let colors = [Some(state)];
    let spec = RenderPipelineSpec::new(VERTEX, FILL_FLOAT, &colors).multisampled(SAMPLES);
    let pipeline = b.pipeline(FILLS, &spec)?;
    let many = b.target(&TargetSpec::plain(format, SIZE).multisampled(SAMPLES))?;
    let one = b.target(&TargetSpec::read(format, SIZE))?;
    let values = drawn(format, (3, 16), SIDE * SIDE * SAMPLES);
    let mut steps = drawing(b, pipeline, &values, SAMPLES)?;
    steps.push(RenderStep::Scissor(ScissorBox::new(0, 0, DRAWN, 8)));
    steps.push(RenderStep::triangle());
    let color = PassColor::cleared(many, cleared(format))
        .resolving(one)
        .stored(StoreAction::MultisampleResolve);
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![color]).drawing(steps),
    )])?;
    b.shows_texels("texels", one, SIZE, element(format), 4)
}

/// The levels made of one drawn, or the first of those made of one a copy filled.
fn levels(b: &mut Bench<'_>, format: PixelFormat, by_copy: bool) -> Result<(), Abort> {
    const LEVELS: u32 = 4;
    let shown = if by_copy { 2 } else { LEVELS };
    // A quarter of a quarter of a quarter of each is a value of the format again.
    let texel = |at: u32| {
        [0, 1, 2].map(|channel| {
            let part = (at + at / SIDE * 2 + at / 5 + channel) % 4;
            match format {
                PixelFormat::RGBX8Unorm => (64 * part) as f32 / 255.0,
                _ => part as f32,
            }
        })
    };
    let spec = TargetSpec::read(format, SIZE).shaped(TargetShape::chain(LEVELS));
    let texture = if by_copy {
        filled(b, &spec, &copied(format, X::Other, texel))?
    } else {
        let colors = [Some(ColorState::new(format))];
        let pipeline = b.pipeline(FILLS, &RenderPipelineSpec::new(VERTEX, FILL_FLOAT, &colors))?;
        let texture = b.target(&spec)?;
        let values: Vec<f32> = (0..SIDE * SIDE)
            .flat_map(|at| {
                let [r, g, b] = texel(at);
                [r, g, b, 0.5]
            })
            .collect();
        let mut steps = drawing(b, pipeline, &values, 1)?;
        steps.push(RenderStep::triangle());
        let pass = RenderPass::clearing(vec![PassColor::discarded(texture)]);
        b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
        texture
    };
    b.render(&[RenderWork::GenerateMipmaps(texture)])?;
    for level in 0..shown {
        let size = TargetShape::level_size(SIZE, level);
        let at = (ReadAt::new(level, 0), crate::render::Plane::Whole);
        let texels = b.texels_at(texture, at, size, element(format), 4)?;
        b.shows(
            &format!("level-{level}"),
            texels,
            element(format),
            size[0] * 4,
        );
    }
    Ok(())
}

/// What a target holds as a fragment function reads it.
enum From {
    Clear,
    Copy,
    /// A draw of the reading draw's own pass, over a clear.
    Draw,
}

/// What `entry` reads of the attachment that holds what `from` says.
fn read(b: &mut Bench<'_>, format: PixelFormat, from: From, entry: &str) -> Result<(), Abort> {
    let wide = ColorState::new(PixelFormat::RGBA32Float);
    let none = |state: ColorState| Some(state.masked(ColorWriteMask::NONE));
    let spec = TargetSpec::read(format, SIZE);
    let color = match from {
        From::Copy => {
            let texels = copied(format, X::Other, |at| under(format, at));
            PassColor::loaded(filled(b, &spec, &texels)?)
        }
        From::Clear | From::Draw => PassColor::cleared(b.target(&spec)?, cleared(format)),
    };
    let mut steps = Vec::new();
    if matches!(from, From::Draw) {
        let colors = [Some(ColorState::new(format)), none(wide)];
        let fill = RenderPipelineSpec::new("pfx_fetch_vertex", "pfx_fetch_fill", &colors);
        let fill = b.pipeline(FETCH, &fill)?;
        steps = drawing(b, fill, &drawn(format, (2, 4), SIDE * SIDE), 1)?;
        steps.push(RenderStep::triangle());
    }
    let colors = [none(ColorState::new(format)), Some(wide)];
    let reads = RenderPipelineSpec::new("pfx_fetch_vertex", entry, &colors);
    steps.push(RenderStep::Pipeline(b.pipeline(FETCH, &reads)?));
    steps.push(RenderStep::triangle());
    let answers = b.target(&TargetSpec::read(PixelFormat::RGBA32Float, SIZE))?;
    let pass = RenderPass::clearing(vec![color, PassColor::cleared(answers, [-7.0; 4])]);
    b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
    b.shows_texels("read", answers, SIZE, Element::F32, 4)
}
