//! Blends whose alpha the runtime hands Vulkan's as a second output, beside colour attachments the
//! function does not write.
//!
//! - `second-outputs-beside-other-colors`: source-over into `ARGB8Unorm`, `RGBX8Unorm`,
//!   `RGBX16Float` and `BGRA10XR` at attachment 0, whose images hold no alpha where Vulkan's blend
//!   looks for it, alone and beside attachments the function does not write: one at 1, one there
//!   whose own write mask is empty, one at 2 with none at 1, and both. Each row reads every
//!   attachment back: those the function does not write keep the clear. (`RGBX32Float` is not
//!   blendable in Metal: its validation layer refuses the pipeline.)
//!
//! A program's own second output (`[[index(1)]]`) has no row beside another attachment: Metal's
//! validation layer refuses its pipeline ("Dual source blending is used in combination with
//! multiple render targets").
//!
//! Each row draws once over a cleared target. The outputs and the clears are whole codes of the
//! normalized and extended formats and numbers a half holds, and no answer lies near a tie of two,
//! so nothing rests on how a GPU or Metal's tile rounds.
//!
//! # Why this family is safe
//!
//! One draw of one triangle a row, over 16 pixels, with no loop and every access inside its buffer.

use crate::case::{Abort, Case};
use crate::degradation::Degradation;
use crate::render::{
    Blend, ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element::{self, U16, U32, U8};
use metal2vulkan::metal::{BlendFactor, ColorWriteMask, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    // Row: none, core Metal
    let seconds = Scene::new("second-outputs-beside-other-colors", seconds);
    vec![Box::new(seconds.announcing(&[
        Degradation::ExtendedRangeBlend,
        Degradation::RotatedBlendRounding,
    ]))]
}

const SIZE: [u32; 2] = [4, 4];

/// The clear of an attachment the function does not write, of another format than its own: whole
/// codes of `RGBA8Unorm`.
const PLAIN_UNDER: [f64; 4] = [0.2, 0.4, 0.6, 0.8];

/// Where the attachments a function does not write lie beside its own, which is of `format`.
fn others(format: PixelFormat) -> [(&'static str, [Option<ColorState>; 2]); 6] {
    let of = |format| Some(ColorState::new(format));
    let (plain, number) = (of(PixelFormat::RGBA8Unorm), of(PixelFormat::R32Float));
    let masked = plain.map(|state| state.masked(ColorWriteMask::NONE));
    [
        ("alone", [None, None]),
        ("beside-one", [plain, None]),
        ("beside-one-masked", [masked, None]),
        ("beside-one-of-its-format", [of(format), None]),
        ("beside-one-at-two", [None, number]),
        ("beside-two", [number, plain]),
    ]
}

/// How a target's texels are read: the element, and those of a texel.
fn read_as(format: PixelFormat) -> (Element, u32) {
    use PixelFormat as P;
    match format {
        P::RGBA8Unorm | P::ARGB8Unorm | P::RGBX8Unorm => (U8, 4),
        P::RGBX16Float | P::BGRA10XR => (U16, 4),
        _ => (U32, 1),
    }
}

/// Row `name`: `qt_one` draws `source` once into `state`'s format, cleared to `under`, beside
/// attachments of `others` it does not write.
fn beside_unwritten(
    b: &mut Bench<'_>,
    name: &str,
    (source, under): (&[f32; 4], [f64; 4]),
    (format, blend): (PixelFormat, Blend),
    others: [Option<ColorState>; 2],
) {
    b.row(name, |b| {
        let [one, two] = others;
        let colors = [Some(ColorState::new(format).blended(blend)), one, two];
        let spec = RenderPipelineSpec::new("qt_covers", "qt_one", &colors);
        let pipeline = b.pipeline("shader_programs/quiet_texels", &spec)?;
        let source = b.floats(source)?;
        let mut targets = vec![(b.target(&TargetSpec::plain(format, SIZE))?, format)];
        let mut colors = vec![PassColor::cleared(targets[0].0, under)];
        for other in others {
            colors.push(match other {
                Some(state) => {
                    let other = b.target(&TargetSpec::plain(state.format, SIZE))?;
                    targets.push((other, state.format));
                    let clear = if state.format == format {
                        under
                    } else {
                        PLAIN_UNDER
                    };
                    PassColor::cleared(other, clear)
                }
                None => PassColor::none(),
            });
        }
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::fragment_buffer(source, 0),
            draw(PrimitiveType::Triangle, 3),
        ];
        let pass = RenderPass::clearing(colors).drawing(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        for (at, (target, format)) in targets.into_iter().enumerate() {
            let (element, lanes) = read_as(format);
            b.shows_texels(&format!("target-{at}"), target, SIZE, element, lanes)?;
        }
        Ok::<(), Abort>(())
    });
}

fn seconds(b: &mut Bench<'_>) {
    use BlendFactor as F;
    use PixelFormat::{ARGB8Unorm, RGBX16Float, RGBX8Unorm, BGRA10XR};
    // A code of `BGRA10XR` is 384 + 510 times its value.
    let codes = |codes: [f64; 4]| codes.map(|code| code / 510.0);
    let over = Blend::added(F::SourceAlpha, F::OneMinusSourceAlpha);
    let eighths = ([0.6, 0.2, 0.4, 1.0 / 3.0], [0.6, 0.0, 0.2, 1.0 / 3.0]);
    let floats = ([0.5, 0.25, 0.75, 0.125], [0.25, 0.5, 0.0, 0.5]);
    let extended = (
        codes([600.0, -200.0, 100.0, 153.0]),
        codes([-80.0, 400.0, 40.0, 255.0]),
    );
    for (format, (under, source)) in [
        (ARGB8Unorm, eighths),
        (RGBX8Unorm, eighths),
        (RGBX16Float, floats),
        (BGRA10XR, extended),
    ] {
        let source = source.map(|channel: f64| channel as f32);
        for (place, others) in others(format) {
            let name = format!("{format:?}/{place}");
            beside_unwritten(b, &name, (&source, under), (format, over), others);
        }
    }
}
