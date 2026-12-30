//! Blends whose equation no Vulkan blend state gives for the attachment, which the runtime's
//! fragment functions compute: the codes they store.
//!
//! - `extended-blends-beside-other-colors`: `BGRA10_XR` under the two source-overs, screen and
//!   multiply and `BGR10_XR` under the last two, whose destination factor Vulkan can read from a
//!   second output of the function at attachment 0 alone, and only where the function writes no
//!   other: at attachment 1 beside a written `RGBA8Unorm` one and beside an attached one the
//!   function does not write, at attachment 0 beside a written one, both formats beside each other,
//!   and at attachment 0 of a function that writes it alone beside an attached one, where Vulkan
//!   blends.
//!
//! Each row draws twice over a cleared target, so the second draw blends what the first stored.
//! Each texel has a source of its own a draw, whose channels are thirds, or numbers of whole codes,
//! of which one draw of the two takes only 0 and 1 where they are factors. So every answer, the
//! first draw's among them, is a whole code, and nothing rests on how a GPU or Metal's tile rounds.
//!
//! # Why this family is safe
//!
//! Two draws of one triangle a row, over 16 pixels, with no loop and every access inside its
//! buffer.

use crate::case::{Abort, Case};
use crate::degradation::Degradation;
use crate::render::{
    Blend, ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element::{U16, U32, U8};
use metal2vulkan::metal::{BlendFactor, BlendOperation, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    const EXTENDED: &[Degradation] = &[
        Degradation::ExtendedRangeBlend,
        Degradation::ExtendedRangeBlendWindow,
        Degradation::ExtendedRangeFetch,
        Degradation::UnorderedFetchWithinDraw,
    ];
    // Row: core Metal
    let beside = Scene::new("extended-blends-beside-other-colors", beside);
    vec![Box::new(beside.announcing(EXTENDED))]
}

const SIZE: [u32; 2] = [4, 4];

/// The clear of an `RGBA8Unorm` target: whole codes.
const PLAIN_UNDER: [f64; 4] = [0.2, 0.4, 0.6, 0.8];

/// The clear of every blended target: whole codes above the format's black, and a third.
const UNDER: [f64; 4] = [153.0 / 510.0, 90.0 / 510.0, 45.0 / 510.0, 1.0 / 3.0];

/// A blend of the family: a name, the color's equation and the alpha's, added, and its sources.
#[derive(Clone, Copy)]
struct Mixing {
    name: &'static str,
    factors: [(BlendFactor, BlendFactor); 2],
    sources: Sources,
}

impl Mixing {
    fn state(&self) -> Blend {
        let [color, alpha] = (self.factors).map(|(of, to)| (of, to, BlendOperation::Add));
        Blend::separate(color, alpha)
    }
}

/// The sources of a blend, drawn by `seed`. The alphas are thirds.
#[derive(Clone, Copy)]
struct Sources {
    seed: u32,
    colors: Colors,
}

/// The colors of a blend's sources.
#[derive(Clone, Copy)]
enum Colors {
    /// Thirds, from minus a third where `past`.
    Thirds { past: bool },
    /// The values of codes, multiples of `of` below 180 and less `less` of them, counted from the
    /// format's black.
    Codes { of: u32, less: u16 },
}

impl Sources {
    /// The two draws' sources, a color a texel.
    fn draws(self) -> [Vec<f32>; 2] {
        [0, 1].map(|draw| {
            (0..SIZE[0] * SIZE[1])
                .flat_map(|at| (0..4).map(move |channel| self.channel(at, channel, draw)))
                .collect()
        })
    }

    fn channel(self, at: u32, channel: u32, draw: u32) -> f32 {
        let place = at * 4 + channel + 64 * draw + self.seed + 1;
        let lot = place.wrapping_mul(0x9e37_79b9) >> 16;
        // One draw of a texel's two weighs by 0 and 1 alone, so its products are whole codes.
        let whole = (at + draw).is_multiple_of(2);
        let thirds = if whole { lot % 2 * 3 } else { lot % 4 };
        let thirds = thirds as f32;
        match self.colors {
            _ if channel == 3 => thirds / 3.0,
            Colors::Thirds { past } => (thirds - f32::from(u8::from(past && !whole))) / 3.0,
            Colors::Codes { of, less } => {
                let code = of * ((lot >> 3) % (180 / of));
                (code as f32 - f32::from(less)) / 510.0
            }
        }
    }
}

const OVER: Mixing = Mixing {
    name: "over",
    factors: [(BlendFactor::One, BlendFactor::OneMinusSourceAlpha); 2],
    sources: Sources {
        seed: 14,
        colors: Colors::Codes { of: 3, less: 0 },
    },
};

const STRAIGHT: Mixing = Mixing {
    name: "straight-over",
    factors: [
        (BlendFactor::SourceAlpha, BlendFactor::OneMinusSourceAlpha),
        (BlendFactor::One, BlendFactor::OneMinusSourceAlpha),
    ],
    sources: Sources {
        seed: 670,
        colors: Colors::Codes { of: 3, less: 0 },
    },
};

const SCREEN: Mixing = Mixing {
    name: "screen",
    factors: [(BlendFactor::One, BlendFactor::OneMinusSourceColor); 2],
    sources: Sources {
        seed: 37,
        colors: Colors::Thirds { past: false },
    },
};

const MULTIPLY: Mixing = Mixing {
    name: "multiply",
    factors: [(BlendFactor::Zero, BlendFactor::SourceColor); 2],
    sources: Sources {
        seed: 250,
        colors: Colors::Thirds { past: false },
    },
};

/// `mixing`, named `name`, from sources of `colors`.
const fn from(name: &'static str, mixing: Mixing, colors: Colors) -> Mixing {
    let seed = mixing.sources.seed;
    Mixing {
        name,
        sources: Sources { seed, colors },
        ..mixing
    }
}

const WRITES_BOTH: (&str, [&str; 2]) = ("engine/rt6_pair", ["rt6_pair_vertex", "rt6_pair_two"]);
const WRITES_1: (&str, [&str; 2]) = ("engine/rt6_pair", ["rt6_pair_vertex", "rt6_pair_second"]);
const WRITES_0: (&str, [&str; 2]) = (
    "engine/rt6_samples",
    ["rt6_fill_vertex", "rt6_fill_rgba32float"],
);

/// Row `name`: `mixings` into attachments 0 and 1, each the format of `formats` at its place, or
/// `RGBA8Unorm` unblended where there is no mixing, by a function of a fixture that takes
/// attachment 0's colors in buffer 0 and attachment 1's in buffer 2.
fn row(
    b: &mut Bench<'_>,
    name: &str,
    (fixture, [vertex, fragment]): (&'static str, [&'static str; 2]),
    targets: [Option<(PixelFormat, Mixing)>; 2],
) {
    b.row(name, |b| {
        let format = |target: Option<(PixelFormat, Mixing)>| match target {
            Some((format, _)) => format,
            None => PixelFormat::RGBA8Unorm,
        };
        let colors = targets.map(|target| {
            let state = ColorState::new(format(target));
            Some(match target {
                Some((_, mixing)) => state.blended(mixing.state()),
                None => state,
            })
        });
        let spec = RenderPipelineSpec::new(vertex, fragment, &colors);
        let mut steps = vec![RenderStep::Pipeline(b.pipeline(fixture, &spec)?)];
        // The width of a row of colors, and the one sample of a pixel.
        steps.push(RenderStep::fragment_buffer(b.words(&[SIZE[0], 1])?, 1));
        let sources = targets.map(|target| target.map_or(SCREEN, |(_, mixing)| mixing).sources);
        let [zeros, ones] = sources.map(Sources::draws);
        // A function that writes one of the two has the buffer of that one alone.
        let writes = [fragment != WRITES_1.1[1], fragment != WRITES_0.1[1]];
        for (zeros, ones) in zeros.iter().zip(&ones) {
            for (at, colors) in [(0, zeros), (2, ones)] {
                if writes[at as usize / 2] {
                    steps.push(RenderStep::fragment_buffer(b.floats(colors)?, at));
                }
            }
            steps.push(draw(PrimitiveType::Triangle, 3));
        }
        let mut into = Vec::new();
        for target in targets {
            let made = b.target(&TargetSpec::plain(format(target), SIZE))?;
            into.push((made, format(target)));
        }
        let cleared = into.iter().map(|&(target, format)| match format {
            PixelFormat::RGBA8Unorm => PassColor::cleared(target, PLAIN_UNDER),
            _ => PassColor::cleared(target, UNDER),
        });
        let pass = RenderPass::clearing(cleared.collect()).drawing(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        for (name, (target, format)) in ["color-0", "color-1"].into_iter().zip(into) {
            let (element, lanes) = match format {
                PixelFormat::BGRA10XR => (U16, 4),
                PixelFormat::BGR10XR => (U32, 1),
                _ => (U8, 4),
            };
            b.shows_texels(name, target, SIZE, element, lanes)?;
        }
        Ok::<(), Abort>(())
    });
}

fn beside(b: &mut Bench<'_>) {
    use PixelFormat::{BGR10XR, BGRA10XR};
    for (format, mixing) in [
        (BGRA10XR, OVER),
        (
            BGRA10XR,
            from("over-past", OVER, Colors::Codes { of: 3, less: 60 }),
        ),
        (BGRA10XR, STRAIGHT),
        (BGRA10XR, SCREEN),
        (BGRA10XR, MULTIPLY),
        (BGR10XR, SCREEN),
        (
            BGR10XR,
            from("screen-past", SCREEN, Colors::Thirds { past: true }),
        ),
        (BGR10XR, MULTIPLY),
    ] {
        let name = format!("{format:?}/{}/second-of-two", mixing.name);
        row(b, &name, WRITES_BOTH, [None, Some((format, mixing))]);
    }
    for (format, mixing) in [(BGRA10XR, OVER), (BGR10XR, SCREEN)] {
        let blended = Some((format, mixing));
        for (place, writes, targets) in [
            ("first-of-two", WRITES_BOTH, [blended, None]),
            ("second-alone", WRITES_1, [None, blended]),
            ("first-alone", WRITES_0, [blended, None]),
        ] {
            let name = format!("{format:?}/{}/{place}", mixing.name);
            row(b, &name, writes, targets);
        }
    }
    let both = [Some((BGRA10XR, OVER)), Some((BGR10XR, SCREEN))];
    row(b, "both-extended", WRITES_BOTH, both);
}
