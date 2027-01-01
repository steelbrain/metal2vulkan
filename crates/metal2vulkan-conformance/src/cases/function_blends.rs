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
//! - `alpha-blends-beside-other-colors`: `ARGB8Unorm`, `RGBX8Unorm` and `RGBX16Float`, whose images
//!   hold no alpha where Vulkan's blend looks for the source's, under the two source-overs, an
//!   addition of the source times its alpha and that alone, and `ARGB8Unorm` under a destination
//!   weighed by the blend color's alpha: at the same places.
//!
//! - `blends-no-vulkan-state-gives`: the same three formats under equations no Vulkan factor reads
//!   of their images: by the target's alpha, by one minus it and by the saturated source alpha, by
//!   another operation of the alpha than of the color, and by the encoder's blend color, alone and
//!   beside another target that reads it.
//!
//! - `two-plane-blends-in-the-function`: `RGB10A8_2P_XR10`, whose alpha lies in an image of its
//!   own, under equations of the color that weigh by the destination alpha, by the source's color,
//!   by the destination's either way about, by the encoder's blend color and that subtract the
//!   source, at attachment 0 and two of them at attachment 1 beside another. Its texels are read by
//!   a kernel, color and alpha.
//!
//! Each row draws twice over a cleared target, so the second draw blends what the first stored.
//! Each texel has a source of its own a draw, whose channels are thirds, or numbers of whole codes,
//! of which one draw of the two takes only 0 and 1 where they are factors. So every answer, the
//! first draw's among them, is a whole code but for the device's own `float`: a Radeon stores two
//! bytes of `ARGB8Unorm/under` a code below Metal's.
//! No row draws two fragments of one draw over each other: a device that reads the attachment
//! without an order among them blends the later over what stood before the earlier (the runtime's
//! known gaps).
//!
//! # Why this family is safe
//!
//! Two draws of one triangle a row, over 16 pixels, with no loop and every access inside its
//! buffer.

use crate::case::{Abort, Case, Handle};
use crate::degradation::Degradation;
use crate::render::{
    Blend, BlendColorChannels, ColorState, Dispatch, PassColor, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element::{F32, U16, U32, U8};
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
    // Row: none, core Metal
    let alphas = Scene::new("alpha-blends-beside-other-colors", alphas);
    const ALPHAS: &[Degradation] = &[
        Degradation::RotatedBlendRounding,
        Degradation::UnorderedFetchWithinDraw,
    ];
    // Row: none, core Metal
    let equations = Scene::new("blends-no-vulkan-state-gives", equations);
    let planes = Scene::new("two-plane-blends-in-the-function", planes);
    const PLANES: &[Degradation] = &[
        Degradation::ExtendedRangeBlend,
        Degradation::ExtendedRangeFetch,
        Degradation::UnorderedFetchWithinDraw,
    ];
    vec![
        Box::new(beside.announcing(EXTENDED)),
        Box::new(alphas.announcing(ALPHAS)),
        Box::new(equations.announcing(ALPHAS)),
        Box::new(planes.announcing(PLANES)),
    ]
}

const SIZE: [u32; 2] = [4, 4];

/// The clear of an `RGBA8Unorm` target: whole codes.
const PLAIN_UNDER: [f64; 4] = [0.2, 0.4, 0.6, 0.8];

/// The clear of every blended target: whole codes above the format's black, and a third.
const UNDER: [f64; 4] = [153.0 / 510.0, 90.0 / 510.0, 45.0 / 510.0, 1.0 / 3.0];

/// The clear of an `ARGB8Unorm` or `RGBX8Unorm` target: codes a ninth of which is whole.
const NINTHS_UNDER: [f64; 4] = [0.6, 45.0 / 255.0, 90.0 / 255.0, 0.6];

/// The clear of an `RGBX16Float` target: numbers a `half` holds with bits to spare.
const HALF_UNDER: [f64; 4] = [0.5, 1.25, 0.25, 0.5];

/// The clear of an `RGB10A8_2P_XR10` target: [`UNDER`]'s colors, opaque.
const OPAQUE_UNDER: [f64; 4] = [UNDER[0], UNDER[1], UNDER[2], 1.0];

/// The encoder's blend color of a draw into any target but an `RGBX16Float` one.
const BLEND_COLOR: [f32; 4] = [1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 1.0];

/// The encoder's blend color of a draw into an `RGBX16Float` target, whose products a `half` holds.
const FOURTHS_COLOR: [f32; 4] = [0.25, 0.5, 0.75, 0.5];

/// A blend of the family: a name, the color's equation and the alpha's, which adds, and its
/// sources.
#[derive(Clone, Copy)]
struct Mixing {
    name: &'static str,
    factors: [(BlendFactor, BlendFactor); 2],
    operation: BlendOperation,
    sources: Sources,
}

impl Mixing {
    fn state(&self) -> Blend {
        let [(source, destination), (of_alpha, to_alpha)] = self.factors;
        Blend::separate(
            (source, destination, self.operation),
            (of_alpha, to_alpha, BlendOperation::Add),
        )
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
    /// Multiples of nine codes of a byte below 180, a third of which is whole.
    Ninths,
    /// Fourths up to two, and alphas of fourths up to one.
    Fourths,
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
            Colors::Fourths if channel == 3 => match whole {
                true => (lot % 2) as f32,
                false => (lot % 5) as f32 / 4.0,
            },
            Colors::Fourths => ((lot >> 3) % 9) as f32 / 4.0,
            _ if channel == 3 => thirds / 3.0,
            Colors::Ninths => (9 * ((lot >> 3) % 20)) as f32 / 255.0,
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
    operation: BlendOperation::Add,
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
    operation: BlendOperation::Add,
    sources: Sources {
        seed: 670,
        colors: Colors::Codes { of: 3, less: 0 },
    },
};

const SCREEN: Mixing = Mixing {
    name: "screen",
    factors: [(BlendFactor::One, BlendFactor::OneMinusSourceColor); 2],
    operation: BlendOperation::Add,
    sources: Sources {
        seed: 37,
        colors: Colors::Thirds { past: false },
    },
};

const MULTIPLY: Mixing = Mixing {
    name: "multiply",
    factors: [(BlendFactor::Zero, BlendFactor::SourceColor); 2],
    operation: BlendOperation::Add,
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
        let of = |wanted| (targets.iter().flatten()).any(|&(format, _)| format == wanted);
        let by_constant = [PixelFormat::RGB10A82PXR10, PixelFormat::ARGB8Unorm];
        if of(PixelFormat::RGBX16Float) {
            let color = BlendColorChannels::new(FOURTHS_COLOR);
            steps.push(RenderStep::BlendColor(color));
        } else if by_constant.into_iter().any(of) || of(PixelFormat::RGBX8Unorm) {
            steps.push(RenderStep::BlendColor(BlendColorChannels::new(BLEND_COLOR)));
        }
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
            let made = b.target(&match format(target) {
                format @ PixelFormat::RGB10A82PXR10 => TargetSpec::read(format, SIZE),
                format => TargetSpec::plain(format, SIZE),
            })?;
            into.push((made, format(target)));
        }
        let cleared = into.iter().map(|&(target, format)| match format {
            PixelFormat::RGBA8Unorm => PassColor::cleared(target, PLAIN_UNDER),
            PixelFormat::RGB10A82PXR10 => PassColor::cleared(target, OPAQUE_UNDER),
            PixelFormat::ARGB8Unorm | PixelFormat::RGBX8Unorm => {
                PassColor::cleared(target, NINTHS_UNDER)
            }
            PixelFormat::RGBX16Float => PassColor::cleared(target, HALF_UNDER),
            _ => PassColor::cleared(target, UNDER),
        });
        let pass = RenderPass::clearing(cleared.collect()).drawing(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        for (name, (target, format)) in ["color-0", "color-1"].into_iter().zip(into) {
            if format == PixelFormat::RGB10A82PXR10 {
                shows_planes(b, name, target)?;
                continue;
            }
            let (element, lanes) = match format {
                PixelFormat::BGRA10XR | PixelFormat::RGBX16Float => (U16, 4),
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

/// The places of [`beside`] under the blends whose source's alpha no image of these formats holds
/// where Vulkan's blend looks for it.
fn alphas(b: &mut Bench<'_>) {
    use BlendFactor as F;
    use PixelFormat::{ARGB8Unorm, RGBX16Float, RGBX8Unorm};
    let mixing = |name, seed, destination| Mixing {
        name,
        factors: [(F::SourceAlpha, destination); 2],
        operation: BlendOperation::Add,
        sources: Sources {
            seed,
            colors: Colors::Ninths,
        },
    };
    let added = mixing("added-by-alpha", 91, F::One);
    let alone = mixing("times-alpha", 407, F::Zero);
    let by_constant = mixing("over-a-constant", 1210, F::OneMinusBlendAlpha);
    for (format, colors) in [
        (ARGB8Unorm, Colors::Ninths),
        (RGBX8Unorm, Colors::Ninths),
        (RGBX16Float, Colors::Fourths),
    ] {
        let of = |mixing: Mixing| Some((format, from(mixing.name, mixing, colors)));
        let mut row = |mixing: Mixing, place: &str, writes, targets| {
            row(
                b,
                &format!("{format:?}/{}/{place}", mixing.name),
                writes,
                targets,
            );
        };
        let mut second = vec![OVER, STRAIGHT, added, alone];
        if format == ARGB8Unorm {
            second.push(by_constant);
        }
        for mixing in second {
            row(mixing, "second-of-two", WRITES_BOTH, [None, of(mixing)]);
        }
        row(OVER, "first-of-two", WRITES_BOTH, [of(OVER), None]);
        row(OVER, "second-alone", WRITES_1, [None, of(OVER)]);
        row(OVER, "first-alone", WRITES_0, [of(OVER), None]);
        let two = [of(STRAIGHT), of(OVER)];
        row(OVER, "both-of-its-format", WRITES_BOTH, two);
    }
}

/// Equations of the color that weigh by what no Vulkan factor reads of these images.
fn equations(b: &mut Bench<'_>) {
    use BlendFactor as F;
    use PixelFormat::{ARGB8Unorm, RGBA8Unorm, RGBX16Float, RGBX8Unorm};
    let ninths = Colors::Ninths;
    let mixing = |name, seed, factors, colors| Mixing {
        name,
        factors: [factors; 2],
        operation: BlendOperation::Add,
        sources: Sources { seed, colors },
    };
    let saturated = (F::SourceAlphaSaturated, F::One);
    let fade = (F::BlendColor, F::OneMinusBlendColor);
    let largest = Mixing {
        operation: BlendOperation::Max,
        ..mixing("largest-of-colors", 811, (F::One, F::One), ninths)
    };
    let faded = mixing("faded", 58, fade, ninths);
    for mixing in [
        mixing("by-its-alpha", 19, (F::DestinationAlpha, F::Zero), ninths),
        mixing("under", 233, (F::OneMinusDestinationAlpha, F::One), ninths),
        mixing("saturated", 377, saturated, ninths),
        largest,
    ] {
        let name = format!("ARGB8Unorm/{}", mixing.name);
        row(b, &name, WRITES_0, [Some((ARGB8Unorm, mixing)), None]);
    }
    let two = [ARGB8Unorm, RGBA8Unorm].map(|format| Some((format, faded)));
    row(b, "ARGB8Unorm/faded/beside-a-fade", WRITES_BOTH, two);
    for (format, colors) in [(RGBX8Unorm, ninths), (RGBX16Float, Colors::Fourths)] {
        let faded = Some((format, from("faded", faded, colors)));
        for (place, writes, targets) in [
            ("first-alone", WRITES_0, [faded, None]),
            ("second-of-two", WRITES_BOTH, [None, faded]),
        ] {
            row(b, &format!("{format:?}/faded/{place}"), writes, targets);
        }
    }
    let floats = mixing("saturated", 377, saturated, Colors::Fourths);
    let into = [Some((RGBX16Float, floats)), None];
    row(b, "RGBX16Float/saturated", WRITES_0, into);
}

/// Emit at `name` what a kernel reads of each texel of `target`, whose color and alpha lie in two
/// images: four floats.
fn shows_planes(b: &mut Bench<'_>, name: &str, target: Handle) -> Result<(), Abort> {
    let length = (SIZE[0] * SIZE[1] * 16) as usize;
    let pipeline = b.kernel("engine/xr_two_planes", "xr2p_read_float")?;
    let width = b.words(&[SIZE[0]])?;
    let into = b.zeroed(length)?;
    b.render(&[RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers: vec![(into, 0), (width, 0)],
        textures: vec![target],
        grid: [SIZE[0], SIZE[1], 1],
        threads: [1, 1, 1],
    })])?;
    let texels = b.read(into, length)?;
    b.shows(name, texels, F32, SIZE[0] * 4);
    Ok(())
}

fn planes(b: &mut Bench<'_>) {
    use BlendFactor as F;
    use BlendOperation as O;
    const TWO: PixelFormat = PixelFormat::RGB10A82PXR10;
    const CODES: Colors = Colors::Codes { of: 9, less: 63 };
    const THIRDS: Colors = Colors::Thirds { past: true };
    // The alpha is stored as it is but under the first.
    let source_in = Mixing {
        name: "source-in",
        factors: [(F::DestinationAlpha, F::Zero); 2],
        operation: O::Add,
        sources: Sources {
            seed: 2219,
            colors: CODES,
        },
    };
    let mixing = |name, color, seed, colors| Mixing {
        name,
        factors: [color, (F::One, F::Zero)],
        operation: O::Add,
        sources: Sources { seed, colors },
    };
    let screen = mixing("screen", (F::One, F::OneMinusSourceColor), 2376, THIRDS);
    let subtracted = Mixing {
        operation: O::ReverseSubtract,
        ..mixing("subtracted", (F::One, F::One), 2163, CODES)
    };
    for mixing in [
        source_in,
        mixing(
            "source-atop",
            (F::DestinationAlpha, F::OneMinusSourceAlpha),
            274,
            CODES,
        ),
        mixing(
            "destination-over",
            (F::OneMinusDestinationAlpha, F::One),
            1489,
            CODES,
        ),
        mixing(
            "xor",
            (F::OneMinusDestinationAlpha, F::OneMinusSourceAlpha),
            2976,
            CODES,
        ),
        mixing("saturated", (F::SourceAlphaSaturated, F::One), 789, CODES),
        screen,
        mixing(
            "by-the-destination",
            (F::DestinationColor, F::OneMinusSourceAlpha),
            2229,
            THIRDS,
        ),
        mixing(
            "by-its-inverse",
            (F::OneMinusDestinationColor, F::One),
            2376,
            THIRDS,
        ),
        subtracted,
        mixing("fade", (F::BlendColor, F::OneMinusBlendColor), 2033, CODES),
    ] {
        row(b, mixing.name, WRITES_0, [Some((TWO, mixing)), None]);
    }
    for mixing in [source_in, screen] {
        let name = format!("{}/second-of-two", mixing.name);
        row(b, &name, WRITES_BOTH, [None, Some((TWO, mixing))]);
    }
}
