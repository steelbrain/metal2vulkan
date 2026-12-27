//! What a value no code stands for becomes in a normalized format: a NaN, an infinity, a value past
//! the format's range, a denormal.
//!
//! The kernels' store of such a value to a normalized texture is [`super::norm_storage_writes`]'s.
//! Here the same values go the two other ways a program has to a normalized code, and one beside
//! them:
//!
//! - a **colour attachment**, a case a format (`norm-specials-target-*`): one triangle over a target
//!   of `TEXELS` texels, whose fragment function returns texel `x`'s value whole;
//! - a **pack** (`norm-specials-packs`): `pack_float_to_*` and `pack_half_to_*` of the same values to
//!   four signed and unsigned formats, a site a function;
//! - `fract` and `floor` of the normal ones and the infinities, in the same dispatch: Metal states no
//!   bits of a NaN and leaves a denormal to the device.
//!
//! Every channel of a texel takes a special of its own, so each stands beside finite channels as
//! well as beside another special (`specials`). None lies between two codes: a value there
//! rounds by the device's own rule. The compare is exact.
//!
//! The owned fixture `forms/norm_specials` reads each value's bits from a buffer, so no compiler folds
//! one. Nothing here can fault a GPU: one triangle, or one dispatch of `TEXELS` threads, no loop.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Bindings, Case, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::replay::notice_allowance;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::PixelFormat;

const FIXTURE: Fixture = Fixture::new("forms/norm_specials");
const VERTEX: &str = "norm_specials_vertex";
const FRAGMENT: &str = "norm_specials_fragment";
const KERNEL: &str = "norm_specials_words";

/// The values, and so the texels of a target's one row and the threads of the dispatch.
const TEXELS: u32 = 16;

/// Each special's `float`.
const FLOATS: [u32; TEXELS as usize] = [
    0x7fc0_0000, // quiet NaN
    0xffc0_0000, // the same, negative
    0x7f80_0001, // a signalling NaN
    0xffab_cdef, // a negative signalling NaN with a payload
    0x7f80_0000, // infinity
    0xff80_0000, // -infinity
    0x7149_f2ca, // 1e30
    0xf149_f2ca, // -1e30
    0x3f80_0001, // the float after 1
    0xbf80_0001, // the float before -1
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x0000_0001, // the smallest denormal
    0x8000_0001, // the same, negative
    0x0000_0000, // 0
    0x8000_0000, // -0
];

/// Each special's `half`: the same class of value, and the largest finite half for 1e30.
const HALVES: [u16; TEXELS as usize] = [
    0x7e00, 0xfe00, 0x7c01, 0xfdab, 0x7c00, 0xfc00, 0x7bff, 0xfbff, 0x3c01, 0xbc01, 0x3c00, 0xbc00,
    0x0001, 0x8001, 0x0000, 0x8000,
];

/// The special channel `lane` of texel `at` takes: 5 is prime to 16, so each lane holds every
/// special once, and no texel holds one twice.
const fn special(at: usize, lane: usize) -> usize {
    (at + 5 * lane) % TEXELS as usize
}

/// The texels of `of`, four lanes each, as bytes.
fn specials<T: Copy, const N: usize>(of: [T; 16], bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    (0..TEXELS as usize)
        .flat_map(|at| (0..4).map(move |lane| special(at, lane)))
        .flat_map(|index| bytes(of[index]))
        .collect()
}

fn floats() -> Vec<u8> {
    specials(FLOATS, u32::to_le_bytes)
}

fn halves() -> Vec<u8> {
    specials(HALVES, u16::to_le_bytes)
}

/// What each of a thread's words holds, in their order.
const WORDS: [&str; 16] = [
    "pack-float-to-snorm4x8",
    "pack-half-to-snorm4x8",
    "pack-float-to-snorm2x16",
    "pack-half-to-snorm2x16",
    "pack-float-to-snorm10a2",
    "pack-half-to-snorm10a2",
    "pack-float-to-unorm4x8",
    "pack-half-to-unorm4x8",
    "pack-float-to-unorm10a2",
    "pack-half-to-unorm10a2",
    "pack-float-to-unorm565",
    "pack-half-to-unorm565",
    "fract-of-a-float",
    "fract-of-a-half",
    "floor-of-a-float",
    "floor-of-a-half",
];

/// The words that hold a pack, the first of [`WORDS`].
const PACKS: usize = 12;

/// The threads whose value is no NaN and no denormal, which `fract` and `floor` compare.
const ROUNDED: [usize; 10] = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15];

/// One case of the family.
pub struct NormSpecials {
    name: &'static str,
    /// The target's format, the bytes of a texel of it and how its bytes read; `None` for the
    /// packs.
    target: Option<(PixelFormat, u32, Element)>,
}

/// Every case of the family.
pub fn all() -> Vec<NormSpecials> {
    let target = |name, format, texel, element| NormSpecials {
        name,
        target: Some((format, texel, element)),
    };
    vec![
        target(
            "norm-specials-target-r8snorm",
            PixelFormat::R8Snorm,
            1,
            Element::U8,
        ),
        target(
            "norm-specials-target-rgba8snorm",
            PixelFormat::RGBA8Snorm,
            4,
            Element::U8,
        ),
        target(
            "norm-specials-target-rgba8unorm",
            PixelFormat::RGBA8Unorm,
            4,
            Element::U8,
        ),
        target(
            "norm-specials-target-rgba16snorm",
            PixelFormat::RGBA16Snorm,
            8,
            Element::U16,
        ),
        target(
            "norm-specials-target-rgba16unorm",
            PixelFormat::RGBA16Unorm,
            8,
            Element::U16,
        ),
        target(
            "norm-specials-target-rgb10a2unorm",
            PixelFormat::RGB10A2Unorm,
            4,
            Element::U32,
        ),
        NormSpecials {
            name: "norm-specials-packs",
            target: None,
        },
    ]
}

impl NormSpecials {
    fn spec(format: PixelFormat) -> TargetSpec {
        TargetSpec::plain(format, [TEXELS, 1]).shared()
    }

    /// Draw the values into a target of `format`, and its texels.
    fn drawn(
        side: &mut dyn Side,
        sites: &mut Sites,
        (format, texel, element): (PixelFormat, u32, Element),
    ) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let colors = [Some(ColorState::new(format))];
        let pipeline = RenderPipelineSpec::new(VERTEX, FRAGMENT, &colors);
        let pipeline = made(sites, "pipeline", side.render_pipeline(library, &pipeline))?;
        let target = made(sites, "target", side.target(&Self::spec(format)))?;
        let values = made(sites, "values", side.buffer(&floats()))?;
        let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.25; 4])]).drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::fragment_buffer(values, 0),
            RenderStep::triangle(),
        ]);
        let outcome = side.render(&[RenderWork::Pass(pass)]);
        let outcome = outcome.and_then(|outcome| match outcome.refusal(0) {
            Some(failure) => Err(failure.clone()),
            None => Ok(outcome),
        });
        call(sites, "status", outcome, |outcome| outcome.status.clone())?;
        let row = TEXELS * texel;
        let left = side.read_texture(target, [TEXELS, 1], row);
        let texels = call(sites, "read-back", left, |_| Value::Absent)?;
        let layout = ByteLayout::rows(1, element, row / element.size(), row, Gaps::Compared);
        sites.push(Node::leaf("texels", Observed::bytes(texels, layout)));
        Ok(())
    }

    /// Pack the values, and each function's words.
    fn packed(side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let pipeline = made(sites, "pipeline", side.compute_pipeline(library, KERNEL))?;
        let values = made(sites, "values", side.buffer(&floats()))?;
        let narrow = made(sites, "halves", side.buffer(&halves()))?;
        let length = WORDS.len() * 4 * TEXELS as usize;
        let words = made(sites, "words", side.buffer(&vec![0xab; length]))?;
        let command_buffer = side.dispatch_threads(
            pipeline,
            &Bindings::new(&[], &[values, narrow, words]),
            &[],
            [TEXELS, 1, 1],
            [TEXELS, 1, 1],
        );
        let command_buffer = made(sites, "dispatch", command_buffer)?;
        call(sites, "status", side.wait(command_buffer), Clone::clone)?;
        let left = side.read_buffer(words, 0, length);
        let left = call(sites, "read-back", left, |_| Value::Absent)?;
        for (at, name) in WORDS.iter().enumerate() {
            let column: Vec<u8> = (left.as_chunks::<4>().0.iter())
                .skip(at)
                .step_by(WORDS.len())
                .enumerate()
                .filter(|(thread, _)| at < PACKS || ROUNDED.contains(thread))
                .flat_map(|(_, word)| *word)
                .collect();
            let layout = ByteLayout::buffer(0, column.len() as u64, Element::U32);
            sites.push(Node::leaf(*name, Observed::bytes(column, layout)));
        }
        Ok(())
    }
}

impl Case for NormSpecials {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(match self.target {
            Some(_) => &[VERTEX, FRAGMENT],
            None => &[KERNEL],
        })
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes("values", &floats()));
        inputs.push(match self.target {
            Some((format, ..)) => Input::bytes("target", &Self::spec(format).words()),
            None => Input::bytes("halves", &halves()),
        });
        Ok(inputs)
    }

    fn allowances(&self) -> Vec<Allowance> {
        use PixelFormat::{R8Snorm, RGBA16Snorm, RGBA8Snorm};
        // A device whose signed normalized store keeps the least code says so.
        match self.target {
            Some((R8Snorm | RGBA8Snorm | RGBA16Snorm, ..)) => {
                vec![notice_allowance(Degradation::SnormMinimumKept.code())]
            }
            _ => Vec::new(),
        }
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match self.target {
            Some(target) => Self::drawn(side, sites, target),
            None => Self::packed(side, sites),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each lane takes every special once, and a texel takes no special twice.
    #[test]
    fn every_lane_takes_every_special() {
        for lane in 0..4 {
            let mut taken: Vec<usize> = (0..16).map(|at| special(at, lane)).collect();
            taken.sort_unstable();
            assert_eq!(taken, (0..16).collect::<Vec<_>>(), "lane {lane}");
        }
        for at in 0..16 {
            let mut lanes: Vec<usize> = (0..4).map(|lane| special(at, lane)).collect();
            lanes.sort_unstable();
            lanes.dedup();
            assert_eq!(lanes.len(), 4, "texel {at}");
        }
    }
}
