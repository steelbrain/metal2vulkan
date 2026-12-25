//! What a kernel leaves in the integer textures an argument buffer names, written there as slices
//! of its explicit imageblock.
//!
//! A slice's element has no sign and an argument buffer does not say its texture's format, so a
//! function learns what it writes from the texels it writes one at a time beside the slice.
//!
//! - `integer-slices-through-an-argument-buffer`: slices of two unsigned, four signed and one
//!   unsigned lane written to three textures of one argument buffer, in formats of 8, 16 and 32
//!   bits; and slices of which each threadgroup writes another texture of a list.
//!
//! Each format has as many channels as its slice has lanes. Into one of more, Metal writes whatever
//! lies behind the member in the cell.
//!
//! Every device takes this path; no attachment is read.
//!
//! # Why this family is safe
//!
//! One dispatch of four whole threadgroups of 16 threads a row, loop-free, each slice inside its
//! texture.

use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_WRITE};
use crate::render::TargetSpec;
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new(
        "integer-slices-through-an-argument-buffer",
        slices,
    )]
}

const FIXTURE: &str = "argument_slices";
/// A threadgroup's side, and the imageblock's.
const GROUP: u32 = 4;
const SIDE: u32 = 2 * GROUP;

/// A format, its element as the case reads it, and its lanes.
type Of = (PixelFormat, Element, u32);

/// A texture of `format` a kernel writes, `side` texels a side.
fn written(b: &mut Bench<'_>, format: PixelFormat, side: u32) -> Result<Handle, Abort> {
    b.target(&TargetSpec::read(format, [side; 2]).unrendered().written())
}

/// Runs kernel `entry` over `textures`, named by the argument buffer it takes at slot 0.
fn run(b: &mut Bench<'_>, entry: &str, textures: &[Handle]) -> Result<(), Abort> {
    let slots: Vec<_> = textures.iter().map(|&t| ArgumentSlot::Texture(t)).collect();
    let mut steps: Vec<_> = (textures.iter())
        .map(|&texture| ComputeStep::UseResource {
            resource: PassResource::Texture(texture),
            usage: USAGE_WRITE,
        })
        .collect();
    steps.extend([
        ComputeStep::Pipeline(b.kernel(FIXTURE, entry)?),
        ComputeStep::Buffer {
            buffer: b.arguments(&slots)?,
            offset: 0,
            index: 0,
        },
        ComputeStep::ImageblockSize {
            width: GROUP,
            height: GROUP,
        },
        ComputeStep::DispatchThreads {
            grid: [SIDE, SIDE, 1],
            threads: [GROUP, GROUP, 1],
        },
    ]);
    b.compute(&steps)
}

fn slices(b: &mut Bench<'_>) {
    use PixelFormat as P;
    let rows: [(&str, [Of; 3]); 3] = [
        (
            "wide",
            [
                (P::RG32Uint, Element::U32, 2),
                (P::RGBA32Sint, Element::U32, 4),
                (P::R32Uint, Element::U32, 1),
            ],
        ),
        (
            "of-16-bits",
            [
                (P::RG16Uint, Element::U16, 2),
                (P::RGBA16Sint, Element::U16, 4),
                (P::R16Uint, Element::U16, 1),
            ],
        ),
        (
            "of-8-bits",
            [
                (P::RG8Uint, Element::U8, 2),
                (P::RGBA8Sint, Element::U8, 4),
                (P::R8Uint, Element::U8, 1),
            ],
        ),
    ];
    for (name, formats) in rows {
        b.row(name, |b| {
            let mut into = Vec::new();
            for (format, ..) in formats {
                into.push(written(b, format, SIDE)?);
            }
            run(b, "as_slices", &into)?;
            for ((what, texture), (_, element, lanes)) in ["pairs", "signs", "codes"]
                .into_iter()
                .zip(into)
                .zip(formats)
            {
                b.shows_texels(what, texture, [SIDE; 2], element, lanes)?;
            }
            Ok(())
        });
    }
    b.row("a-texture-for-each-threadgroup", |b| {
        let mut into = Vec::new();
        for _ in 0..4 {
            into.push(written(b, P::RG16Uint, GROUP)?);
        }
        run(b, "as_listed", &into)?;
        for (at, texture) in into.into_iter().enumerate() {
            let name = format!("texture-{at}");
            b.shows_texels(&name, texture, [GROUP; 2], Element::U16, 2)?;
        }
        Ok(())
    });
}
