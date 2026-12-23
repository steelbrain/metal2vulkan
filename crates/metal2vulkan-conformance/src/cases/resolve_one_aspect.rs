//! A resolve of one aspect alone into a texture that holds both: what the other aspect of the
//! resolve texture holds after it.
//!
//! In Metal each attachment names its own `resolveTexture`, which its own store action resolves
//! into. A pass over a combined attachment may so resolve the depth and leave the stencil of the
//! same resolve texture to an earlier pass, or the other way round. Vulkan's render pass object
//! takes one resolve attachment for the two.
//!
//! Two cells: the second pass attaches and resolves the depth alone, or the stencil alone. Metal's
//! API validation allows no resolve beside a plain store of the other aspect, so none is here.
//!
//! Every attachment is one 4-sample `Depth32Float_Stencil8` texture. The first pass clears both
//! aspects to [`FIRST`] and resolves both; the second clears its own to [`SECOND`]. No pass draws, so every sample of a pixel is alike and no filter decides an answer. The answer is
//! both aspects of each cell's own resolve texture.

use crate::case::{call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::recording::ShaderRef;
use crate::render::{PassDepth, PassStencil, Plane, ReadAt, RenderPass, RenderWork, TargetSpec};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use crate::values::StoreAction;
use metal2vulkan::metal::PixelFormat;

/// The attachment's format and its resolve texture's.
const FORMAT: PixelFormat = PixelFormat::Depth32FloatStencil8;

/// The side of every texture, in texels.
const SIDE: u32 = 8;

/// The depth and stencil each pass clears to, no value in common.
const FIRST: (f64, u32) = (0.25, 0x15);
const SECOND: (f64, u32) = (0.75, 0x69);

/// The runs record mode takes the case over.
const RUNS: u32 = 3;

/// The two reads of a resolve texture, with the bytes of a texel each copies.
const READS: [(&str, Plane, u32); 2] = [("depth", Plane::Depth, 4), ("stencil", Plane::Stencil, 1)];

/// Each cell's name, and which of the depth and the stencil its second pass attaches.
const CELLS: [(&str, [bool; 2]); 2] = [
    ("depth-alone", [true, false]),
    ("stencil-alone", [false, true]),
];

/// The multisampled attachment, and the texture a cell resolves into.
fn samples() -> TargetSpec {
    TargetSpec::plain(FORMAT, [SIDE; 2]).multisampled(4)
}

fn resolve_target() -> TargetSpec {
    TargetSpec::plain(FORMAT, [SIDE; 2])
}

/// A pass that clears each aspect of `samples` it `attaches` to `clear` and resolves it into `into`.
fn pass(
    samples: Handle,
    into: Handle,
    (depth, stencil): (f64, u32),
    attaches: [bool; 2],
) -> RenderPass {
    let resolve = StoreAction::MultisampleResolve;
    let mut pass = RenderPass::clearing(Vec::new());
    if attaches[0] {
        let mut attachment = PassDepth::cleared(samples, depth).stored(resolve);
        attachment.resolve = Some(into);
        pass = pass.with_depth(attachment);
    }
    if attaches[1] {
        let mut attachment = PassStencil::cleared(samples, stencil).stored(resolve);
        attachment.resolve = Some(into);
        pass = pass.with_stencil(attachment);
    }
    pass
}

/// The two passes of a cell whose second one `attaches` one aspect.
fn passes(samples: Handle, into: Handle, attaches: [bool; 2]) -> [RenderPass; 2] {
    [
        pass(samples, into, FIRST, [true; 2]),
        pass(samples, into, SECOND, attaches),
    ]
}

/// The layout of a read of `unit` bytes a texel.
fn layout(plane: Plane, unit: u32) -> ByteLayout {
    let (aspect, element) = match plane {
        Plane::Stencil => (Aspect::Stencil, Element::U8),
        _ => (Aspect::Depth, Element::F32),
    };
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIDE, SIDE, 1],
        },
        element,
        row_offset: 0,
        row_elements: SIDE,
        row_pitch: unit * SIDE,
        rows: SIDE,
        image_pitch: unit * SIDE * SIDE,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// The case: every cell, in one command buffer.
pub struct ResolveOneAspect;

impl Case for ResolveOneAspect {
    fn name(&self) -> &'static str {
        "resolve-one-aspect-of-both"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn record_runs(&self) -> u32 {
        RUNS
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Ok(Vec::new())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = vec![
            Input::bytes("target:samples", &samples().words()),
            Input::bytes("target:resolve", &resolve_target().words()),
        ];
        // A handle's number is a side's own: a placeholder stands in for each.
        for (cell, attaches) in CELLS {
            for (at, pass) in (passes(Handle(0), Handle(0), attaches).iter()).enumerate() {
                let name = format!("pass:{cell}:{at}");
                inputs.push(Input::bytes(name, &pass.words()));
            }
        }
        for (what, plane, _) in READS {
            inputs.push(Input::bytes(format!("read:{what}"), &plane.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let samples = made(sites, "target:samples", side.target(&samples()))?;
        let mut work = Vec::new();
        let mut names = Vec::new();
        let mut reads = Vec::new();
        for (name, attaches) in CELLS {
            let at = format!("target:resolve:{name}");
            let into = made(sites, &at, side.target(&resolve_target()))?;
            for (at, pass) in (passes(samples, into, attaches).into_iter()).enumerate() {
                work.push(RenderWork::Pass(pass));
                names.push(format!("pass:{name}:{at}"));
            }
            for (what, plane, unit) in READS {
                let at = format!("{what}:{name}");
                let bytes = (unit * SIDE * SIDE) as usize;
                let buffer = made(sites, &format!("buffer:{at}"), side.zeroed_buffer(bytes))?;
                work.push(RenderWork::ReadTexture {
                    texture: into,
                    into: buffer,
                    offset: 0,
                    row_pitch: unit * SIDE,
                    size: [SIDE; 2],
                    at: ReadAt::BASE,
                    plane,
                });
                names.push(format!("read:{at}"));
                reads.push((at, buffer, bytes, layout(plane, unit)));
            }
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        // Each piece's own answer, so a refused pass is named rather than read as a difference in
        // the texels.
        let refused = |at: usize| outcome.refused.get(at).and_then(Option::as_ref);
        let mut pieces = Node::branch("pieces", Vec::new());
        for (at, what) in names.iter().enumerate() {
            pieces = pieces.with(Node::leaf(
                what.clone(),
                Observed::value(match refused(at) {
                    Some(failure) => failure.recorded(),
                    None => Value::ok(Value::Absent),
                }),
            ));
        }
        sites.push(pieces);
        if let Some((what, failure)) =
            (names.iter().enumerate()).find_map(|(at, what)| Some((what, refused(at)?)))
        {
            return Err(Abort {
                at: format!("pieces/{what}"),
                failure: Failure::clone(failure),
            });
        }
        for (at, buffer, len, layout) in reads {
            let site = format!("read-back:{at}");
            let bytes = call(sites, &site, side.read_buffer(buffer, 0, len), |_| {
                Value::Absent
            })?;
            sites.push(Node::leaf(at, Observed::bytes(bytes, layout)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clears differ in every byte a read can tell them by, so a value says which pass wrote
    /// it.
    #[test]
    fn the_two_passes_clear_to_values_of_their_own() {
        assert_ne!(FIRST.0 as f32, SECOND.0 as f32);
        assert_ne!(FIRST.1, SECOND.1);
        for value in [FIRST.1, SECOND.1] {
            assert!(value != 0 && value <= 0xff, "{value:#x}");
        }
    }
}
