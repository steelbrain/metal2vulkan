//! The stencil beside a depth, copied into every sample of a multisample texture of both and back
//! out, and the depth copied out beside it.
//!
//! `copyFromBuffer:...toTexture:...options:` and `copyFromTexture:...toBuffer:...options:` take one
//! plane of a `Depth32Float_Stencil8` texture through `MTLBlitOptionStencilFromDepthStencil` and
//! `MTLBlitOptionDepthFromDepthStencil`. Apple's documentation says nothing of a multisample texture
//! in either; the layout is the one [`super::buffer_depth_samples`] records for a format of one
//! plane: a unit a sample, the samples of a texel beside each other.
//!
//! One command buffer: a pass that clears a 4-sample texture of 54 x 54 (depth 0.25, stencil 0x5a)
//! and draws nothing, the stencil copied into a region inside it, then each plane of the whole
//! texture copied out into a buffer that holds `0xee`. Two sites:
//!
//! - `stencil`: the bytes copied in where the region is, the clear's elsewhere.
//! - `depth`: the clear's value at every sample, which the stencil's copy in left alone.
//!
//! Nothing here faults a GPU, hangs one or trips a watchdog.

use crate::case::{call, Abort, Case, Input, MetalSource, Side};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use crate::work::{Clear, Plane, Resource, Step, TextureSpec, Work};

/// `MTLPixelFormatDepth32Float_Stencil8`.
const FORMAT: u32 = 260;
const SAMPLES: u64 = 4;
const SIDE: u64 = 54;
/// The region the stencil is copied into: its first texel and its size.
const ORIGIN: [u64; 3] = [5, 3, 0];
const SIZE: [u64; 3] = [40, 45, 1];
const CLEAR: Clear = Clear::DepthStencil(0.25, 0x5a);
/// The byte each buffer holds before the copy out, so that one no copy wrote is seen.
const UNWRITTEN: u8 = 0xee;

/// The stencils copied in: numbers a texel's samples and its neighbours do not share.
fn stencils() -> Vec<u8> {
    let units = SIZE[0] * SIZE[1] * SAMPLES;
    (0..units).map(|i| (i * 37 + i / 256 + 11) as u8).collect()
}

fn work() -> Work {
    let mut work = Work::new();
    let input = work.buffer(stencils());
    let planes = [(Plane::Stencil, 1), (Plane::Depth, 4)].map(|(plane, unit)| {
        let row = SIDE * SAMPLES * unit;
        let out = work.buffer(vec![UNWRITTEN; (row * SIDE) as usize]);
        (plane, row, out)
    });
    let texture = work.add(Resource::Texture {
        spec: TextureSpec::texture_2d(FORMAT, SIDE, SIDE).multisample(SAMPLES, 1),
    });
    work.step(Step::ClearPass {
        texture,
        slice: 0,
        clear: CLEAR,
    });
    let row = SIZE[0] * SAMPLES;
    work.step(Step::CopyBufferToTexture {
        buffer: input,
        offset: 0,
        bytes_per_row: row,
        bytes_per_image: row * SIZE[1],
        size: SIZE,
        texture,
        slice: 0,
        level: 0,
        origin: ORIGIN,
        plane: Plane::Stencil,
    });
    for (plane, row, buffer) in planes {
        work.step(Step::CopyTextureToBuffer {
            texture,
            slice: 0,
            level: 0,
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
            buffer,
            offset: 0,
            bytes_per_row: row,
            bytes_per_image: row * SIDE,
            plane,
        });
    }
    work.step(Step::Commit);
    for (_, row, buffer) in planes {
        work.step(Step::ReadBuffer {
            buffer,
            offset: 0,
            length: (row * SIDE) as usize,
        });
    }
    work
}

/// A plane copied out as a site's layout, `unit` bytes an element.
fn layout(unit: u32, element: Element) -> ByteLayout {
    let row_elements = (SIDE * SAMPLES) as u32;
    let row_pitch = row_elements * unit;
    let length = u64::from(row_pitch) * SIDE;
    ByteLayout {
        region: Region::Buffer { offset: 0, length },
        element,
        row_offset: 0,
        row_elements,
        row_pitch,
        rows: SIDE as u32,
        image_pitch: length as u32,
        images: 1,
        gaps: Gaps::Ignored,
    }
}

pub fn all() -> Vec<Box<dyn Case>> {
    vec![Box::new(StencilBesideDepthSamples)]
}

pub struct StencilBesideDepthSamples;

impl Case for StencilBesideDepthSamples {
    fn name(&self) -> &'static str {
        "stencil-beside-depth-samples"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let calls = format!(
            "newTextureWithDescriptor format {FORMAT} samples {SAMPLES} side {SIDE}\nclear {CLEAR:?}\n\
             stencil in origin {ORIGIN:?} size {SIZE:?}, then stencil and depth out, whole, over {UNWRITTEN:#x}\n"
        );
        Ok(vec![
            Input::bytes("calls", calls.as_bytes()),
            Input::bytes("stencils", &stencils()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let done = call(sites, "work", side.work(&work()), |_| Value::Absent)?;
        let planes = [
            ("stencil", layout(1, Element::U8)),
            ("depth", layout(4, Element::U32)),
        ];
        for (at, (site, layout)) in planes.into_iter().enumerate() {
            let read = done.reads.get(at).cloned().unwrap_or_default();
            sites.push(Node::leaf(site, Observed::bytes(read, layout)));
        }
        Ok(())
    }
}
