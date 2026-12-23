//! `depth16-clear-codes`: the code of `Depth16Unorm` a pass's `Clear` stores for a depth between two.
//!
//! A `Depth16Unorm` texel holds one of 65536 codes, and a clear depth names a place between two of
//! them unless it is one's own. Apple's header (`clearDepth`) does not say which code is stored. An
//! Apple M3 Max drops the fraction; Vulkan lets a device store either, and most store the nearest.
//! So a draw at the clear's own depth can pass a `Greater` test on Metal and not on a device.
//!
//! Each row clears a 2 by 2 target in a pass of no draw and reads its words.
//!
//! Nothing here can fault a GPU: no shader, no draw.

use crate::case::{call, drawn_or_refused, made, Abort, Case, Input, MetalSource, Side};
use crate::recording::ShaderRef;
use crate::render::{PassDepth, Plane, ReadAt, RenderPass, RenderWork, TargetSpec};
use crate::transcript::{Node, Observed, Sites, Value};
use metal2vulkan::metal::PixelFormat;

const FORMAT: PixelFormat = PixelFormat::Depth16Unorm;

/// The target's side in pixels, and the bytes a row of it takes in the read-back buffer.
const SIDE: u32 = 2;
const ROW_PITCH: u32 = 16;

/// The bytes one row's target takes there.
const TARGET_BYTES: usize = (SIDE * ROW_PITCH) as usize;

/// The clear depths, each named by itself: 0.4 is a whole code (26214), and the others lie between
/// two, by the fraction said.
const DEPTHS: [(&str, f64); 6] = [
    ("0.4-whole", 0.4),
    ("0.75-by-0.25", 0.75),
    ("0.3-by-0.5", 0.3),
    ("0.5-by-0.5", 0.5),
    ("0.4375-by-0.56", 0.4375),
    ("0.25-by-0.75", 0.25),
];

/// The case.
pub struct DepthClearCodes;

impl Case for DepthClearCodes {
    fn name(&self) -> &'static str {
        "depth16-clear-codes"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Ok(Vec::new())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let depths: Vec<u8> = (DEPTHS.iter())
            .flat_map(|(_, depth)| depth.to_bits().to_le_bytes())
            .collect();
        Ok(vec![
            Input::bytes("target", &TargetSpec::plain(FORMAT, [SIDE; 2]).words()),
            Input::bytes("depths", &depths),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let target = made(
            sites,
            "target",
            side.target(&TargetSpec::plain(FORMAT, [SIDE; 2])),
        )?;
        let bytes = DEPTHS.len() * TARGET_BYTES;
        let read_back = made(sites, "buffer/read-back", side.zeroed_buffer(bytes))?;
        let mut work = Vec::with_capacity(DEPTHS.len() * 2);
        for (at, (_, depth)) in DEPTHS.iter().enumerate() {
            work.push(RenderWork::Pass(
                RenderPass::clearing(Vec::new()).with_depth(PassDepth::cleared(target, *depth)),
            ));
            work.push(RenderWork::ReadTexture {
                texture: target,
                into: read_back,
                offset: (at * TARGET_BYTES) as u64,
                row_pitch: ROW_PITCH,
                size: [SIDE; 2],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let texels = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, bytes),
            |_| Value::Absent,
        )?;
        for (at, ((name, _), texels)) in
            (DEPTHS.iter().zip(texels.chunks(TARGET_BYTES))).enumerate()
        {
            let refused = (2 * at..2 * at + 2).find_map(|piece| outcome.refusal(piece));
            let words = (texels.chunks(ROW_PITCH as usize))
                .flat_map(|row| row[..(SIDE * 2) as usize].as_chunks::<2>().0)
                .map(|word| format!("{:#06x}", u16::from_le_bytes(*word)));
            let stored = Node::leaf("stored", Observed::value(Value::set(words)));
            let node = Node::branch(*name, Vec::new()).with(stored);
            sites.push(drawn_or_refused(node, refused));
        }
        Ok(())
    }
}
