//! What a fragment function reads of a two-plane extended-range target **placed in a heap** through
//! programmable blending, after another texture of the same heap memory was rendered.
//!
//! `RGB10A8_2P_XR10` holds its alpha in a plane of its own, which a venue without the format keeps
//! as a second image beside the first ([`super::extended_range_targets`]). Every other family makes
//! such a target of its own memory, or places it in a heap and only copies it
//! ([`super::two_plane_heap_blits`]). Placed in a heap and rendered, the target takes its memory
//! over from the texture that lay there, both planes of it, and a read of the attachment reads the
//! plane as well as the image.
//!
//! One command buffer runs twice over the same two textures, both at offset 0 of one tracked
//! private placement heap:
//!
//! - a pass clears an `RGBA8Unorm` texture that covers every byte of the target;
//! - a pass clears the target and `pfx_fetch_fill` writes all of it unblended;
//! - a pass loads the target, its write mask none, and `pfx_fetch_read` stores what it reads of it
//!   into an `RGBA32Float` colour 1, which a blit copies out.
//!
//! The second round fills the values of the first one texel on, so a round that read what the first
//! left answers a wrong texel. The sites `reads` and `reads-again` are the two rounds' colour 1.
//!
//! The values are the ones the format and `half` both hold exactly: each colour channel is one of
//! `-0.5`, `0`, `0.5` and `1` (the codes 129, 384, 639 and 894) and alpha is 0 or 1, the channels
//! disagreeing. So no answer rests on a rounding, and the read is a pass of its own, so none rests
//! on what a tile keeps of an earlier draw ([`super::extended_range_fetch`]).
//!
//! What the values can show is a plane whose bytes are another texture's or an earlier round's. A
//! plane that takes the memory over in another image layout than the passes name is undefined in
//! Vulkan, yet lavapipe, an RX 7900 XTX, an RTX 5080 and an Iris Xe all read the right values from
//! one: that fault this case shows only under the Khronos validation layer.
//!
//! Nothing here can fault a GPU: single-sampled targets of the case's own extent inside the heap,
//! one full-screen triangle a pass, no loop, and every fetch inside its buffer.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::heap_query::HeapSpec;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use crate::values::HazardTrackingMode;
use crate::work::Storage;
use metal2vulkan::metal::{ColorWriteMask, PixelFormat};

use super::extended_range_targets::{
    fixture, fixture_inputs, not_read, program, shader_refs, shape, HEIGHT, WIDTH,
};

/// The case's name: its recording's file name and its row in the report.
const NAME: &str = "xr-heap-planes-fetch";

/// The owned fixture: a fill of color 0 and the read of it into color 1.
const FETCH: &str = "pfx_fetch";
const VERTEX: &str = "pfx_fetch_vertex";
const FILL: &str = "pfx_fetch_fill";
const READ: &str = "pfx_fetch_read";

/// The two-plane format.
const FORMAT: PixelFormat = PixelFormat::RGB10A82PXR10;

/// The heap's bytes: more than either texture takes.
const HEAP: u64 = 1 << 20;

/// The extent of the texture under the target: 512 KiB of texels, eight times the bytes of the
/// target's two planes.
const UNDER: [u32; 2] = [512, 256];

/// The texels one draw covers.
const COUNT: u32 = WIDTH * HEIGHT;

/// Color 1's bytes a texel: an `RGBA32Float`.
const READ_BYTES: u32 = 16;

/// Color 1's bytes.
const READS: usize = (COUNT * READ_BYTES) as usize;

/// The two rounds: the site of each round's reads, and how many texels on its values start.
const ROUNDS: [(&str, u32); 2] = [("reads", 0), ("reads-again", 1)];

/// The values a colour channel takes: each a code's value, exact in `half`.
const CHANNELS: [f32; 4] = [-0.5, 0.0, 0.5, 1.0];

/// The fill's outputs, `first` texels on: every one of the 128 texels that [`CHANNELS`] and the two
/// alphas make, over and over.
fn values(first: u32) -> Vec<u8> {
    (first..first + COUNT)
        .flat_map(|i| {
            let of = |at: u32| CHANNELS[(at % 4) as usize];
            [of(i), of(i / 4), of(i / 16), ((i / 64) % 2) as f32]
        })
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The heap both textures lie in: private, and tracked, so the rounds need no fence.
fn heap() -> HeapSpec {
    HeapSpec::placement(HEAP, Storage::Private).tracked(HazardTrackingMode::Tracked)
}

/// The texture the target's memory holds first.
fn under(heap: Handle) -> TargetSpec {
    TargetSpec::plain(PixelFormat::RGBA8Unorm, UNDER).placed(heap, 0)
}

/// The two-plane target.
fn target(heap: Handle) -> TargetSpec {
    TargetSpec::read(FORMAT, [WIDTH, HEIGHT]).placed(heap, 0)
}

/// Color 1, which the read writes.
fn wide() -> TargetSpec {
    TargetSpec::read(PixelFormat::RGBA32Float, [WIDTH, HEIGHT])
}

/// The attachment states of a draw that writes one of the two attachments and masks the other.
fn colors(writes_target: bool) -> [Option<ColorState>; 2] {
    let state = |format, written| match written {
        true => ColorState::new(format),
        false => ColorState::new(format).masked(ColorWriteMask::NONE),
    };
    [
        Some(state(FORMAT, writes_target)),
        Some(state(PixelFormat::RGBA32Float, !writes_target)),
    ]
}

/// The layout of color 1's texels as the case reads them back: packed rows.
fn read_layout() -> ByteLayout {
    let pitch = WIDTH * READ_BYTES;
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [WIDTH, HEIGHT, 1],
        },
        element: Element::F32,
        row_offset: 0,
        row_elements: WIDTH * 4,
        row_pitch: pitch,
        rows: HEIGHT,
        image_pitch: pitch * HEIGHT,
        images: 1,
        // The rows are packed, so the sites cover every byte and there is no gap.
        gaps: Gaps::Ignored,
    }
}

/// The handles a round names. A side's handle numbers are its own and none reaches a fingerprint,
/// so the zeroed set states the same passes.
#[derive(Clone, Copy)]
struct Handles {
    under: Handle,
    target: Handle,
    wide: Handle,
    fill: Handle,
    read: Handle,
    values: Handle,
    extent: Handle,
}

impl Handles {
    /// The set a fingerprint is taken over: every handle zeroed.
    const fn fingerprint() -> Self {
        let zero = Handle(0);
        Self {
            under: zero,
            target: zero,
            wide: zero,
            fill: zero,
            read: zero,
            values: zero,
            extent: zero,
        }
    }
}

/// One round's three passes.
fn passes(on: Handles) -> [RenderPass; 3] {
    let wide = || PassColor::cleared(on.wide, [-7.0; 4]);
    let bound = |buffer, index| RenderStep::FragmentBuffer {
        buffer,
        offset: 0,
        index,
    };
    [
        RenderPass::clearing(vec![PassColor::cleared(on.under, [0.2, 0.4, 0.6, 0.8])]),
        RenderPass::clearing(vec![
            PassColor::cleared(on.target, [0.0, 0.0, 0.0, 1.0]),
            wide(),
        ])
        .drawing(vec![
            RenderStep::Pipeline(on.fill),
            bound(on.values, 0),
            bound(on.extent, 1),
            RenderStep::triangle(),
        ]),
        RenderPass::clearing(vec![PassColor::loaded(on.target), wide()])
            .drawing(vec![RenderStep::Pipeline(on.read), RenderStep::triangle()]),
    ]
}

/// The module's one case.
pub struct HeapPlaneTargets;

impl Case for HeapPlaneTargets {
    fn name(&self) -> &'static str {
        NAME
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notice set alone, which loosens no value: the read is ordered between draws alone,
        // and each draw is one fullscreen triangle, which overlaps itself nowhere; and it decodes
        // the codes the image holds, which Metal's load reads too.
        [
            Degradation::UnorderedFetchWithinDraw,
            Degradation::ExtendedRangeFetch,
        ]
        .into_iter()
        .map(|kind| crate::replay::notice_allowance(kind.code()))
        .collect()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FETCH, &[VERTEX, FILL, READ])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("program", FETCH)?;
        let on = Handle(0);
        inputs.extend([
            Input::bytes("heap", &heap().words()),
            Input::bytes("target:under", &under(on).words()),
            Input::bytes("target", &target(on).words()),
            Input::bytes("target:reads", &wide().words()),
            Input::bytes("buffer:shape", &shape(WIDTH, 1)),
        ]);
        for (name, function, writes_target) in [("fill", FILL, true), ("read", READ, false)] {
            inputs.push(Input::bytes(
                format!("pipeline:{name}"),
                &RenderPipelineSpec::new(VERTEX, function, &colors(writes_target)).words(),
            ));
        }
        for (at, pass) in passes(Handles::fingerprint()).iter().enumerate() {
            inputs.push(Input::bytes(format!("pass:{at}"), &pass.words()));
        }
        for (site, first) in ROUNDS {
            inputs.push(Input::bytes(
                format!("buffer:values:{site}"),
                &values(first),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = fixture(FETCH, VERTEX)
            .loaded()
            .map_err(|why| not_read("library", why))?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let mut pipeline = |name: &str, function, writes_target| {
            let colors = colors(writes_target);
            made(
                sites,
                &format!("pipeline/{name}"),
                side.render_pipeline(library, &RenderPipelineSpec::new(VERTEX, function, &colors)),
            )
        };
        let fill = pipeline("fill", FILL, true)?;
        let read = pipeline("read", READ, false)?;
        let heap = made(sites, "heap", side.heap(&heap()))?;
        let mut on = Handles {
            under: made(sites, "target/under", side.target(&under(heap)))?,
            target: made(sites, "target", side.target(&target(heap)))?,
            wide: made(sites, "target/reads", side.target(&wide()))?,
            fill,
            read,
            values: Handle(0),
            extent: made(sites, "buffer/shape", side.buffer(&shape(WIDTH, 1)))?,
        };
        let mut work = Vec::new();
        let mut buffers = Vec::new();
        for (site, first) in ROUNDS {
            on.values = made(
                sites,
                &format!("buffer/values/{site}"),
                side.buffer(&values(first)),
            )?;
            let into = made(sites, &format!("buffer/{site}"), side.zeroed_buffer(READS))?;
            buffers.push((site, into));
            work.extend(passes(on).map(RenderWork::Pass));
            work.push(RenderWork::ReadTexture {
                texture: on.wide,
                into,
                offset: 0,
                row_pitch: WIDTH * READ_BYTES,
                size: [WIDTH, HEIGHT],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
        }
        let outcome = call(sites, "render", side.render(&work), |_| Value::Absent)?;
        program(sites, "program", &outcome, &work);
        for (site, buffer) in buffers {
            let read = call(
                sites,
                &format!("read-back/{site}"),
                side.read_buffer(buffer, 0, READS),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(site, Observed::bytes(read, read_layout())));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Each channel value is a code's own value, exact in `half`, and the fill holds every texel
    /// the values make, a different one at each texel of the second round.
    #[test]
    fn the_values_are_codes_and_no_texel_repeats_in_the_next_round() {
        for value in CHANNELS {
            let code = value * 510.0 + 384.0;
            assert_eq!(code.fract(), 0.0, "{value}");
            assert!((0.0..=1023.0).contains(&code), "{value}");
        }
        let texels = |first| values(first).as_chunks::<16>().0.to_vec();
        let (one, two) = (texels(ROUNDS[0].1), texels(ROUNDS[1].1));
        assert_eq!(one.len(), COUNT as usize);
        assert_eq!(one.iter().collect::<BTreeSet<_>>().len(), 128);
        assert!(one.iter().zip(&two).all(|(a, b)| a != b));
    }

    /// The texture under the target covers more bytes than the target's texels take, and both are
    /// inside the heap.
    #[test]
    fn the_texture_under_the_target_covers_it_inside_the_heap() {
        let under = u64::from(UNDER[0] * UNDER[1] * 4);
        assert!(under >= 4 * u64::from(COUNT * 8));
        assert!(under <= HEAP / 2);
    }
}
