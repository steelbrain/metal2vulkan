//! `late-aspect-stores`: a pass whose depth and stencil attachments state
//! `MTLStoreActionUnknown`, their store actions given after the last draw by
//! `setDepthStoreAction:` and `setStencilStoreAction:`.
//!
//! Metal's header says an attachment made with `MTLStoreActionUnknown` takes its action from these
//! calls before `endEncoding`. Where a row has both aspects they are one `Depth32Float_Stencil8`
//! texture, and each takes its own action:
//!
//! | row | attachment | depth | stencil | what is read back |
//! |---|---|---|---|---|
//! | `store-both` | `Depth32Float_Stencil8` | `Store` | `Store` | both planes |
//! | `store-depth` | `Depth32Float_Stencil8` | `Store` | `DontCare` | the depth |
//! | `store-stencil` | `Depth32Float_Stencil8` | `DontCare` | `Store` | the stencil |
//! | `resolve-both` | `Depth32Float_Stencil8` | `MultisampleResolve` | `MultisampleResolve` | both planes of the resolve texture |
//! | `resolve-depth` | `Depth32Float` | `MultisampleResolve` | - | the resolve texture |
//! | `resolve-stencil` | `Stencil8` | - | `MultisampleResolve` | the resolve texture |
//!
//! `resolve-one-aspect-of-both` resolves one aspect of a combined texture. Each pass clears its aspects and draws a full-screen triangle over the left half, at a depth
//! and with a stencil reference of its row's own, so a plane holds the clear in its right half and
//! the row's value in its left: an action given to the wrong aspect, or a store left out, reads as
//! what the texture held before. The resolving rows draw at four samples, every sample of a texel
//! alike, so no filter is asked about. A plane whose aspect is not kept is not read: Apple's page
//! for `MTLStoreAction.dontCare` lets the GPU leave anything there.
//!
//! Nothing here can fault a GPU: a draw a pass over 8 by 8 textures, no loop.

use crate::case::{call, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    PassDepth, PassStencil, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, StageFunction, TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use crate::values::{MultisampleDepthResolveFilter, MultisampleStencilResolveFilter, StoreAction};
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{CompareFunction, PixelFormat, StencilOperation};

use super::extended_range_targets::program;

/// The owned fixture: a full-screen triangle at its vertex buffer's depth.
const FIXTURE: &str = "rt6_resolves";
const VERTEX: &str = "rt6_resolve_full";

/// Every texture's side, and the samples of the resolving rows' attachment.
const SIDE: u32 = 8;
const SAMPLES: u32 = 4;

/// What each pass clears the aspects to.
const CLEAR_DEPTH: f64 = 0.75;
const CLEAR_STENCIL: u32 = 0x40;

/// The half each draw covers.
const DRAWN: ScissorBox = ScissorBox::new(0, 0, 4, 8);

/// One pass: the store action given late to each aspect it attaches.
#[derive(Clone, Copy)]
struct Row {
    name: &'static str,
    depth: Option<StoreAction>,
    stencil: Option<StoreAction>,
    /// The depth and the stencil its draw writes.
    drawn: (f32, u32),
}

const ROWS: [Row; 6] = [
    Row {
        name: "store-both",
        depth: Some(StoreAction::Store),
        stencil: Some(StoreAction::Store),
        drawn: (0.125, 0x11),
    },
    Row {
        name: "store-depth",
        depth: Some(StoreAction::Store),
        stencil: Some(StoreAction::DontCare),
        drawn: (0.25, 0x12),
    },
    Row {
        name: "store-stencil",
        depth: Some(StoreAction::DontCare),
        stencil: Some(StoreAction::Store),
        drawn: (0.375, 0x13),
    },
    Row {
        name: "resolve-both",
        depth: Some(StoreAction::MultisampleResolve),
        stencil: Some(StoreAction::MultisampleResolve),
        drawn: (0.5, 0x14),
    },
    Row {
        name: "resolve-depth",
        depth: Some(StoreAction::MultisampleResolve),
        stencil: None,
        drawn: (0.625, 0x15),
    },
    Row {
        name: "resolve-stencil",
        depth: None,
        stencil: Some(StoreAction::MultisampleResolve),
        drawn: (0.6875, 0x16),
    },
];

/// The planes a row may read, by its site's name, with the bytes of a texel.
const PLANES: [(&str, Plane, u32); 2] =
    [("depth", Plane::Depth, 4), ("stencil", Plane::Stencil, 1)];

impl Row {
    /// Each aspect's action, in [`PLANES`]' order.
    fn actions(&self) -> [Option<StoreAction>; 2] {
        [self.depth, self.stencil]
    }

    /// The attachment's format: one of the aspects the row attaches.
    fn format(&self) -> PixelFormat {
        match self.actions() {
            [Some(_), Some(_)] => PixelFormat::Depth32FloatStencil8,
            [_, None] => PixelFormat::Depth32Float,
            [None, _] => PixelFormat::Stencil8,
        }
    }

    /// The pipeline: the triangle, no fragment function and no colour, the row's aspects.
    fn pipeline(&self) -> RenderPipelineSpec<'static> {
        let samples = if self.resolves() { SAMPLES } else { 1 };
        let format = self.format();
        RenderPipelineSpec::of(StageFunction::named(VERTEX), None, &[])
            .multisampled(samples)
            .depth_stencil(self.depth.map(|_| format), self.stencil.map(|_| format))
    }

    /// What the row's texture is read as: a plane of a combined one, else the whole.
    fn read(&self, plane: Plane) -> Plane {
        match self.actions() {
            [Some(_), Some(_)] => plane,
            _ => Plane::Whole,
        }
    }

    /// The state: each aspect the row attaches written whatever is there, the depth its draw's and
    /// the stencil its reference.
    fn state(&self) -> DepthStencilDescriptor {
        let mut state = DepthStencilDescriptor::default();
        if self.depth.is_some() {
            state.depth_compare_function = CompareFunction::Always;
            state.depth_write_enabled = true;
        }
        if self.stencil.is_some() {
            let mut face = StencilDescriptor::default();
            face.stencil_compare_function = CompareFunction::Always;
            face.depth_stencil_pass_operation = StencilOperation::Replace;
            state.front_face_stencil = face;
            state.back_face_stencil = face;
        }
        state
    }

    /// Whether the row's attachment is multisampled and resolves.
    fn resolves(&self) -> bool {
        self.actions()
            .contains(&Some(StoreAction::MultisampleResolve))
    }

    /// The pass over `attachment`, which resolves into `resolve` where the row does.
    fn pass(&self, attachment: Handle, resolve: Handle, bound: [Handle; 2]) -> RenderPass {
        let resolves = |action| (action == StoreAction::MultisampleResolve).then_some(resolve);
        let [pipeline, state] = bound;
        let mut pass = RenderPass::clearing(Vec::new());
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::DepthStencilState(state),
            RenderStep::StencilReference(self.drawn.1),
            RenderStep::VertexBytes {
                bytes: self.drawn.0.to_le_bytes().to_vec(),
                index: 0,
            },
            RenderStep::Scissor(DRAWN),
            RenderStep::triangle(),
        ];
        if let Some(action) = self.depth {
            let mut depth =
                PassDepth::cleared(attachment, CLEAR_DEPTH).stored(StoreAction::Unknown);
            depth.resolve = resolves(action);
            depth.filter = MultisampleDepthResolveFilter::Sample0;
            pass = pass.with_depth(depth);
            steps.push(RenderStep::DepthStoreAction(action));
        }
        if let Some(action) = self.stencil {
            let mut stencil =
                PassStencil::cleared(attachment, CLEAR_STENCIL).stored(StoreAction::Unknown);
            stencil.resolve = resolves(action);
            stencil.filter = MultisampleStencilResolveFilter::Sample0;
            pass = pass.with_stencil(stencil);
            steps.push(RenderStep::StencilStoreAction(action));
        }
        pass.drawing(steps)
    }
}

/// Whether an aspect's late action leaves texels to read.
fn kept_by(action: Option<StoreAction>) -> bool {
    action.is_some_and(|action| action != StoreAction::DontCare)
}

/// A plane's layout.
fn layout(plane: Plane) -> ByteLayout {
    let (aspect, element, texel) = match plane {
        Plane::Stencil => (Aspect::Stencil, Element::U8, 1),
        _ => (Aspect::Depth, Element::F32, 4),
    };
    ByteLayout::image(
        aspect,
        [SIDE; 2],
        element,
        SIDE,
        texel * SIDE,
        Gaps::Compared,
    )
}

/// The case.
pub struct LateAspectStores;

impl Case for LateAspectStores {
    fn name(&self) -> &'static str {
        "late-aspect-stores"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Fixture::new(FIXTURE).shaders(&[VERTEX])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Fixture::new(FIXTURE).inputs()?;
        for row in &ROWS {
            let words = row.pipeline().words();
            inputs.push(Input::bytes(format!("pipeline:{}", row.name), &words));
            let words = TargetSpec::plain(row.format(), [SIDE; 2]).words();
            inputs.push(Input::bytes(format!("target:{}", row.name), &words));
            let pass = row.pass(Handle(0), Handle(0), [Handle(0); 2]);
            inputs.push(Input::bytes(format!("pass:{}", row.name), &pass.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        for row in &ROWS {
            let name = row.name;
            let target = TargetSpec::plain(row.format(), [SIDE; 2]);
            let state = side.depth_stencil_state(&row.state());
            let state = made(sites, &format!("{name}/state"), state)?;
            let pipeline = side.render_pipeline(library, &row.pipeline());
            let pipeline = made(sites, &format!("{name}/pipeline"), pipeline)?;
            let kept = made(sites, &format!("{name}/kept"), side.target(&target))?;
            let mut attachment = kept;
            if row.resolves() {
                let samples = side.target(&target.multisampled(SAMPLES));
                attachment = made(sites, &format!("{name}/samples"), samples)?;
            }
            let pass = row.pass(attachment, kept, [pipeline, state]);
            let mut work = vec![RenderWork::Pass(pass)];
            let mut reads = Vec::new();
            for ((what, plane, texel), action) in PLANES.into_iter().zip(row.actions()) {
                if !kept_by(action) {
                    continue;
                }
                let length = (texel * SIDE * SIDE) as usize;
                let into = side.zeroed_buffer(length);
                let into = made(sites, &format!("{name}/{what}-buffer"), into)?;
                work.push(RenderWork::ReadTexture {
                    texture: kept,
                    into,
                    offset: 0,
                    row_pitch: texel * SIDE,
                    size: [SIDE; 2],
                    plane: row.read(plane),
                    at: ReadAt::BASE,
                });
                reads.push((what, plane, into, length));
            }
            let outcome = made(sites, &format!("{name}/render"), side.render(&work))?;
            program(sites, &format!("{name}/program"), &outcome, &work);
            for (what, plane, into, length) in reads {
                let bytes = call(
                    sites,
                    &format!("{name}/{what}-read-back"),
                    side.read_buffer(into, 0, length),
                    |_| Value::Absent,
                )?;
                sites.push(Node::leaf(
                    format!("{name}/{what}"),
                    Observed::bytes(bytes, layout(plane)),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::only_outcome;

    /// Metal's recorded planes hold the row's own value where its draw reached and the clear
    /// elsewhere, in each aspect whose late action keeps it.
    #[test]
    fn metal_kept_each_aspect_its_late_action_names() {
        let root = only_outcome("late-aspect-stores").root;
        let mut read = 0;
        for row in &ROWS {
            for ((what, plane, _), action) in PLANES.into_iter().zip(row.actions()) {
                let node = root.child(&format!("{}/{what}", row.name));
                assert_eq!(node.is_some(), kept_by(action));
                let Some(node) = node else { continue };
                let Value::Bytes(bytes) = &node.observed.value else {
                    panic!("{}/{what} holds no bytes", row.name);
                };
                let want: Vec<u8> = (0..SIDE * SIDE)
                    .flat_map(|at| {
                        let drawn = u64::from(at % SIDE) < DRAWN.width;
                        match (plane, drawn) {
                            (Plane::Stencil, true) => vec![row.drawn.1 as u8],
                            (Plane::Stencil, false) => vec![CLEAR_STENCIL as u8],
                            (_, true) => row.drawn.0.to_le_bytes().to_vec(),
                            (_, false) => (CLEAR_DEPTH as f32).to_le_bytes().to_vec(),
                        }
                    })
                    .collect();
                assert_eq!(*bytes, want, "{}/{what}", row.name);
                read += 1;
            }
        }
        assert_eq!(read, 8);
    }
}
