//! A pyramid of depths drawn down and up: each pass writes the depths of one level of a texture and
//! samples another level of the same texture, through the whole texture, at a level a uniform
//! names. So a depth buffer's pyramid is made for occlusion tests and for a blur by draws.
//!
//! Metal takes the read as any other, as it takes a colour's ([`super::pyramid_steps`]): no write
//! of the pass reaches the level read. A device must sample a level of the very image whose other
//! level is its depth attachment, and read the level the uniform names whatever it is, since
//! nothing in the function says which. A pass that loads the level it renders reads the others
//! through views that leave that level out.
//!
//! | case | the texture |
//! |---|---|
//! | `depth-pyramid-levels-from-a-uniform` | `Depth32Float` |
//! | `depth-pyramid-levels-of-16-bits` | `Depth16Unorm` |
//! | `depth-pyramid-levels-beside-a-stencil` | `Depth32Float_Stencil8`, both aspects attached, its depth alone read |
//!
//! | site | the pass |
//! |---|---|
//! | `fill` | level 0, a code for each pixel |
//! | `down-1` to `down-3` | level N from level N - 1, cleared |
//! | `up-2` to `up-0` | level N from level N + 1, cleared |
//! | `both-sides` | level 2, its left half from level 1 and its right half from level 3, and two rows no draw reaches |
//! | `with-a-view` | level 1, cleared: from a view of level 0 and from level 2 of the whole texture, by one draw |
//! | `loaded-beside-views` | level 1, loaded: its left half through a view of level 0, a quarter through a view of levels 2 and 3 |
//! | `marked` | level 0: its left half from level 1, then a draw that writes no depth and marks the stencil where level 3's codes are even, then a quarter from level 2; beside a stencil alone |
//!
//! Each depth is a code of 16 bits, of 65535 where the format holds codes and of 65536 where it
//! holds floats, and each code a sum of four samples' with a weight of its own, so a sample of
//! another level or place leaves another one, and no device's rounding moves it.
//!
//! The functions are the owned fixture `forms/depth_pyramids`. Nothing here can fault a GPU:
//! eleven render passes at most of at most three triangles over a 32² texture, no loop in any function.

use crate::case::{call, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    AttachmentPlace, PassDepth, PassStencil, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetShape, TargetSpec,
};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use crate::values::LoadAction;
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{CompareFunction, PixelFormat, StencilOperation};

/// The owned fixture: its vertex function, one triangle over the whole target, and its four
/// fragment functions.
const FIXTURE: Fixture = Fixture::new("forms/depth_pyramids");
const WHOLE: &str = "depth_pyramid_whole";
const FILL: &str = "depth_pyramid_fill";
const STEP: &str = "depth_pyramid_step";
const PAIR: &str = "depth_pyramid_pair";
const MARK: &str = "depth_pyramid_mark";

/// The side of the texture's level 0, and its levels.
const SIDE: u32 = 32;
const LEVELS: u32 = 4;

/// What a pass that does not load its level clears it to: a depth every format holds exactly, and a
/// stencil no draw sets.
const CLEAR: f64 = 1.0;
const CLEAR_STENCIL: u32 = 3;

/// The views of a pass that loads level 1: the levels above it and those below, each its first
/// level and its levels.
const VIEWS: [[u32; 2]; 2] = [[0, 1], [2, 2]];

/// Each case and its texture's format.
const ROWS: [DepthPyramid; 3] = [
    DepthPyramid {
        // Row: none, core Metal
        name: "depth-pyramid-levels-from-a-uniform",
        format: PixelFormat::Depth32Float,
    },
    DepthPyramid {
        // Row: none, core Metal
        name: "depth-pyramid-levels-of-16-bits",
        format: PixelFormat::Depth16Unorm,
    },
    DepthPyramid {
        // Row: none, core Metal
        name: "depth-pyramid-levels-beside-a-stencil",
        format: PixelFormat::Depth32FloatStencil8,
    },
];

/// The module's cases.
pub fn all() -> Vec<Box<dyn Case>> {
    (ROWS.into_iter())
        .map(|row| Box::new(row) as Box<dyn Case>)
        .collect()
}

/// What a draw reads the pyramid through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Through {
    /// The whole texture.
    Whole,
    /// A view of [`VIEWS`], whose levels count from its first.
    View(usize),
    /// The whole texture, and level 0 besides through the first of [`VIEWS`].
    Both,
}

/// A draw.
#[derive(Clone, Copy, Debug)]
struct Draw {
    /// The pixels it covers: `x`, `y`, width, height.
    area: [u32; 4],
    /// The level it samples, counted from the texture's own first, and through what; `None` for
    /// the function that samples none.
    from: Option<(u32, Through)>,
    /// Its word, whose low byte is its stencil reference.
    word: u32,
    /// It marks the stencil and writes no depth.
    marks: bool,
}

/// A pass: its site, the level it renders, whether it loads it, and its draws.
type Pass = (String, u32, bool, Vec<Draw>);

/// One case: the pyramid of one format.
struct DepthPyramid {
    name: &'static str,
    format: PixelFormat,
}

/// The handles a case's passes name.
#[derive(Clone, Copy)]
struct Handles {
    pyramid: Handle,
    views: [Handle; 2],
    /// The states of [`FUNCTIONS`].
    pipelines: [Handle; 4],
    /// The state that writes, and the one that marks.
    tests: [Handle; 2],
}

/// The state of a draw that writes its depth and its reference, or, where it `marks`, of one that
/// writes its reference alone; the reference only where the pass has `stencils`.
fn tests(marks: bool, stencils: bool) -> DepthStencilDescriptor {
    let mut face = StencilDescriptor::default();
    if stencils {
        face.depth_stencil_pass_operation = StencilOperation::Replace;
    }
    let mut state = DepthStencilDescriptor::default();
    state.depth_compare_function = CompareFunction::Always;
    state.depth_write_enabled = !marks;
    state.front_face_stencil = face;
    state.back_face_stencil = face;
    state
}

const FUNCTIONS: [&str; 4] = [FILL, STEP, PAIR, MARK];

impl DepthPyramid {
    fn stencils(&self) -> bool {
        self.format == PixelFormat::Depth32FloatStencil8
    }

    /// The code of a depth of one: every code's depth is exact in a float, or the format's own.
    fn codes(&self) -> f32 {
        match self.format {
            PixelFormat::Depth16Unorm => 65535.0,
            _ => 65536.0,
        }
    }

    fn target(&self) -> TargetSpec {
        TargetSpec::read(self.format, [SIDE, SIDE]).shaped(TargetShape::chain(LEVELS))
    }

    fn view(&self, [first, levels]: [u32; 2]) -> ViewRequest {
        let shape = ParentShape::texture_2d(self.format, LEVELS.into());
        ViewRequest::whole(ViewCall::LevelsSlices, &shape, self.format)
            .levels(first.into(), levels.into())
    }

    fn pipeline(&self, function: &'static str) -> RenderPipelineSpec<'static> {
        let stencil = self.stencils().then_some(self.format);
        RenderPipelineSpec::new(WHOLE, function, &[]).depth_stencil(Some(self.format), stencil)
    }

    /// The passes, in order.
    fn passes(&self) -> Vec<Pass> {
        let whole = |level: u32| [0, 0, SIDE >> level, SIDE >> level];
        let draw = |area, from: Option<u32>, word| Draw {
            area,
            from: from.map(|level| (level, Through::Whole)),
            word,
            marks: false,
        };
        let mut passes = vec![("fill".into(), 0, false, vec![draw(whole(0), None, 77)])];
        for level in 1..LEVELS {
            let draws = vec![draw(whole(level), Some(level - 1), 100 + level)];
            passes.push((format!("down-{level}"), level, false, draws));
        }
        for level in (0..LEVELS - 1).rev() {
            let draws = vec![draw(whole(level), Some(level + 1), 200 + level)];
            passes.push((format!("up-{level}"), level, false, draws));
        }
        passes.push((
            "both-sides".into(),
            2,
            false,
            vec![
                draw([0, 0, 4, 6], Some(1), 301),
                draw([4, 0, 4, 6], Some(3), 302),
            ],
        ));
        let through = |area, level, through, word| Draw {
            from: Some((level, through)),
            ..draw(area, None, word)
        };
        passes.push((
            "with-a-view".into(),
            1,
            false,
            vec![through(whole(1), 2, Through::Both, 307)],
        ));
        passes.push((
            "loaded-beside-views".into(),
            1,
            true,
            vec![
                through([0, 0, 8, 16], 0, Through::View(0), 303),
                through([8, 8, 8, 8], 3, Through::View(1), 304),
            ],
        ));
        if self.stencils() {
            let mark = Draw {
                marks: true,
                ..draw([16, 0, 16, 32], Some(3), 0x5a)
            };
            passes.push((
                "marked".into(),
                0,
                false,
                vec![
                    draw([0, 0, 16, 32], Some(1), 305),
                    mark,
                    draw([16, 24, 16, 8], Some(2), 306),
                ],
            ));
        }
        passes
    }

    /// The uniform of a draw into level `level`: one over the level's size, how far its samples lie
    /// from the pixel, their distance from there, the level they read of what is bound, the word,
    /// and the format's codes.
    fn uniform(&self, level: u32, draw: &Draw) -> Vec<u8> {
        let scale = 1.0 / (SIDE >> level) as f32;
        let spread = scale * 0.25;
        let read = match draw.from {
            None => 0,
            Some((level, Through::Whole | Through::Both)) => level,
            Some((level, Through::View(view))) => level - VIEWS[view][0],
        };
        let mut bytes: Vec<u8> = [scale, scale, 0.0, 0.0, spread, spread, read as f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        bytes.extend(draw.word.to_le_bytes());
        bytes.extend(self.codes().to_le_bytes());
        bytes.extend((1.0 / self.codes()).to_le_bytes());
        bytes
    }

    fn steps(&self, handles: &Handles, level: u32, draws: &[Draw]) -> Vec<RenderStep> {
        let mut steps = Vec::new();
        // What the encoder has set: Metal's validation layer reports a set of the same again.
        let side = SIDE >> level;
        let (mut bound, mut set, mut tested) = (None, None, None);
        let (mut reference, mut over) = (0, [0, 0, side, side]);
        for draw in draws {
            let texture = draw.from.map(|(_, through)| match through {
                Through::Whole | Through::Both => handles.pyramid,
                Through::View(view) => handles.views[view],
            });
            if let Some(texture) = texture.filter(|&t| bound.replace(t) != Some(t)) {
                steps.push(RenderStep::FragmentTexture { texture, index: 0 });
            }
            if matches!(draw.from, Some((_, Through::Both))) {
                let [texture, _] = handles.views;
                steps.push(RenderStep::FragmentTexture { texture, index: 1 });
            }
            let function = match (draw.from, draw.marks) {
                (None, _) => 0,
                (Some(_), true) => 3,
                (Some((_, Through::Both)), _) => 2,
                (Some(_), false) => 1,
            };
            if set.replace(function) != Some(function) {
                steps.push(RenderStep::Pipeline(handles.pipelines[function]));
            }
            if tested.replace(draw.marks) != Some(draw.marks) {
                let state = handles.tests[usize::from(draw.marks)];
                steps.push(RenderStep::DepthStencilState(state));
            }
            let marked = draw.word & 0xff;
            if self.stencils() && std::mem::replace(&mut reference, marked) != marked {
                steps.push(RenderStep::StencilReference(marked));
            }
            if std::mem::replace(&mut over, draw.area) != draw.area {
                let [x, y, width, height] = draw.area.map(u64::from);
                steps.push(RenderStep::Scissor(ScissorBox::new(x, y, width, height)));
            }
            steps.extend([
                RenderStep::FragmentBytes {
                    bytes: self.uniform(level, draw),
                    index: 0,
                },
                RenderStep::triangle(),
            ]);
        }
        steps
    }

    /// The passes' render passes.
    fn render_passes(&self, handles: &Handles) -> Vec<RenderPass> {
        (self.passes().into_iter())
            .map(|(_, level, loads, draws)| {
                let load = match loads {
                    true => LoadAction::Load,
                    false => LoadAction::Clear,
                };
                let place = AttachmentPlace::level(level);
                let depth = PassDepth {
                    load,
                    ..PassDepth::cleared(handles.pyramid, CLEAR).placed(place)
                };
                let mut pass = RenderPass::clearing(Vec::new()).with_depth(depth);
                if self.stencils() {
                    let stencil = PassStencil::cleared(handles.pyramid, CLEAR_STENCIL);
                    pass = pass.with_stencil(PassStencil {
                        load,
                        ..stencil.placed(place)
                    });
                }
                pass.drawing(self.steps(handles, level, &draws))
            })
            .collect()
    }

    /// The reads of the texture after a pass into `level`: the site's leaf, the aspect, and the
    /// layout of its bytes. The stencil is read of level 0 alone.
    fn reads(&self, level: u32) -> Vec<(&'static str, Plane, ByteLayout)> {
        let side = SIDE >> level;
        let layout = |aspect, element: Element| {
            let row = side * element.size();
            ByteLayout::image(aspect, [side, side], element, side, row, Gaps::Compared)
        };
        let (plane, element) = match self.format {
            PixelFormat::Depth16Unorm => (Plane::Whole, Element::U16),
            PixelFormat::Depth32FloatStencil8 => (Plane::Depth, Element::F32),
            _ => (Plane::Whole, Element::F32),
        };
        let mut reads = vec![("depth", plane, layout(Aspect::Depth, element))];
        if self.stencils() && level == 0 {
            let stencil = layout(Aspect::Stencil, Element::U8);
            reads.push(("stencil", Plane::Stencil, stencil));
        }
        reads
    }
}

/// The bytes a layout of [`DepthPyramid::reads`] covers.
fn bytes_of(layout: &ByteLayout, level: u32) -> usize {
    let side = SIDE >> level;
    (side * side * layout.element.size()) as usize
}

impl Case for DepthPyramid {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[&[WHOLE, FILL, STEP, PAIR, MARK].join("+")])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes("pyramid", &self.target().words()));
        for [first, levels] in VIEWS {
            let view = format!("levels {first}, {levels}");
            inputs.push(Input::bytes(format!("view:{first}"), view.as_bytes()));
        }
        for function in FUNCTIONS {
            let words = self.pipeline(function).words();
            inputs.push(Input::bytes(format!("pipeline:{function}"), &words));
        }
        // The handles only tell the states and the textures apart.
        let handles = Handles {
            pyramid: Handle(1),
            views: [2, 3].map(Handle),
            pipelines: [4, 5, 6, 7].map(Handle),
            tests: [8, 9].map(Handle),
        };
        for (pass, (site, ..)) in self.render_passes(&handles).iter().zip(self.passes()) {
            inputs.push(Input::bytes(format!("pass:{site}"), &pass.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let mut pipelines = [Handle(0); 4];
        for (state, function) in pipelines.iter_mut().zip(FUNCTIONS) {
            let at = format!("pipeline/{function}");
            let made_state = side.render_pipeline(library, &self.pipeline(function));
            *state = made(sites, &at, made_state)?;
        }
        let mut states = [Handle(0); 2];
        for (state, marks) in states.iter_mut().zip([false, true]) {
            let at = format!("state/{}", if marks { "marks" } else { "writes" });
            *state = made(
                sites,
                &at,
                side.depth_stencil_state(&tests(marks, self.stencils())),
            )?;
        }
        let pyramid = made(sites, "pyramid", side.target(&self.target()))?;
        let mut views = [Handle(0); 2];
        for (view, levels) in views.iter_mut().zip(VIEWS) {
            let at = format!("view/{}", levels[0]);
            *view = made(sites, &at, side.texture_view(pyramid, &self.view(levels)))?;
        }
        let handles = Handles {
            pyramid,
            views,
            pipelines,
            tests: states,
        };
        let (mut work, mut reads) = (Vec::new(), Vec::new());
        let passes = self.passes().into_iter().zip(self.render_passes(&handles));
        for ((site, level, ..), pass) in passes {
            work.push(RenderWork::Pass(pass));
            for (leaf, plane, layout) in self.reads(level) {
                let at = format!("buffer/{site}/{leaf}");
                let size = bytes_of(&layout, level);
                let texels = made(sites, &at, side.zeroed_buffer(size))?;
                work.push(RenderWork::ReadTexture {
                    texture: pyramid,
                    into: texels,
                    offset: 0,
                    row_pitch: (SIDE >> level) * layout.element.size(),
                    size: [SIDE >> level; 2],
                    plane,
                    at: ReadAt::new(level, 0),
                });
                reads.push((format!("{site}/{leaf}"), texels, size, layout));
            }
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        if let Some((at, failure)) = (outcome.refused.iter().enumerate())
            .find_map(|(at, refused)| Some((at, refused.as_ref()?)))
        {
            // A site of its own, which the comparison reads: a run that only stopped here would
            // leave the refusal out of the transcript.
            call(
                sites,
                &format!("pieces/{at}"),
                Err::<(), _>(failure.clone()),
                |()| Value::Absent,
            )?;
        }
        let mut texels = Node::branch("texels", Vec::new());
        for (site, from, size, layout) in reads {
            let stored = call(
                sites,
                &format!("read-back/{site}"),
                side.read_buffer(from, 0, size),
                |_| Value::Absent,
            )?;
            texels = texels.with(Node::leaf(site, Observed::bytes(stored, layout)));
        }
        sites.push(texels);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::Recording;

    /// What Metal recorded is what the draws leave one after another, each sample of the level its
    /// uniform names.
    #[test]
    fn metal_samples_the_level_the_uniform_names() {
        ROWS.iter().for_each(holds);
    }

    fn holds(case: &DepthPyramid) {
        let name = case.name;
        let recording: Recording = crate::recording::read(name)
            .unwrap_or_else(|why| panic!("{name}: no recording ({why})"));
        let answer = (recording.answers.first()).unwrap_or_else(|| panic!("{name}: no answer"));
        assert_eq!(answer.outcomes.len(), 1, "{name}: more than one outcome");
        let root = &answer.outcomes[0].transcript.root;
        let texels = (root.child("texels")).unwrap_or_else(|| panic!("{name}: no texels"));
        let cleared = (CLEAR * f64::from(case.codes())).round() as u32;
        let mut held: Vec<Vec<u32>> = (0..LEVELS)
            .map(|level| vec![0; ((SIDE >> level) * (SIDE >> level)) as usize])
            .collect();
        let mut stencil = vec![0u8; (SIDE * SIDE) as usize];
        for (site, level, loads, draws) in case.passes() {
            let side = SIDE >> level;
            if !loads {
                held[level as usize].fill(cleared);
                if level == 0 {
                    stencil.fill(CLEAR_STENCIL as u8);
                }
            }
            for draw in draws {
                let before = held.clone();
                let [left, top, width, height] = draw.area;
                let area =
                    (top..top + height).flat_map(|y| (left..left + width).map(move |x| (y, x)));
                for (y, x) in area {
                    // A sample `dx` and `dy` quarters into the pixel, of the level read.
                    let sample = |from: u32, dx: u32, dy: u32| {
                        let read = SIDE >> from;
                        let at = |place: u32| (place * read / (4 * side)).min(read - 1);
                        let texel = at(y * 4 + dy) * read + at(x * 4 + dx);
                        before[from as usize][texel as usize]
                    };
                    let code = match draw.from {
                        None => x * 1031 + y * 4099 + draw.word,
                        Some((from, _)) if draw.marks => {
                            if sample(from, 2, 2) & 1 == 0 {
                                stencil[(y * side + x) as usize] = draw.word as u8;
                            }
                            continue;
                        }
                        Some((from, Through::Both)) => {
                            sample(0, 1, 1) + sample(from, 1, 1) * 3 + draw.word
                        }
                        Some((from, _)) => {
                            sample(from, 1, 1)
                                + sample(from, 3, 1) * 3
                                + sample(from, 1, 3) * 5
                                + sample(from, 3, 3) * 7
                                + draw.word
                        }
                    };
                    held[level as usize][(y * side + x) as usize] = code & 0xffff;
                    if level == 0 {
                        stencil[(y * side + x) as usize] = draw.word as u8;
                    }
                }
            }
            let recorded = |leaf: &str| {
                let node = texels.child(&format!("{site}/{leaf}"));
                let node = node.unwrap_or_else(|| panic!("{name}: no {leaf} of {site}"));
                match &node.observed.value {
                    Value::Bytes(bytes) => bytes.to_vec(),
                    _ => panic!("{name}: the {leaf} of {site} holds no bytes"),
                }
            };
            let codes = held[level as usize].iter();
            let depths: Vec<u8> = match case.format {
                PixelFormat::Depth16Unorm => codes
                    .flat_map(|&code| (code as u16).to_le_bytes())
                    .collect(),
                _ => codes
                    .flat_map(|&code| (code as f32 / case.codes()).to_le_bytes())
                    .collect(),
            };
            assert!(recorded("depth") == depths, "{name}: {site}: the depths");
            if case.stencils() && level == 0 {
                assert!(
                    recorded("stencil") == stencil,
                    "{name}: {site}: the stencil"
                );
            }
        }
    }
}
