//! The order commands of an indirect command buffer draw in where a kernel gave each its pipeline
//! state: 1,024 commands over one target, whose states add to it, subtract from it or replace some of
//! its channels, so that what is left at the end the order alone decides.
//!
//! - `in-turn`: states that add and subtract, one after the other.
//! - `lot-N`: runs of one of four states of chance lengths, with commands that are reset between them.
//! - `two-ranges`: the range in two executions with a draw of the encoder's own between them.
//! - `changed`: a second kernel of the same command buffer gives a third of the commands other states
//!   between two passes that execute them all.
//! - `counted`: a visibility mode counts the samples of an execution with those of a draw on either
//!   side of it, the next one's those of an execution alone.
//! - `behind-a-read-of-its-depth`: a draw of the encoder's own, whose vertex function reads the depth
//!   the pass attaches and no draw of it writes, before the execution.
//!
//! `command-states-beside-two-planes` executes those of `in-turn` in a pass that attaches a texture
//! over a surface's two planes beside the target, which every state leaves as it is (`loaded`).
//!
//! `command-states-behind-a-slice-read` executes them in a pass over one slice of a texture, behind a
//! draw of the encoder's own whose fragment function reads the other slice (`another-slice`).
//!
//! `command-states-behind-an-attachment-read` executes them in a pass that loads its target, behind a
//! draw of the encoder's own whose fragment function reads the target itself (`the-target`). That
//! draw's state writes nothing, as Metal's validation layer warns of a draw that writes the attachment
//! it reads, so the texels it read are not seen. What the row shows is that commands behind such a
//! draw draw in their order over what the pass loaded, as they do behind any other.
//!
//! Every command covers the target with numbers of its own (`shader_programs/indirect_draw_states`),
//! of 0 to 63 of a channel's 255, which each state adds, subtracts or writes exactly.
//!
//! # Why this family is safe
//!
//! No function loops, and the kernel reads and writes fixed places. An executed command is encoded
//! whole or reset, and nothing outside the target is written.

use super::by_lot::Lot;
use crate::case::{Abort, ArgumentSlot, Handle, PlaneTexture};
use crate::degradation::Degradation;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor};
use crate::render::{
    AttachmentPlace, Blend, ColorState, Dispatch, PassColor, PassDepth, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::{LoadAction, VisibilityResultMode};
use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, IndirectCommandType, PixelFormat, PrimitiveType,
    TextureType,
};

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
mod tests;

/// The cases.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: Indirect command buffers (rendering), from Apple3
        Scene::new("command-states-in-order", orders),
        Scene::new("command-states-beside-two-planes", beside_planes)
            .announcing(&[Degradation::PlaneSampleConversion]),
        Scene::new("command-states-behind-a-slice-read", behind_a_slice),
        Scene::new("command-states-behind-an-attachment-read", behind_its_own),
    ]
}

const FIXTURE: &str = "shader_programs/indirect_draw_states";
const COMMANDS: u32 = 1024;
const SIZE: [u32; 2] = [8, 8];
/// The places of the states that add and that subtract, among the four.
const ADDS: u32 = 0;
const SUBTRACTS: u32 = 1;
const STATES: u32 = 4;
/// The states the kernel's argument buffer has members for.
const ROOM: usize = 8;
/// What a plan says of a command it resets, and of one it leaves alone.
const RESET: u32 = u32::MAX;
const LEFT: u32 = u32::MAX - 1;

/// What a row's work names.
struct Objects {
    states: Vec<Handle>,
    kernel: Handle,
    commands: Handle,
    /// The argument buffer of the commands and the states.
    held: Handle,
    /// The number the fragment functions of every command mix in.
    seed: Handle,
    target: Handle,
}

impl Objects {
    fn new(b: &mut Bench<'_>, seed: u32) -> Result<Objects, Abort> {
        Objects::beside(b, seed, None, None)
    }

    /// The same, for passes with a second colour attachment of format `second` and a depth attachment
    /// of format `depth`, which no command writes.
    fn beside(
        b: &mut Bench<'_>,
        seed: u32,
        second: Option<PixelFormat>,
        depth: Option<PixelFormat>,
    ) -> Result<Objects, Abort> {
        let color = ColorState::new(PixelFormat::RGBA8Unorm);
        let one = BlendFactor::One;
        let subtract = (one, one, BlendOperation::ReverseSubtract);
        let mut states = Vec::new();
        for color in [
            color.blended(Blend::added(one, one)),
            color.blended(Blend::separate(subtract, subtract)),
            color.masked(ColorWriteMask::RED),
            color.masked(ColorWriteMask::GREEN | ColorWriteMask::ALPHA),
        ] {
            let mut colors = vec![Some(color)];
            colors.extend(second.map(|f| Some(ColorState::new(f).masked(ColorWriteMask::NONE))));
            let spec = RenderPipelineSpec::new("ids_vertex", "ids_fragment", &colors)
                .depth_stencil(depth, None);
            states.push(b.pipeline(FIXTURE, &spec.for_indirect_commands())?);
        }
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW,
            inherit_buffers: true,
            ..IcbDescriptor::new()
        };
        let empty = vec![EncodedCommand::Render(Vec::new()); COMMANDS as usize];
        let commands = b.commands(&descriptor, &empty)?;
        // The kernel's struct: the commands and room for `ROOM` states.
        let mut held = vec![ArgumentSlot::Commands(commands)];
        held.extend((states.iter()).map(|&state| ArgumentSlot::RenderPipeline(state)));
        held.resize(1 + ROOM, ArgumentSlot::Plain(0));
        Ok(Objects {
            kernel: b.kernel(FIXTURE, "ids_encode")?,
            held: b.arguments(&held)?,
            seed: b.words(&[seed])?,
            target: b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?,
            states,
            commands,
        })
    }

    /// The kernel's dispatch that gives each command what `plan` says.
    fn choose(&self, b: &mut Bench<'_>, plan: &[u32]) -> Result<RenderWork, Abort> {
        Ok(RenderWork::Dispatch(Dispatch {
            pipeline: self.kernel,
            buffers: vec![(self.held, 0), (b.words(plan)?, 0)],
            textures: Vec::new(),
            grid: [plan.len() as u32, 1, 1],
            threads: [1; 3],
        }))
    }

    /// A pass over the target, cleared or as it is, of `steps`.
    fn pass(&self, clears: bool, steps: Vec<RenderStep>) -> RenderWork {
        let mut color = PassColor::cleared(self.target, [0.25, 0.5, 0.75, 1.0]);
        if !clears {
            color.load = LoadAction::Load;
        }
        let seed = RenderStep::FragmentBuffers {
            buffers: vec![(self.seed, 0)],
            first: 0,
        };
        let steps = [seed].into_iter().chain(steps).collect();
        RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps))
    }

    fn executes(&self, first: u32, count: u32) -> RenderStep {
        RenderStep::ExecuteCommands {
            commands: self.commands,
            first: first.into(),
            count: count.into(),
        }
    }

    fn shows(&self, b: &mut Bench<'_>, work: &[RenderWork]) -> Result<(), Abort> {
        b.render(work)?;
        b.shows_texels("left", self.target, SIZE, Element::U8, 4)
    }
}

/// The states that add and subtract, one after the other.
fn in_turn() -> Vec<u32> {
    (0..COMMANDS)
        .map(|at| [ADDS, SUBTRACTS][at as usize % 2])
        .collect()
}

/// Runs of one state of 1 to 8 commands, a reset one behind each eighth run.
fn runs(lot: &mut Lot) -> Vec<u32> {
    let mut plan = Vec::new();
    while plan.len() < COMMANDS as usize {
        let (state, length) = (lot.below(STATES), 1 + lot.below(8));
        plan.extend((0..length).map(|_| state));
        if lot.one_in(8) {
            plan.push(RESET);
        }
    }
    plan.truncate(COMMANDS as usize);
    plan
}

fn orders(b: &mut Bench<'_>) {
    b.row("in-turn", |b| {
        let objects = Objects::new(b, 1)?;
        let chosen = objects.choose(b, &in_turn())?;
        let pass = objects.pass(true, vec![objects.executes(0, COMMANDS)]);
        objects.shows(b, &[chosen, pass])
    });
    for at in 0..4 {
        b.row(&format!("lot-{at}"), |b| {
            let objects = Objects::new(b, 2 + at)?;
            let chosen = objects.choose(b, &runs(&mut Lot::of_row(at)))?;
            let pass = objects.pass(true, vec![objects.executes(0, COMMANDS)]);
            objects.shows(b, &[chosen, pass])
        });
    }
    b.row("two-ranges", |b| {
        let objects = Objects::new(b, 6)?;
        let chosen = objects.choose(b, &runs(&mut Lot::of_row(4)))?;
        let between = [
            RenderStep::Pipeline(objects.states[SUBTRACTS as usize]),
            RenderStep::DrawInstanced {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            },
        ];
        let steps = [objects.executes(100, 411)]
            .into_iter()
            .chain(between)
            .chain([objects.executes(511, 500)])
            .collect();
        objects.shows(b, &[chosen, objects.pass(true, steps)])
    });
    b.row("changed", |b| {
        let objects = Objects::new(b, 7)?;
        let mut lot = Lot::of_row(5);
        let first = objects.choose(b, &runs(&mut lot))?;
        let changes: Vec<u32> = (0..COMMANDS)
            .map(|_| match lot.one_in(3) {
                true => lot.below(STATES),
                false => LEFT,
            })
            .collect();
        let second = objects.choose(b, &changes)?;
        let pass = |clears| objects.pass(clears, vec![objects.executes(0, COMMANDS)]);
        objects.shows(b, &[first, pass(true), second, pass(false)])
    });
    b.row("counted", |b| {
        let objects = Objects::new(b, 8)?;
        let chosen = objects.choose(b, &runs(&mut Lot::of_row(6)))?;
        let mode = |offset| RenderStep::VisibilityResultMode {
            mode: VisibilityResultMode::Counting,
            offset,
        };
        let one = || RenderStep::DrawInstanced {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 3,
            instances: 1,
        };
        let steps = vec![
            mode(0),
            RenderStep::Pipeline(objects.states[ADDS as usize]),
            one(),
            objects.executes(0, 100),
            one(),
            mode(8),
            objects.executes(100, 924),
        ];
        let counts = b.words(&[1; 6])?;
        let pass = match objects.pass(true, steps) {
            RenderWork::Pass(pass) => RenderWork::Pass(pass.counting_into(counts)),
            other => other,
        };
        objects.shows(b, &[chosen, pass])?;
        let counted = b.read(counts, 24)?;
        b.shows("passed", counted, Element::U64, 1);
        Ok(())
    });
    b.row("behind-a-read-of-its-depth", |b| {
        let objects = Objects::beside(b, 9, None, Some(PixelFormat::Depth32Float))?;
        let depth = b.target(&TargetSpec::read(PixelFormat::Depth32Float, SIZE))?;
        let chosen = objects.choose(b, &runs(&mut Lot::of_row(7)))?;
        let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
        let reads = RenderPipelineSpec::new("adr_depth_vertex", "adr_flat", &colors)
            .depth_stencil(Some(PixelFormat::Depth32Float), None);
        let reads = b.pipeline("attached_depth_reads", &reads)?;
        let cleared = PassDepth::cleared(depth, 0.25);
        let color = PassColor::cleared(objects.target, [0.25, 0.5, 0.75, 1.0]);
        let before = RenderPass::clearing(vec![color]).with_depth(cleared);
        let steps = vec![
            RenderStep::Pipeline(reads),
            RenderStep::VertexBytes {
                bytes: 0.5f32.to_le_bytes().to_vec(),
                index: 0,
            },
            RenderStep::VertexBytes {
                bytes: [3u32, 5].map(u32::to_le_bytes).concat(),
                index: 1,
            },
            RenderStep::VertexTexture {
                texture: depth,
                index: 0,
            },
            RenderStep::DrawInstanced {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            },
            objects.executes(0, COMMANDS),
        ];
        let loaded = PassDepth {
            load: LoadAction::Load,
            ..cleared
        };
        let pass = match objects.pass(false, steps) {
            RenderWork::Pass(pass) => RenderWork::Pass(pass.with_depth(loaded)),
            other => other,
        };
        objects.shows(b, &[chosen, RenderWork::Pass(before), pass])
    });
}

fn behind_a_slice(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    b.row("another-slice", |b| {
        let mut objects = Objects::new(b, 11)?;
        let shape = TargetShape::array(2);
        let array = b.target(&TargetSpec::read(FORMAT, SIZE).shaped(shape))?;
        objects.target = array;
        let parent = ParentShape {
            texture_type: TextureType::Type2DArray,
            format: FORMAT,
            levels: 1,
            slices: 2,
            is_a_view: false,
        };
        let other = ViewRequest::whole(ViewCall::LevelsSlices, &parent, FORMAT).slices(
            TextureType::Type2D,
            1,
            1,
        );
        let other = b.view(array, &other)?;
        let colors = [Some(ColorState::new(FORMAT))];
        let reads = RenderPipelineSpec::new("lrd_plain_vertex", "lrd_plane", &colors);
        let reads = b.pipeline("layer_reads/layer_reads", &reads)?;
        let mut cleared = PassColor::cleared(array, [0.5, 0.25, 0.125, 1.0]);
        cleared.place = AttachmentPlace::slice(1);
        let before = RenderPass::clearing(vec![cleared]);
        let chosen = objects.choose(b, &in_turn())?;
        // The executing encoder's binding is one that a draw of its own reads too, else Metal's
        // validation layer calls it unused.
        let mut steps = vec![RenderStep::Pipeline(objects.states[0])];
        steps.push(RenderStep::DrawInstanced {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 3,
            instances: 1,
        });
        steps.extend([
            RenderStep::Pipeline(reads),
            RenderStep::FragmentTexture {
                texture: other,
                index: 0,
            },
            RenderStep::DrawInstanced {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            },
            objects.executes(0, COMMANDS),
        ]);
        let pass = objects.pass(true, steps);
        objects.shows(b, &[RenderWork::Pass(before), chosen, pass])
    });
}

fn behind_its_own(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    b.row("the-target", |b| {
        let mut objects = Objects::new(b, 12)?;
        objects.target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        // The draw writes nothing: Metal's validation layer warns of one that writes what it reads.
        let colors = [Some(ColorState::new(FORMAT).masked(ColorWriteMask::NONE))];
        let reads = RenderPipelineSpec::new("lrd_plain_vertex", "lrd_plane", &colors);
        let reads = b.pipeline("layer_reads/layer_reads", &reads)?;
        let mut color = PassColor::cleared(objects.target, [0.25, 0.5, 0.75, 1.0]);
        let before = RenderWork::Pass(RenderPass::clearing(vec![color]));
        color.load = LoadAction::Load;
        let chosen = objects.choose(b, &in_turn())?;
        let one = || RenderStep::DrawInstanced {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 3,
            instances: 1,
        };
        let steps = vec![
            RenderStep::Pipeline(reads),
            RenderStep::FragmentTexture {
                texture: objects.target,
                index: 0,
            },
            one(),
            // A draw of the encoder's own that reads its fragment buffer, as `another-slice`'s.
            RenderStep::fragment_buffer(objects.seed, 0),
            RenderStep::Pipeline(objects.states[ADDS as usize]),
            one(),
            objects.executes(0, COMMANDS),
        ];
        let pass = RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps));
        objects.shows(b, &[before, chosen, pass])
    });
}

fn beside_planes(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGB84202P;
    /// Bytes between the rows of either plane.
    const PITCH: u32 = 64;
    b.row("loaded", |b| {
        let objects = Objects::beside(b, 10, Some(FORMAT), None)?;
        let luma = PITCH * SIZE[1];
        let codes = b.buffer(&vec![128; (luma + luma / 2) as usize])?;
        let planes = b.plane_target(
            codes,
            &PlaneTexture {
                ostype: Some(*b"420f"),
                format: FORMAT.as_raw(),
                size: SIZE,
                plane: 0,
                planes: [(0, u64::from(PITCH)), (u64::from(luma), u64::from(PITCH))],
                conversion: Some((YCbCrRange::Full, YCbCrMatrix::Bt601)),
            },
        )?;
        let chosen = objects.choose(b, &in_turn())?;
        let mut pass = match objects.pass(true, vec![objects.executes(0, COMMANDS)]) {
            RenderWork::Pass(pass) => pass,
            other => return objects.shows(b, &[chosen, other]),
        };
        pass.colors.push(PassColor::loaded(planes));
        objects.shows(b, &[chosen, RenderWork::Pass(pass)])
    });
}
