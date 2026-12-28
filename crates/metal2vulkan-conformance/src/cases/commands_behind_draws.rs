//! `commands-behind-another-command-buffer-s-draws`: the lists an indirect command buffer draws at
//! the start of a command buffer, behind what the command buffer committed before it ended with.
//!
//! Sixteen command buffers of one queue are encoded, then committed one after another with none
//! waited for. Each even one draws ahead: a strip of plain vertices, a strip of indices of 16 or of 32
//! bits with a restart in it, a list, or the strip of an indirect command buffer. Each odd one begins
//! with an execution of a list of indices, then executes another list, draws the first list with no
//! indirect command buffer and executes the second again. Index 0 comes first in one list; the
//! other holds 0xffff, a vertex like any other in a list of either index type. Or it begins with a
//! strip's execution, before the two lists', or with that of a list without indices whose last
//! triangle begins at vertex 0xffff.
//!
//! Metal's lists restart nowhere, whatever a strip before them restarts at. A vertex lies where the
//! low four bits of its index say and each draw has a band of its own, so a triangle that is lost or made
//! of other corners shows.
//!
//! # Why this family is safe
//!
//! No index reads memory, every draw is of ten indices or 65,538 vertices at most, and the commands are encoded whole
//! before any runs.

use crate::case::{Abort, Handle, STAGE_VERTEX};
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    ColorState, PassColor, Queued, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec, ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{IndexType, IndirectCommandType, PixelFormat, PrimitiveType};
use IndexType::{UInt16, UInt32};
use PrimitiveType::{Triangle, TriangleStrip};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: Indirect command buffers (rendering), from Apple3
        Scene::new("commands-behind-another-command-buffer-s-draws", behind),
    ]
}

/// The fixture whose vertex function places a vertex by the low four bits of its index.
const FIXTURE: &str = "primitive_restart";
/// The sides of what a draw covers.
const BAND: [u32; 2] = [32, 8];
/// The command buffers of a row, in pairs, and the bands of one.
const PAIRS: u32 = 8;
const BANDS: u32 = 5;
/// A strip over the third block and half of the first, the all-ones index of its type between.
const STRIPS: [(IndexType, &[u32]); 2] = [
    (UInt16, &[4, 5, 6, 7, 0xffff, 0, 1, 2]),
    (UInt32, &[4, 5, 6, 7, 0xffff_ffff, 0, 1, 2]),
];
/// Half of the first block and half of the third; the latter and a triangle that has 0xffff for a corner.
/// No edge meets a pixel's centre.
const LISTS: [&[u32]; 2] = [&[0, 1, 2, 4, 5, 6], &[4, 5, 6, 8, 0xffff, 12]];

/// The vertices of a list without indices.
const PAST: u32 = 0x1_0002;

/// What a command buffer behind begins with.
#[derive(Clone, Copy)]
enum Begins {
    /// The execution of `LISTS`' first or second.
    List(usize),
    Strip,
    Past,
}

/// What a command buffer ahead ends with.
#[derive(Clone, Copy)]
enum Ahead {
    Plain,
    Strip(usize),
    List,
    Command,
}

/// A draw of all of `indices`.
#[derive(Clone, Copy)]
struct Indexed {
    primitive: PrimitiveType,
    index_type: IndexType,
    count: u32,
    indices: Handle,
}

impl Indexed {
    fn new(
        b: &mut Bench<'_>,
        primitive: PrimitiveType,
        (index_type, indices): (IndexType, &[u32]),
    ) -> Result<Indexed, Abort> {
        let bytes: Vec<u8> = (indices.iter())
            .flat_map(|index| match index_type {
                UInt16 => index.to_le_bytes()[..2].to_vec(),
                UInt32 => index.to_le_bytes().to_vec(),
            })
            .collect();
        Ok(Indexed {
            primitive,
            index_type,
            count: indices.len() as u32,
            indices: b.buffer(&bytes)?,
        })
    }

    fn drawn(self) -> RenderStep {
        RenderStep::DrawIndexed {
            primitive: self.primitive,
            count: self.count,
            index_type: self.index_type,
            indices: self.indices,
            offset: 0,
            instances: 1,
            base_vertex: 0,
            base_instance: 0,
        }
    }

    fn command(self) -> EncodedCommand {
        EncodedCommand::Render(vec![RenderCommandStep::DrawIndexed {
            primitive: self.primitive,
            count: self.count,
            index_type: self.index_type,
            indices: self.indices,
            offset: 0,
            instances: 1,
            base_vertex: 0,
            base_instance: 0,
        }])
    }
}

/// The viewport of band `at`.
fn band(at: u32) -> RenderStep {
    let [width, height] = BAND.map(f64::from);
    let origin = [0.0, f64::from(at) * height];
    RenderStep::Viewport(ViewportRect::new(origin, [width, height]))
}

fn behind(b: &mut Bench<'_>) {
    let aheads = [
        ("a-plain-strip", Ahead::Plain),
        ("a-strip-of-16-bits", Ahead::Strip(0)),
        ("a-strip-of-32-bits", Ahead::Strip(1)),
        ("a-list", Ahead::List),
        ("a-command-s-strip", Ahead::Command),
    ];
    for (name, ahead) in aheads {
        for (bits, index_type) in [("16", UInt16), ("32", UInt32)] {
            for (of, begins) in [
                ("0-first", Begins::List(0)),
                ("0xffff-first", Begins::List(1)),
                ("a-strip-first", Begins::Strip),
                ("no-indices-first", Begins::Past),
            ] {
                let row = format!("{name}/lists-of-{bits}-bits/{of}");
                b.row(&row, |b| run(b, ahead, index_type, begins));
            }
        }
    }
}

/// A row: `ahead` in each even command buffer, and in each odd one lists of `index_type` behind what it
/// `begins` with.
fn run(
    b: &mut Bench<'_>,
    ahead: Ahead,
    index_type: IndexType,
    begins: Begins,
) -> Result<(), Abort> {
    let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
    let functions = ["primitive_restart_place", "primitive_restart_shade"];
    let spec = RenderPipelineSpec::new(functions[0], functions[1], &colors);
    let state = b.pipeline(FIXTURE, &spec.for_indirect_commands())?;
    let first = match begins {
        Begins::List(at) => at,
        Begins::Strip | Begins::Past => 0,
    };
    let lists = [
        Indexed::new(b, Triangle, (index_type, LISTS[first]))?,
        Indexed::new(b, Triangle, (index_type, LISTS[1 - first]))?,
    ];
    let strip = match ahead {
        Ahead::Strip(at) => STRIPS[at],
        _ => STRIPS[0],
    };
    let strip = Indexed::new(b, TriangleStrip, strip)?;
    let descriptor = IcbDescriptor {
        command_types: IndirectCommandType::DRAW | IndirectCommandType::DRAW_INDEXED,
        inherit_pipeline_state: true,
        inherit_buffers: true,
        ..IcbDescriptor::new()
    };
    let past = RenderCommandStep::Draw {
        primitive: Triangle,
        first: 0,
        count: PAST,
        instances: 1,
        base_instance: 0,
    };
    let [one, other] = lists.map(Indexed::command);
    let encoded = [
        one,
        other,
        strip.command(),
        EncodedCommand::Render(vec![past]),
    ];
    let commands = b.commands(&descriptor, &encoded)?;
    let uses = |indices: Handle| RenderStep::UseBuffer {
        buffer: indices,
        write: false,
        stages: STAGE_VERTEX,
    };
    let executes = |first: u64| RenderStep::ExecuteCommands {
        commands,
        first,
        count: 1,
    };
    let size = [BAND[0], BAND[1] * BANDS * PAIRS];
    let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, size))?;
    let mut queued = Vec::new();
    for pair in 0..PAIRS {
        let mut steps = vec![RenderStep::Pipeline(state), band(BANDS * pair)];
        match ahead {
            Ahead::Plain => steps.push(RenderStep::Draw {
                primitive: TriangleStrip,
                first: 0,
                count: 4,
                instances: 1,
            }),
            Ahead::Strip(_) => steps.push(strip.drawn()),
            Ahead::List => steps.push(lists[0].drawn()),
            Ahead::Command => steps.extend([uses(strip.indices), executes(2)]),
        }
        let mut behind = vec![RenderStep::Pipeline(state)];
        behind.extend([lists[0], lists[1], strip].map(|draw| uses(draw.indices)));
        let [first, other] = [executes(0), executes(1)];
        let draws = match begins {
            Begins::List(_) => [first, other.clone(), lists[0].drawn(), other],
            Begins::Strip => [executes(2), first, other, lists[0].drawn()],
            Begins::Past => [executes(3), first, other, lists[0].drawn()],
        };
        for (at, draw) in (1..).zip(draws) {
            behind.extend([band(BANDS * pair + at), draw]);
        }
        for steps in [steps, behind] {
            let color = match queued.is_empty() {
                true => PassColor::cleared(target, [0.0; 4]),
                false => PassColor::loaded(target),
            };
            let pass = RenderPass::clearing(vec![color]).drawing(steps);
            queued.push(Queued {
                other: false,
                work: vec![RenderWork::Pass(pass)],
            });
        }
    }
    b.render_on_queues(&queued)?;
    let texels = b.texels(target, size, Element::U32, 4)?;
    let places = texels.chunks(16).map(|texel| texel[0]).collect();
    b.shows("places", places, Element::U8, size[0]);
    Ok(())
}
