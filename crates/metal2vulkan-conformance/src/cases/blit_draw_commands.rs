//! The blit encoder's three indirect-command-buffer calls over a buffer of **draws**, beside
//! [`super::blit_indirect_commands`], whose buffers hold dispatches.
//!
//! The one case encodes `COMMANDS` draws by hand, each a rectangle over its own quarter of an 8 by
//! 8 target in its own colour, and every leg takes such a buffer, a target of its own and one pass
//! that clears the target and executes the leg's range:
//!
//! | leg | what a blit does first | what is executed | the quarters drawn |
//! |---|---|---|---|
//! | `encoded` | nothing | every command | all four |
//! | `reset-middle` | resets commands 1 and 2 | every command | the first and the last |
//! | `optimized-middle` | optimizes commands 1 and 2 | those two | the second and the third |
//! | `reset-then-optimized` | resets command 2, then optimizes every command | every command | all but the third |
//! | `copied-middle` | copies commands 1 and 2 over commands 2 and 3 of a buffer of unencoded ones | those two | the second and the third |
//!
//! A quarter no command drew holds the clear, so the texels say which commands ran, with which
//! rectangle and which colour: a copied command carries both. The blit is a command buffer's
//! earlier piece and the pass its later one, so what is read is the call's effect on the GPU's
//! timeline.
//!
//! An optimized range is executed as the range it was optimized as, which is how Apple's
//! documentation of `optimizeIndirectCommandBuffer:withRange:` has a program use it.
//!
//! Nothing here can hang or fault a GPU: every range lies inside its buffer's commands
//! (`every_range_lies_inside_its_buffer`), each draw is six vertices of one instance of a fixture
//! without a loop, the pipeline is made for indirect commands, every command sets it, and the
//! copy's two buffers have one descriptor.

use super::indirect_commands::{
    commands_inputs, encoding_node, first_refusal, first_refused_piece, fixture_inputs,
    program_node, shaders_of,
};
use crate::case::{made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::case::{STAGE_FRAGMENT, STAGE_VERTEX};
use crate::fixture::Fixture;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites};
use metal2vulkan::metal::{IndirectCommandType, PixelFormat, PrimitiveType};

/// The owned fixture the draws take: `tob_rect`, a rectangle from a buffer's two clip-space
/// corners, and `tob_solid`, the colour a fragment buffer holds.
const FIXTURE: &str = "tob_renders";

/// Commands every buffer of the case holds.
const COMMANDS: u64 = 4;

/// The target's side in texels, and its format, whose codes survive a store unchanged.
const SIDE: u32 = 8;
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// Bytes of a row of the target's texels, and of all of them.
const ROW: u32 = SIDE * 4;
const TEXELS: usize = (ROW * SIDE) as usize;

/// The clear's code in every channel, which no command's colour holds.
const CLEAR: u8 = 7;

/// The commands' rectangles, a quarter of the target each, as the corners `(x, y)` and `(z, w)`.
const RECTS: [[f32; 4]; COMMANDS as usize] = [
    [-1.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 1.0],
    [-1.0, -1.0, 0.0, 0.0],
    [0.0, -1.0, 1.0, 0.0],
];

/// The commands' colours, each channel a whole code over 255 and no two channels alike.
const COLORS: [[u8; 4]; COMMANDS as usize] = [
    [16, 64, 112, 200],
    [160, 208, 224, 240],
    [32, 80, 128, 176],
    [48, 96, 144, 192],
];

/// Bytes between one command's `float4` and the next, in both buffers.
const FLOAT4_STRIDE: u64 = 16;

/// A range of commands: the first and how many.
type Commands = (u64, u64);

/// What a leg's blit does before its pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Blit {
    /// `resetCommandsInBuffer:withRange:`.
    Reset(Commands),
    /// `optimizeIndirectCommandBuffer:withRange:`.
    Optimize(Commands),
    /// `copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:`: a range, and the
    /// command of a second buffer it lands at.
    Copy(Commands, u64),
}

/// One leg: its site's name, its blits, and the range its pass executes.
struct Leg {
    name: &'static str,
    blits: &'static [Blit],
    executed: Commands,
}

/// The legs of the module's table.
const LEGS: [Leg; 5] = [
    Leg {
        name: "encoded",
        blits: &[],
        executed: (0, COMMANDS),
    },
    Leg {
        name: "reset-middle",
        blits: &[Blit::Reset((1, 2))],
        executed: (0, COMMANDS),
    },
    Leg {
        name: "optimized-middle",
        blits: &[Blit::Optimize((1, 2))],
        executed: (1, 2),
    },
    Leg {
        name: "reset-then-optimized",
        blits: &[Blit::Reset((2, 1)), Blit::Optimize((0, COMMANDS))],
        executed: (0, COMMANDS),
    },
    Leg {
        name: "copied-middle",
        blits: &[Blit::Copy((1, 2), 2)],
        executed: (2, 2),
    },
];

impl Leg {
    /// The words a freshness check covers: every blit and the executed range.
    fn words(&self) -> Vec<u8> {
        format!("{}: {:?} then {:?}\n", self.name, self.blits, self.executed).into_bytes()
    }

    /// Whether the leg copies into a second buffer, which its pass then executes from.
    fn copies(&self) -> bool {
        (self.blits.iter()).any(|blit| matches!(blit, Blit::Copy(..)))
    }

    /// The leg's program: its blits, then the pass over `target`, then the texels' read-back.
    ///
    /// `encoded` is the buffer holding the draws and `copied` the one a copy lands in.
    fn work(&self, held: &Held, encoded: Handle, copied: Option<Handle>) -> Vec<RenderWork> {
        let executed = copied.unwrap_or(encoded);
        let mut work: Vec<RenderWork> = (self.blits.iter())
            .map(|blit| match *blit {
                Blit::Reset((first, count)) => RenderWork::ResetCommands {
                    commands: encoded,
                    first,
                    count,
                },
                Blit::Optimize((first, count)) => RenderWork::OptimizeCommands {
                    commands: encoded,
                    first,
                    count,
                },
                Blit::Copy((first, count), into_index) => RenderWork::CopyCommands {
                    from: encoded,
                    first,
                    count,
                    into: executed,
                    into_index,
                },
            })
            .collect();
        let steps = vec![
            RenderStep::UseBuffer {
                buffer: held.rects,
                write: false,
                stages: STAGE_VERTEX,
            },
            RenderStep::UseBuffer {
                buffer: held.colors,
                write: false,
                stages: STAGE_FRAGMENT,
            },
            RenderStep::ExecuteCommands {
                commands: executed,
                first: self.executed.0,
                count: self.executed.1,
            },
        ];
        let clear = [f64::from(CLEAR) / 255.0; 4];
        work.push(RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(held.target, clear)]).drawing(steps),
        ));
        work.push(RenderWork::ReadTexture {
            texture: held.target,
            into: held.read_back,
            offset: 0,
            row_pitch: ROW,
            size: [SIDE, SIDE],
            plane: Plane::Whole,
            at: ReadAt::BASE,
        });
        work
    }
}

/// The objects every leg's program names.
struct Held {
    target: Handle,
    rects: Handle,
    colors: Handle,
    read_back: Handle,
}

/// The rectangles' bytes, one `float4` a command.
fn rect_bytes() -> Vec<u8> {
    RECTS
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect()
}

/// The colours' bytes, one `float4` a command, each channel its code over 255.
fn color_bytes() -> Vec<u8> {
    (COLORS.iter().flatten())
        .flat_map(|code| (f32::from(*code) / 255.0).to_le_bytes())
        .collect()
}

/// Both buffers' descriptor: draws of primitives, one vertex buffer and one fragment buffer,
/// nothing inherited.
fn descriptor() -> IcbDescriptor {
    IcbDescriptor {
        command_types: IndirectCommandType::DRAW,
        max_vertex_buffer_bind_count: 1,
        max_fragment_buffer_bind_count: 1,
        ..IcbDescriptor::new()
    }
}

/// The one colour attachment the pipeline carries.
const COLOR: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

/// The pipeline every command sets, with `supportIndirectCommandBuffers`.
fn pipeline_spec() -> RenderPipelineSpec<'static> {
    RenderPipelineSpec::new("tob_rect", "tob_solid", &COLOR).for_indirect_commands()
}

/// The target every leg draws into.
fn target_spec() -> TargetSpec {
    TargetSpec::plain(FORMAT, [SIDE, SIDE])
}

/// The draws: command `at` binds the rectangle and the colour `at`.
fn draws(pipeline: Handle, rects: Handle, colors: Handle) -> Vec<EncodedCommand> {
    (0..COMMANDS)
        .map(|at| {
            EncodedCommand::Render(vec![
                RenderCommandStep::Pipeline(pipeline),
                RenderCommandStep::VertexBuffer {
                    buffer: rects,
                    offset: at * FLOAT4_STRIDE,
                    index: 0,
                },
                RenderCommandStep::FragmentBuffer {
                    buffer: colors,
                    offset: at * FLOAT4_STRIDE,
                    index: 0,
                },
                RenderCommandStep::Draw {
                    primitive: PrimitiveType::Triangle,
                    first: 0,
                    count: 6,
                    instances: 1,
                    base_instance: 0,
                },
            ])
        })
        .collect()
}

/// As many commands with nothing encoded, which is what a copy lands in.
fn unencoded() -> Vec<EncodedCommand> {
    (0..COMMANDS)
        .map(|_| EncodedCommand::Render(Vec::new()))
        .collect()
}

/// The layout a leg's texels are read under: one element a channel, so a diff names the pixel and
/// the channel.
fn layout() -> ByteLayout {
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIDE, SIDE, 1],
        },
        element: Element::U8,
        row_offset: 0,
        row_elements: ROW,
        row_pitch: ROW,
        rows: SIDE,
        image_pitch: ROW * SIDE,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// A buffer of `commands`, its encoding's answers a site of `name`.
fn encoded_commands(
    side: &mut dyn Side,
    sites: &mut Sites,
    name: &str,
    commands: &[EncodedCommand],
) -> Result<Handle, Abort> {
    let made =
        (side.indirect_command_buffer(&descriptor(), commands)).map_err(|failure| Abort {
            at: name.to_owned(),
            failure,
        })?;
    let answers = encoding_node(commands, &made.refused);
    sites.push(Node::branch(name.to_owned(), Vec::new()).with(answers));
    match first_refusal(commands, &made.refused) {
        Some((at, failure)) => Err(Abort {
            at: format!("{name}/{at}"),
            failure,
        }),
        None => Ok(made.commands),
    }
}

/// The case of the module's table.
pub struct BlitDrawCommands;

impl Case for BlitDrawCommands {
    fn name(&self) -> &'static str {
        "blit-indirect-draw-commands"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shaders_of(FIXTURE, "tob_solid")
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs(FIXTURE)?;
        let commands = draws(Handle(0), Handle(1), Handle(2));
        inputs.extend(commands_inputs(&descriptor(), &commands));
        inputs.push(Input::bytes("render-pipeline", &pipeline_spec().words()));
        inputs.push(Input::bytes("target", &target_spec().words()));
        inputs.push(Input::bytes("buffer:rects", &rect_bytes()));
        inputs.push(Input::bytes("buffer:colors", &color_bytes()));
        inputs.push(Input::bytes("clear", &[CLEAR]));
        let legs: Vec<u8> = LEGS.iter().flat_map(Leg::words).collect();
        inputs.push(Input::bytes("legs", &legs));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = (Fixture::new(FIXTURE).loaded()).map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.render_pipeline(library, &pipeline_spec()),
        )?;
        let rects = made(sites, "buffer:rects", side.buffer(&rect_bytes()))?;
        let colors = made(sites, "buffer:colors", side.buffer(&color_bytes()))?;
        let commands = draws(pipeline, rects, colors);
        for leg in &LEGS {
            let name = leg.name;
            let target = made(
                sites,
                &format!("target:{name}"),
                side.target(&target_spec()),
            )?;
            let read_back = made(
                sites,
                &format!("buffer:{name}"),
                side.buffer(&vec![0; TEXELS]),
            )?;
            let encoded = encoded_commands(side, sites, &format!("commands:{name}"), &commands)?;
            let copied = match leg.copies() {
                true => Some(encoded_commands(
                    side,
                    sites,
                    &format!("copied-into:{name}"),
                    &unencoded(),
                )?),
                false => None,
            };
            let held = Held {
                target,
                rects,
                colors,
                read_back,
            };
            let work = leg.work(&held, encoded, copied);
            let at = |site: String| format!("leg:{name}/{site}");
            let outcome = side.render(&work).map_err(|failure| Abort {
                at: at("program".to_owned()),
                failure,
            })?;
            let answered =
                Node::branch(format!("leg:{name}"), Vec::new()).with(program_node(&work, &outcome));
            if let Some((site, failure)) = first_refused_piece(&work, &outcome) {
                sites.push(answered);
                return Err(Abort {
                    at: at(site),
                    failure,
                });
            }
            let read = (side.read_buffer(read_back, 0, TEXELS)).map_err(|failure| Abort {
                at: at("texels".to_owned()),
                failure,
            })?;
            sites.push(answered.with(Node::leaf("texels", Observed::bytes(read, layout()))));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The commands `range` names.
    fn named((first, count): Commands) -> std::ops::Range<u64> {
        first..first + count
    }

    /// The commands of the encoded buffer whose quarters `leg`'s pass draws, by its blits: a slot
    /// of the executed buffer holds the command that was encoded or copied into it, or none.
    fn drawn(leg: &Leg) -> BTreeSet<u64> {
        let mut encoded: Vec<Option<u64>> = (0..COMMANDS).map(Some).collect();
        let mut copied: Vec<Option<u64>> = vec![None; COMMANDS as usize];
        for blit in leg.blits {
            match *blit {
                Blit::Reset(range) => named(range).for_each(|at| encoded[at as usize] = None),
                Blit::Optimize(_) => {}
                Blit::Copy(range, into) => named(range)
                    .zip(into..)
                    .for_each(|(from, to)| copied[to as usize] = encoded[from as usize]),
            }
        }
        let executed = if leg.copies() { copied } else { encoded };
        named(leg.executed)
            .filter_map(|at| executed[at as usize])
            .collect()
    }

    /// A range past a buffer's commands is a call Metal's documentation does not define, and one a
    /// GPU can fault on.
    #[test]
    fn every_range_lies_inside_its_buffer() {
        for leg in &LEGS {
            let mut ranges = vec![leg.executed];
            for blit in leg.blits {
                match *blit {
                    Blit::Reset(range) | Blit::Optimize(range) => ranges.push(range),
                    Blit::Copy(range, into) => ranges.extend([range, (into, range.1)]),
                }
            }
            for range in ranges {
                assert!(range.1 > 0, "{}: {range:?}", leg.name);
                assert!(named(range).end <= COMMANDS, "{}: {range:?}", leg.name);
            }
        }
    }

    /// Every leg draws the quarters the module's table gives it, so a call that did nothing, or
    /// did it to another command, reads as another leg's texels.
    #[test]
    fn each_leg_draws_the_quarters_its_row_names() {
        let rows: Vec<(&str, Vec<u64>)> = (LEGS.iter())
            .map(|leg| (leg.name, drawn(leg).into_iter().collect()))
            .collect();
        let expected = [
            ("encoded", vec![0, 1, 2, 3]),
            ("reset-middle", vec![0, 3]),
            ("optimized-middle", vec![1, 2]),
            ("reset-then-optimized", vec![0, 1, 3]),
            ("copied-middle", vec![1, 2]),
        ];
        assert_eq!(rows, expected);
    }
}
