//! What the commands of one execution of an indirect command buffer read back out of the colour
//! attachment they draw into.
//!
//! `fragment_fetch`'s `fetch_ordered` returns half of the `[[color(0)]]` it reads, and Metal orders
//! that read after every earlier fragment of the pixel. A command of an indirect command buffer is
//! a draw, so `N` commands of the fullscreen triangle halve each texel `N` times, whether the pass
//! draws them or one `executeCommandsInBuffer:withRange:` runs them.
//!
//! The target is a private `RGBA16Float` cleared to powers of two, so every halving is exact in
//! the format, on any device, and no byte of the case can differ by a conversion's rounding. The
//! commands inherit the encoder's pipeline state and its vertex buffer.
//!
//! Four passes, each over a target of its own: four direct draws; one execution of four commands;
//! one of the middle two; and a draw, an execution of two and a draw.
//!
//! Nothing here can fault a GPU: four render passes of at most four triangles over a 16² target, no
//! loop in either fixture, and four blits.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::transcript::{
    Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value,
};
use metal2vulkan::metal::{IndirectCommandType, PixelFormat, PrimitiveType};

/// The fixture the vertex function comes from, and the function: Metal's fullscreen triangle at a
/// depth its vertex buffer holds.
const VERTEX: (&str, &str) = ("rt6_resolves", "rt6_resolve_full");

/// The fixture the fetch comes from, and the function that returns half of `[[color(0)]]`.
const FRAGMENT: (&str, &str) = ("fragment_fetch", "fetch_ordered");

/// The triangle's depth, which the pass attaches none for.
const Z: f32 = 0.5;

/// The targets' side.
const SIDE: u32 = 16;

/// The targets' format, and the bytes of one of its texels.
const FORMAT: PixelFormat = PixelFormat::RGBA16Float;
const TEXEL: u32 = 8;

/// The bytes of a target.
const BYTES: usize = (SIDE * SIDE * TEXEL) as usize;

/// What every target is cleared to.
const CLEAR: [f64; 4] = [1.0, 0.5, 0.25, 2.0];

/// The commands the buffer holds.
const COMMANDS: u32 = 4;

/// What one pass draws, in order.
#[derive(Clone, Copy)]
enum Drawing {
    /// So many direct draws.
    Draws(u32),
    /// One execution of `count` commands from `first`.
    Execution { first: u64, count: u64 },
}

/// The passes: the site each is under and what it draws.
const PASSES: [(&str, &[Drawing]); 4] = [
    ("draws", &[Drawing::Draws(COMMANDS)]),
    (
        "execution",
        &[Drawing::Execution {
            first: 0,
            count: COMMANDS as u64,
        }],
    ),
    (
        "execution-of-the-middle",
        &[Drawing::Execution { first: 1, count: 2 }],
    ),
    (
        "execution-between-draws",
        &[
            Drawing::Draws(1),
            Drawing::Execution { first: 0, count: 2 },
            Drawing::Draws(1),
        ],
    ),
];

/// The case.
pub struct FetchCommands;

/// The buffer's descriptor: plain draws that inherit the encoder's state and buffers.
fn descriptor() -> IcbDescriptor {
    IcbDescriptor {
        command_types: IndirectCommandType::DRAW,
        inherit_pipeline_state: true,
        inherit_buffers: true,
        ..IcbDescriptor::new()
    }
}

/// The buffer's commands, each the fullscreen triangle.
fn commands() -> Vec<EncodedCommand> {
    let draw = RenderCommandStep::Draw {
        primitive: PrimitiveType::Triangle,
        first: 0,
        count: 3,
        instances: 1,
        base_instance: 0,
    };
    vec![EncodedCommand::Render(vec![draw]); COMMANDS as usize]
}

/// A target: a private one a shader also reads, as a fetch does.
fn target() -> TargetSpec {
    TargetSpec::read(FORMAT, [SIDE, SIDE])
}

/// The pipeline's attachment.
fn colors() -> [Option<ColorState>; 1] {
    [Some(ColorState::new(FORMAT))]
}

/// The pipeline, which an indirect command buffer's commands may draw with.
fn pipeline(fetch: Handle, colors: &[Option<ColorState>]) -> RenderPipelineSpec<'_> {
    let mut spec = RenderPipelineSpec::of(
        StageFunction::named(VERTEX.1),
        Some(StageFunction::of(fetch, FRAGMENT.1)),
        colors,
    );
    spec.support_indirect_command_buffers = true;
    spec
}

/// The fixture and entry point of `of`.
fn fixture((name, entry): (&'static str, &'static str)) -> Fixture {
    Fixture { name, entry }
}

/// The layout a target is read under: one element a channel.
fn layout() -> ByteLayout {
    let pitch = SIDE * TEXEL;
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIDE, SIDE, 1],
        },
        element: Element::U16,
        row_offset: 0,
        row_elements: pitch / Element::U16.size(),
        row_pitch: pitch,
        rows: SIDE,
        image_pitch: SIDE * pitch,
        images: 1,
        gaps: Gaps::Compared,
    }
}

impl Case for FetchCommands {
    fn name(&self) -> &'static str {
        "fetch-commands"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notice set alone, as `fetch-ordered`'s: the note says what a venue leaves unordered
        // within one draw, and no command overlaps itself.
        vec![crate::replay::notice_allowance(
            Degradation::UnorderedFetchWithinDraw.code(),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for of in [VERTEX, FRAGMENT] {
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{}{extension}", of.0),
                    entry: of.1.to_owned(),
                    source_sha256: crate::sha256_hex(fixture(of).text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for (label, of) in [("vertex", VERTEX), ("fetch", FRAGMENT)] {
            for (name, extension) in [("air", RUNTIME_TEXT), ("air-typed", METAL_TEXT)] {
                inputs.push(Input {
                    name: format!("{label}:{name}"),
                    digest: Digest::sha256(fixture(of).text(extension)?.as_bytes()),
                });
            }
        }
        let colors = colors();
        let passes: Vec<u8> = (PASSES.iter())
            .flat_map(|(_, drawings)| drawings.iter())
            .flat_map(|drawing| match *drawing {
                Drawing::Draws(draws) => [0, u64::from(draws)],
                Drawing::Execution { first, count } => [1 + first, count],
            })
            .flat_map(u64::to_le_bytes)
            .collect();
        let clear: Vec<u8> = (CLEAR.iter())
            .flat_map(|channel| channel.to_bits().to_le_bytes())
            .collect();
        inputs.extend([
            Input::bytes("target", &target().words()),
            // The fetch library's number only names the spec whose words these are.
            Input::bytes("pipeline", &pipeline(Handle(1), &colors).words()),
            Input::bytes("commands:descriptor", &descriptor().words()),
            Input::bytes(
                "commands",
                &(commands().iter())
                    .flat_map(EncodedCommand::words)
                    .collect::<Vec<u8>>(),
            ),
            Input::bytes("buffer:z", &Z.to_le_bytes()),
            Input::bytes("passes", &passes),
            Input::bytes("clear", &clear),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let mut libraries = [None; 2];
        for (at, (site, of)) in [("library/vertex", VERTEX), ("library/fetch", FRAGMENT)]
            .into_iter()
            .enumerate()
        {
            let source = fixture(of).loaded().map_err(|why| Abort {
                at: site.to_owned(),
                failure: Failure::named("FixtureNotRead", why),
            })?;
            libraries[at] = Some(made(sites, site, side.library(&source.source()))?);
        }
        let [Some(vertex), Some(fetch)] = libraries else {
            unreachable!("both libraries are made above");
        };
        let colors = colors();
        let state = made(
            sites,
            "pipeline",
            side.render_pipeline(vertex, &pipeline(fetch, &colors)),
        )?;
        let z = made(sites, "buffer/z", side.buffer(&Z.to_le_bytes()))?;
        let encoded = made(
            sites,
            "command-buffer",
            side.indirect_command_buffer(&descriptor(), &commands()),
        )?;
        if let Some(failure) = encoded.refused.iter().flatten().flatten().next() {
            return Err(Abort {
                at: "command-buffer/drawPrimitives".to_owned(),
                failure: failure.clone(),
            });
        }

        let mut work = Vec::new();
        let mut reads = Vec::new();
        for (pass, drawings) in PASSES {
            let color = made(sites, &format!("target/{pass}"), side.target(&target()))?;
            // Metal leaves the encoder's state undefined after an execution, so each drawing
            // states it again.
            let mut steps = Vec::new();
            for drawing in drawings {
                steps.push(RenderStep::Pipeline(state));
                steps.push(RenderStep::vertex_buffer(z, 0));
                match *drawing {
                    Drawing::Draws(draws) => {
                        steps.extend((0..draws).map(|_| RenderStep::triangle()));
                    }
                    Drawing::Execution { first, count } => {
                        steps.push(RenderStep::ExecuteCommands {
                            commands: encoded.commands,
                            first,
                            count,
                        });
                    }
                }
            }
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(color, CLEAR)]).drawing(steps),
            ));
            let texels = made(sites, &format!("buffer/{pass}"), side.zeroed_buffer(BYTES))?;
            work.push(RenderWork::ReadTexture {
                texture: color,
                into: texels,
                offset: 0,
                row_pitch: SIDE * TEXEL,
                size: [SIDE, SIDE],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
            reads.push((pass, texels));
        }

        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let mut program = Node::branch("program", Vec::new()).with(Node::leaf(
            "status",
            Observed::value(outcome.status.clone()),
        ));
        for (at, (piece, refused)) in work.iter().zip(&outcome.refused).enumerate() {
            if let Some(failure) = refused {
                program = program.with(Node::leaf(
                    format!("{at}-{}", piece.call()),
                    Observed::value(failure.recorded()),
                ));
            }
        }
        if let Some(error) = &outcome.error {
            program = program.with(Node::leaf("error", Observed::value(error.clone())));
        }
        sites.push(program);

        for (pass, texels) in reads {
            let stored = call(
                sites,
                &format!("read-back/{pass}"),
                side.read_buffer(texels, 0, BYTES),
                |_| Value::Absent,
            )?;
            sites.push(
                Node::branch(pass, Vec::new())
                    .with(Node::leaf("texels", Observed::bytes(stored, layout()))),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::Recording;

    /// Metal's texels: every command of an execution halves what the one before it left, as a
    /// direct draw does, so each pass's texels are its clear halved once a triangle.
    #[test]
    fn metal_orders_the_fetches_of_an_execution_s_commands() {
        let name = FetchCommands.name();
        let recording: Recording = crate::recording::read(name)
            .unwrap_or_else(|why| panic!("{name}: no recording ({why})"));
        let answer = (recording.answers.first()).unwrap_or_else(|| panic!("{name}: no answer"));
        assert_eq!(answer.outcomes.len(), 1, "{name}: more than one outcome");
        let root = &answer.outcomes[0].transcript.root;
        for (pass, drawings) in PASSES {
            let node = (root.child(pass))
                .and_then(|pass| pass.child("texels"))
                .unwrap_or_else(|| panic!("{name}: no texels of {pass}"));
            let Value::Bytes(bytes) = &node.observed.value else {
                panic!("{name}: the texels of {pass} hold no bytes");
            };
            let triangles: u32 = (drawings.iter())
                .map(|drawing| match *drawing {
                    Drawing::Draws(draws) => draws,
                    Drawing::Execution { count, .. } => count as u32,
                })
                .sum();
            // A power of two in the half format is its exponent alone.
            let texel: Vec<u8> = (CLEAR.iter())
                .map(|channel| (channel.log2() as i32 + 15 - triangles as i32) as u16)
                .flat_map(|exponent| (exponent << 10).to_le_bytes())
                .collect();
            assert_eq!(bytes.len(), BYTES, "{name}: {pass}");
            assert!(
                bytes.chunks(TEXEL as usize).all(|held| held == texel),
                "{name}: {pass}: {triangles} halvings of {CLEAR:?}"
            );
        }
    }
}
