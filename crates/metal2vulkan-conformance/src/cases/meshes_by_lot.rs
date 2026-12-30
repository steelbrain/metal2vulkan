//! Mesh draws in a chance order: grids of object and mesh threadgroups, payloads, primitives beside
//! the target and those an encoder's cull mode leaves out, and what the slots of an encoder hold for each
//! stage from one draw to the next.
//!
//! `meshes-drawn-by-lot`: twenty-four rows of twelve draws. Before each, up to four setters touch the
//! buffers of the object, mesh, vertex and fragment functions, their offsets or bytes the call copies, the
//! length of the object function's threadgroup memory, the cull mode or the winding; the rest stands as
//! the draws before left it, until an encoder ends. The pipeline changes before every second draw, between
//! a mesh function alone, two that an object function launches by a list (one of triangles, one of points),
//! one whose object function's threads say in threadgroup memory which of them are kept, and a vertex
//! function. A draw names threadgroups, threads, or a grid that a buffer holds. The last threadgroup of an
//! object function's threads may be a part of one; a mesh function's is then left out.
//!
//! Each primitive covers one texel of its own, in the draw's row: the words its object and mesh functions
//! read, which threadgroups made it and out of what grid, the word its fragment function read, and how many
//! primitives drew there, which blending adds up.
//!
//! Beside the device, `lot` works out what is drawn. Where the two part, the row takes setters, draws and
//! encoders' ends away one at a time while they still do, and shows the fewest a wrong answer needs at
//! `smallest`, which Metal's recording has no place of.
//!
//! # Why this family is safe
//!
//! A draw is of at most four object threadgroups of eight threads, which launch at most four mesh
//! threadgroups each, of at most four primitives. Each loop of the fixture ends at eight, every primitive
//! that is counted is written, and every slot a function reads holds a buffer that is long enough.

mod lot;
#[cfg(test)]
mod tests;

use super::by_lot::{shrunk, Lot};
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    Blend, ColorState, MeshPipelineSpec, PassColor, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, TargetSpec, ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use lot::{Draw, Form, Kind, Place, Row, Set, Stage, Turn, ACROSS, DRAWS, PLACES, TEXEL};
use metal2vulkan::metal::{BlendFactor, PixelFormat, PrimitiveType, Winding};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    // Row: Mesh shading, from Apple7
    // Row: Indirect mesh draw arguments, from Apple9
    vec![Scene::new("meshes-drawn-by-lot", rows).announcing(NOTES)]
}

/// Points by a mesh function that states their size: a device whose largest point is below Metal's
/// announces it.
const NOTES: &[Degradation] = &[Degradation::DevicePointSize];

const FIXTURE: &str = "shader_programs/meshes_by_lot";
const ROWS: u32 = 24;
/// The slot of a function's list, and the one of its word.
const LIST: u32 = 0;
const WORD: u32 = 1;
/// The bytes from one place of the lists to the next, and of the words.
const LISTED: u64 = 16;
const WORDS: u64 = 256;
/// The targets' formats: of the words read, of the primitive's names, and of the count.
const TARGETS: [PixelFormat; 3] = [
    PixelFormat::RGBA32Uint,
    PixelFormat::RGBA32Uint,
    PixelFormat::RGBA8Unorm,
];

/// The objects of a row.
struct Objects {
    pipelines: Vec<Handle>,
    /// The lists of the object functions and of the mesh functions.
    lists: [Handle; 2],
    words: Handle,
    /// The grid of each draw that takes it from a buffer.
    grids: Handle,
    targets: Vec<Handle>,
}

fn pipelines(b: &mut Bench<'_>, row: &Row) -> Result<Vec<Handle>, Abort> {
    let one = BlendFactor::One;
    let colors = [
        ColorState::new(TARGETS[0]),
        ColorState::new(TARGETS[1]),
        ColorState::new(TARGETS[2]).blended(Blend::added(one, one)),
    ];
    let mut all = Vec::new();
    for (kind, fragment) in row.pipelines {
        let fragment = format!("ml_fragment_{fragment}");
        let (object, mesh) = match kind {
            Kind::Alone => (None, "ml_mesh_alone"),
            Kind::Triangles => (Some("ml_object_grid"), "ml_mesh_kept"),
            Kind::Points => (Some("ml_object_grid"), "ml_mesh_points"),
            Kind::Kept => (Some("ml_object_kept"), "ml_mesh_kept"),
            Kind::Vertex => {
                let colors = colors.map(Some);
                let spec = RenderPipelineSpec::new("ml_vertex", &fragment, &colors);
                all.push(b.pipeline(FIXTURE, &spec)?);
                continue;
            }
        };
        let [mesh, fragment] = [mesh, &fragment].map(StageFunction::named);
        let mut spec = MeshPipelineSpec::new(mesh, fragment, &colors);
        spec.object = object.map(StageFunction::named);
        all.push(b.mesh_pipeline_of(FIXTURE, &spec)?);
    }
    Ok(all)
}

impl Objects {
    fn new(b: &mut Bench<'_>, row: &Row) -> Result<Objects, Abort> {
        let launches = row.launches.iter().flat_map(|launch| {
            let [x, y, z] = launch.grid;
            [x, y, z, launch.first | launch.kept << 16]
        });
        let launches: Vec<u32> = launches.collect();
        let clusters = (0..).zip(&row.clusters).flat_map(|(at, cluster)| {
            let word = lot::cluster_word(at);
            [cluster.count, cluster.aside, cluster.turned, word]
        });
        let clusters: Vec<u32> = clusters.collect();
        let mut words = vec![0; PLACES as usize * WORDS as usize / 4];
        for (place, words) in (0..).zip(words.chunks_mut(WORDS as usize / 4)) {
            words[0] = lot::word(Place::At(place));
        }
        let grids = row.turns.iter().flat_map(|turn| match turn.drawn {
            Some(Draw::Meshes { grid, .. }) => grid,
            _ => [1; 3],
        });
        let grids: Vec<u32> = grids.collect();
        let pipelines = pipelines(b, row)?;
        let lists = [b.words(&launches)?, b.words(&clusters)?];
        let (words, grids) = (b.words(&words)?, b.words(&grids)?);
        let mut targets = Vec::new();
        for format in TARGETS {
            targets.push(b.target(&TargetSpec::plain(format, [ACROSS, DRAWS]))?);
        }
        Ok(Objects {
            pipelines,
            lists,
            words,
            grids,
            targets,
        })
    }

    /// The call that is `set`.
    fn set(&self, set: Set) -> RenderStep {
        let listed = |place: u32| LISTED * u64::from(place);
        let placed = |place: u32| WORDS * u64::from(place);
        match set {
            Set::Pipeline(at) => RenderStep::Pipeline(self.pipelines[at]),
            Set::List(Stage::Object, place) => RenderStep::ObjectBuffer {
                buffer: self.lists[0],
                offset: listed(place),
                index: LIST,
            },
            Set::List(_, place) => RenderStep::MeshBuffer {
                buffer: self.lists[1],
                offset: listed(place),
                index: LIST,
            },
            Set::ListOffset(stage, place) => offset(stage, listed(place), LIST),
            Set::WordOffset(stage, place) => offset(stage, placed(place), WORD),
            Set::Word(stage, Place::At(place)) => {
                let (buffer, offset, index) = (self.words, placed(place), WORD);
                match stage {
                    Stage::Object => RenderStep::ObjectBuffer {
                        buffer,
                        offset,
                        index,
                    },
                    Stage::Mesh => RenderStep::MeshBuffer {
                        buffer,
                        offset,
                        index,
                    },
                    Stage::Vertex => RenderStep::VertexBuffer {
                        buffer,
                        offset,
                        index,
                    },
                    Stage::Fragment => RenderStep::FragmentBuffer {
                        buffer,
                        offset,
                        index,
                    },
                }
            }
            Set::Word(stage, place) => {
                let words = [lot::word(place), 0, 0, 0];
                let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                let index = WORD;
                match stage {
                    Stage::Object => RenderStep::ObjectBytes { bytes, index },
                    Stage::Mesh => RenderStep::MeshBytes { bytes, index },
                    Stage::Vertex => RenderStep::VertexBytes { bytes, index },
                    Stage::Fragment => RenderStep::FragmentBytes { bytes, index },
                }
            }
            Set::Memory(length) => RenderStep::ObjectThreadgroupMemory { length, index: 0 },
            Set::Cull(mode) => RenderStep::Cull(mode),
            Set::Turned(turned) => RenderStep::FrontFacing(match turned {
                true => Winding::CounterClockwise,
                false => Winding::Clockwise,
            }),
        }
    }

    /// The call that is `draw`, of the turn `at`.
    fn drawn(&self, at: u32, draw: Draw) -> RenderStep {
        match draw {
            Draw::Vertices { first, count } => RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 3 * first,
                count: 3 * count,
                instances: 1,
            },
            Draw::Meshes {
                form,
                grid,
                object,
                mesh,
            } => match form {
                Form::Threadgroups => RenderStep::DrawObjectThreadgroups {
                    groups: grid,
                    object,
                    mesh,
                },
                Form::Threads => RenderStep::DrawObjectThreads {
                    threads: grid,
                    object,
                    mesh,
                },
                Form::Held => RenderStep::DrawObjectThreadgroupsIndirect {
                    buffer: self.grids,
                    offset: u64::from(12 * at),
                    object,
                    mesh,
                },
            },
        }
    }

    /// The words of each texel behind `turns`.
    fn texels(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Vec<Vec<u32>>, Abort> {
        let mut work = Vec::new();
        for turns in turns.chunk_by(|_, next| !next.begins) {
            let mut steps = Vec::new();
            for turn in turns {
                steps.extend(turn.sets.iter().map(|&set| self.set(set)));
                let Some(draw) = turn.drawn else {
                    continue;
                };
                steps.push(RenderStep::Viewport(ViewportRect::new(
                    [0.0, turn.at.into()],
                    [ACROSS.into(), 1.0],
                )));
                steps.push(self.drawn(turn.at, draw));
            }
            let colors = self.targets.iter().map(|&target| match work.is_empty() {
                true => PassColor::cleared(target, [0.0; 4]),
                false => PassColor::loaded(target),
            });
            let pass = RenderPass::clearing(colors.collect());
            work.push(RenderWork::Pass(pass.drawing(steps)));
        }
        b.render(&work)?;
        let size = [ACROSS, DRAWS];
        let read = b.texels(self.targets[0], size, Element::U32, 4)?;
        let names = b.texels(self.targets[1], size, Element::U32, 4)?;
        let drawn = b.texels(self.targets[2], size, Element::U8, 4)?;
        let texels = read.chunks(16).zip(names.chunks(16)).zip(drawn.chunks(4));
        let texels = texels.map(|((read, names), drawn)| {
            let words = [read, names].concat();
            let words = words.as_chunks::<4>().0.iter();
            let words = words.map(|word| u32::from_le_bytes(*word));
            words.chain([drawn[0].into()]).collect()
        });
        Ok(texels.collect())
    }
}

/// The call that moves the buffer of a stage's slot.
fn offset(stage: Stage, offset: u64, index: u32) -> RenderStep {
    match stage {
        Stage::Object => RenderStep::ObjectBufferOffset { offset, index },
        Stage::Mesh => RenderStep::MeshBufferOffset { offset, index },
        Stage::Vertex => RenderStep::VertexBufferOffset { offset, index },
        Stage::Fragment => RenderStep::FragmentBufferOffset { offset, index },
    }
}

fn hex(words: &[u32]) -> String {
    let words: Vec<_> = words.iter().map(|word| format!("{word:x}")).collect();
    words.join(" ")
}

/// The texels of a row that something drew, each with its number.
fn drawn_texels(texels: &[Vec<u32>]) -> Vec<String> {
    let texels = texels.iter().enumerate();
    let drawn = texels.filter(|(_, texel)| texel[TEXEL - 1] != 0);
    let lines = drawn.map(|(at, texel)| format!("{at}: {}", hex(texel)));
    lines.collect()
}

fn rows(b: &mut Bench<'_>) {
    for at in 0..ROWS {
        b.lone_row(&format!("draws-{at}"), |b| {
            let row = Row::new(&mut Lot::of_row(at));
            let objects = Objects::new(b, &row)?;
            let texels = objects.texels(b, &row.turns)?;
            for (at, texels) in texels.chunks(ACROSS as usize).enumerate() {
                b.shows_value(&format!("draw-{at}"), Value::Lines(drawn_texels(texels)));
            }
            let wrong = |texels: &[Vec<u32>], turns: &[Turn]| {
                row.answers(turns).is_some_and(|right| right != texels)
            };
            let Some(parted) = b.parted(&texels, || row.answers(&row.turns)) else {
                return Ok(());
            };
            let sound = |turns: &[Turn]| {
                turns.iter().any(|turn| turn.drawn.is_some()) && row.answers(turns).is_some()
            };
            let smallest = shrunk(parted, row.turns.clone(), sound, |fewer| {
                Ok(wrong(&objects.texels(b, fewer)?, fewer))
            })?;
            let texels = objects.texels(b, &smallest)?;
            let right = row.answers(&smallest).expect("it is sound");
            let lines = lines(&row, &smallest, &texels, &right);
            b.shows_value("smallest", Value::Lines(lines));
            Ok(())
        });
    }
}

fn lines(row: &Row, turns: &[Turn], texels: &[Vec<u32>], right: &[Vec<u32>]) -> Vec<String> {
    let mut lines = Vec::new();
    for turn in turns {
        if turn.begins {
            lines.push("an encoder".to_owned());
        }
        lines.extend(turn.sets.iter().map(|set| match set {
            Set::Pipeline(at) => format!("the pipeline {:?}", row.pipelines[*at]),
            set => format!("{set:?}"),
        }));
        lines.extend(turn.drawn.map(|draw| format!("{}: {draw:?}", turn.at)));
    }
    lines.push(format!("launches {:?}", row.launches));
    lines.push(format!("clusters {:?}", row.clusters));
    let pairs = texels.iter().zip(right).enumerate();
    for (at, (texel, right)) in pairs.filter(|(_, (texel, right))| texel != right) {
        let (draw, at) = (at / ACROSS as usize, at % ACROSS as usize);
        lines.push(format!("{draw}, {at}: {} for {}", hex(texel), hex(right)));
    }
    lines
}
