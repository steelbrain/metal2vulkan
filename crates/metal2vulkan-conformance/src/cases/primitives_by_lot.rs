//! Primitives drawn by lot: where each goes, what is left of it, and what its fragments are told.
//!
//! - `primitives-drawn-by-lot`: forty rows of ten draws into three layers of one target. A draw takes
//!   triangles, strips or points, in the vertices' order or by indices of 16 or 32 bits, strips with
//!   indices that start them again, from a base vertex and a base instance, one instance to three, its
//!   counts from the call or from a buffer. The vertex function names each instance's layer and
//!   viewport, gives each vertex a w of its own, and in half of the draws cuts by two planes. Between
//!   the draws the face culled, the winding, and the viewports with their scissor rectangles change by
//!   chance or stand as they were, and now and then an encoder ends and another begins with Metal's
//!   defaults.
//! - `primitives-drawn-by-lot-in-the-targets-plane`: eight rows of their like, whose fragments take two
//!   of the interpolated numbers in the target's plane, where the other case has all in perspective.
//!
//! A texel holds the draw, the primitive, the face, the layer, the viewport, the first vertex's number
//! and instance, the pixel, what was interpolated in the target's plane and in perspective, and a
//! point's coordinate. The row shows a hash of each layer. Beside the device, `left` works the
//! texels out; where the two part, the row takes draws and setters away while they still do, and shows
//! the fewest a wrong answer needs at `smallest`, which Metal's recording has no place of.
//!
//! # Why every answer is exact
//!
//! A vertex lies on a corner between pixels, and no sloped edge is drawn whose two axes hold the same
//! power of two, so none passes through a pixel's centre (`crosses_no_centre`); no plane does either.
//! Every w is a power of two, and what is interpolated is a whole number at each centre once it is
//! multiplied. A point's sides lie between pixels, and a plane keeps it whole or not at all.
//!
//! # Why this family is safe
//!
//! No function loops, a draw has at most 13 elements and 3 instances, every vertex it names lies in
//! the table, every index in its buffer, and every scissor rectangle in the target.

use super::by_lot::{shrunk, Lot, Turn as AnyTurn};
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetShape, TargetSpec, ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use metal2vulkan::metal::{
    CullMode, IndexType, PixelFormat, PrimitiveTopologyClass, PrimitiveType, Winding,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("primitives-drawn-by-lot", primitives).announcing(&[
            Degradation::ClippedCoverageSplit,
            Degradation::DeviceInterpolation,
            Degradation::DevicePointSize,
        ]),
        Scene::new("primitives-drawn-by-lot-in-the-targets-plane", in_plane).announcing(&[
            Degradation::ClippedCoverageSplit,
            Degradation::DeviceInterpolation,
            Degradation::DevicePointSize,
        ]),
    ]
}

const FIXTURE: &str = "shader_programs/primitives_by_lot";
const ROWS: u32 = 40;
const DRAWS: u32 = 10;
const SIDE: i32 = 16;
const LAYERS: u32 = 3;
/// The most viewports a draw goes to.
const VIEWPORTS: u32 = 3;
/// The table's vertices.
const TABLE: usize = 512;
/// The eighths a viewport has along each axis.
const EIGHTHS: i32 = 8;

/// A setter between the draws.
#[derive(Clone, Debug, PartialEq)]
enum Set {
    Cull(CullMode),
    Winding(Winding),
    Places(Vec<Site>),
}

/// A viewport and its scissor rectangle, in pixels: origin and size.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Site {
    viewport: [[i32; 2]; 2],
    scissor: [[i32; 2]; 2],
}

impl Site {
    /// Metal's defaults: the whole target.
    const WHOLE: Site = Site {
        viewport: [[0; 2], [SIDE; 2]],
        scissor: [[0; 2], [SIDE; 2]],
    };

    /// Twice the pixel a place in eighths lies at.
    fn twice(&self, at: [i32; 2]) -> [i32; 2] {
        let [origin, size] = self.viewport;
        [0, 1].map(|axis| 2 * (origin[axis] + at[axis] * size[axis] / EIGHTHS))
    }

    /// Whether the scissor rectangle takes the pixel.
    fn takes(&self, pixel: [i32; 2]) -> bool {
        let [origin, size] = self.scissor;
        (0..2).all(|axis| (origin[axis]..origin[axis] + size[axis]).contains(&pixel[axis]))
    }
}

/// The encoder's state.
#[derive(Clone, Debug, PartialEq)]
struct State {
    cull: CullMode,
    winding: Winding,
    places: Vec<Site>,
}

impl State {
    fn new() -> Self {
        Self {
            cull: CullMode::None,
            winding: Winding::Clockwise,
            places: vec![Site::WHOLE],
        }
    }

    /// Set `set`; whether that changed anything.
    fn takes(&mut self, set: &Set) -> bool {
        let before = self.clone();
        match set {
            Set::Cull(cull) => self.cull = *cull,
            Set::Winding(winding) => self.winding = *winding,
            Set::Places(places) => self.places.clone_from(places),
        }
        *self != before
    }
}

/// A vertex: its place in eighths of the viewport, and the power of two its w is.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Vertex {
    at: [i32; 2],
    w: u32,
}

/// `[factor, summand, count]` of what an instance goes to.
type Spread = [u32; 3];

fn spread([factor, summand, count]: Spread, instance: u32) -> u32 {
    (instance * factor + summand) % count
}

#[derive(Clone, Debug, PartialEq)]
struct Draw {
    primitive: PrimitiveType,
    /// The vertices, which take the table's places from `first` on.
    vertices: Vec<Vertex>,
    first: u32,
    /// The table's place of each element, less `first`, or none where an index starts a strip again;
    /// without an index type they are the vertices in their order.
    elements: Vec<Option<u32>>,
    index: Option<IndexType>,
    base_vertex: i32,
    base_instance: u32,
    instances: u32,
    /// The counts come from a buffer.
    indirect: bool,
    layer: Spread,
    viewport: Spread,
    /// What an instance moves by.
    moves: [i32; 2],
    /// Each keeps where `x * plane[0] + y * plane[1]` is `plane[2]` or more.
    planes: Option<[[i32; 3]; 2]>,
    /// A point's.
    size: i32,
}

type Turn = AnyTurn<Set, Draw>;

/// Whether an edge between two of a square viewport's eighths passes through no pixel's centre: it is
/// upright or level, or its axes hold powers of two of their own.
fn crosses_no_centre(from: [i32; 2], to: [i32; 2]) -> bool {
    let along = [to[0] - from[0], to[1] - from[1]];
    along.contains(&0) || along[0].trailing_zeros() != along[1].trailing_zeros()
}

impl Lot {
    fn site(&mut self) -> Site {
        let mut site = Site::WHOLE;
        // As wide as it is high: [`crosses_no_centre`] is of the eighths.
        if self.one_in(2) {
            site.viewport = [
                [0, 1].map(|_| self.below(EIGHTHS as u32 + 1) as i32),
                [EIGHTHS; 2],
            ];
        }
        for axis in 0..2 {
            let (from, size) = (site.viewport[0][axis], site.viewport[1][axis]);
            let cut = if self.one_in(3) {
                self.below(4) as i32
            } else {
                0
            };
            let end = if self.one_in(3) {
                self.below(4) as i32
            } else {
                0
            };
            site.scissor[0][axis] = from + cut;
            site.scissor[1][axis] = size - cut - end;
        }
        site
    }

    fn setter(&mut self) -> Set {
        match self.below(4) {
            0 => Set::Cull(self.of(&[CullMode::None, CullMode::Front, CullMode::Back])),
            1 => Set::Winding(self.of(&[Winding::Clockwise, Winding::CounterClockwise])),
            _ => {
                let count = self.of(&[1, VIEWPORTS, VIEWPORTS]);
                Set::Places((0..count).map(|_| self.site()).collect())
            }
        }
    }

    fn vertex(&mut self) -> Vertex {
        Vertex {
            at: [0, 1].map(|_| self.below(16) as i32 - 4),
            w: self.below(3),
        }
    }

    /// A vertex whose edges to the last two of `before` pass through no centre.
    fn joined(&mut self, before: &[Vertex]) -> Vertex {
        loop {
            let next = self.vertex();
            let last = &before[before.len().saturating_sub(2)..];
            if (last.iter()).all(|vertex| crosses_no_centre(vertex.at, next.at)) {
                return next;
            }
        }
    }

    fn spread(&mut self, count: u32) -> Spread {
        [self.below(3), self.below(3), 1 + self.below(count)]
    }

    fn plane(&mut self) -> [i32; 3] {
        let by = self.of(&[
            [1, 0],
            [-1, 0],
            [0, 1],
            [0, -1],
            [1, 2],
            [2, -1],
            [-2, 1],
            [-1, -2],
        ]);
        // Through a corner inside the viewport.
        let through = [0, 1].map(|_| 1 + self.below(7) as i32);
        [by[0], by[1], by[0] * through[0] + by[1] * through[1]]
    }

    /// A draw to at most `viewports`, its vertices in the table from `first` on.
    fn primitives(&mut self, viewports: u32, first: u32) -> Draw {
        let primitive = self.of(&[
            PrimitiveType::Triangle,
            PrimitiveType::TriangleStrip,
            PrimitiveType::TriangleStrip,
            PrimitiveType::Point,
        ]);
        let index = self.of(&[None, Some(IndexType::UInt16), Some(IndexType::UInt32)]);
        let mut vertices: Vec<Vertex> = Vec::new();
        let mut elements = Vec::new();
        let pieces = match primitive {
            PrimitiveType::Triangle => 1 + self.below(4),
            PrimitiveType::TriangleStrip if index.is_some() => 1 + self.below(3),
            PrimitiveType::TriangleStrip => 1,
            _ => 1 + self.below(5),
        };
        for piece in 0..pieces {
            let start = vertices.len();
            let long = match primitive {
                PrimitiveType::Triangle => 3,
                PrimitiveType::TriangleStrip => 2 + self.below(4),
                _ => 1,
            };
            if primitive == PrimitiveType::TriangleStrip && piece > 0 {
                elements.push(None);
            }
            for _ in 0..long {
                let next = if primitive == PrimitiveType::Point {
                    let at = [0, 1].map(|_| 1 + self.below(7) as i32);
                    Vertex {
                        at,
                        ..self.vertex()
                    }
                } else {
                    let piece = vertices[start..].to_vec();
                    self.joined(&piece)
                };
                elements.push(Some(vertices.len() as u32));
                vertices.push(next);
            }
        }
        let indirect = self.one_in(3);
        let mut base_vertex = first as i32;
        if index.is_some() {
            // The vertices lie in the table by a chance order.
            for at in (1..vertices.len()).rev() {
                let with = self.below(at as u32 + 1);
                vertices.swap(at, with as usize);
                for element in elements.iter_mut().flatten() {
                    if *element == at as u32 {
                        *element = with;
                    } else if *element == with {
                        *element = at as u32;
                    }
                }
            }
            base_vertex -= self.below(first + 9) as i32;
        }
        let points = primitive == PrimitiveType::Point;
        Draw {
            primitive,
            vertices,
            first,
            elements,
            index,
            base_vertex,
            // A plain call without indices has no place for one.
            base_instance: if index.is_some() || indirect {
                self.below(4)
            } else {
                0
            },
            instances: 1 + self.below(3),
            indirect,
            layer: self.spread(LAYERS),
            viewport: self.spread(viewports),
            moves: [0, 1].map(|_| if points { 0 } else { self.below(5) as i32 - 2 }),
            planes: self.one_in(2).then(|| [self.plane(), self.plane()]),
            size: self.of(&[2, 4, 8]),
        }
    }
}

/// The turns of row `row`, and the table their vertices lie in.
fn turns(row: u32) -> (Vec<Turn>, Vec<u32>) {
    let mut lot = Lot::of_row(row);
    let (mut state, mut table) = (State::new(), Vec::new());
    let mut turns = Vec::new();
    for at in 0..DRAWS {
        let begins = at == 0 || lot.one_in(5);
        if begins {
            state = State::new();
        }
        let count = if begins { 2 } else { lot.below(3) };
        let sets: Vec<_> = (0..count).map(|_| lot.setter()).collect();
        for set in &sets {
            state.takes(set);
        }
        let draw = lot.primitives(state.places.len() as u32, table.len() as u32);
        table.extend(draw.vertices.iter().map(|vertex| {
            let [x, y] = vertex.at.map(|at| (at + 64) as u32);
            x | y << 8 | vertex.w << 16
        }));
        turns.push(Turn {
            at,
            begins,
            sets,
            drawn: Some(draw),
        });
    }
    table.resize(TABLE, 0);
    (turns, table)
}

/// Whether each draw's viewports are set.
fn sound(turns: &[Turn]) -> bool {
    let mut state = State::new();
    turns.iter().all(|turn| {
        if turn.begins {
            state = State::new();
        }
        for set in &turn.sets {
            state.takes(set);
        }
        (turn.drawn.iter()).all(|draw| draw.viewport[2] as usize <= state.places.len())
    })
}

/// The texels of each layer behind some turns, zeros where nothing was drawn.
type Texels = Vec<[u32; 4]>;

/// What Metal's rules leave of `turns`.
fn left(turns: &[Turn]) -> Texels {
    let mut texels = vec![[0; 4]; (SIDE * SIDE) as usize * LAYERS as usize];
    let mut state = State::new();
    for turn in turns {
        if turn.begins {
            state = State::new();
        }
        for set in &turn.sets {
            state.takes(set);
        }
        if let Some(draw) = &turn.drawn {
            for instance in 0..draw.instances {
                for (at, (corners, turned)) in draw.primitives().into_iter().enumerate() {
                    let told = Told {
                        draw,
                        at: turn.at,
                        instance,
                        primitive: at as u32,
                        turned,
                    };
                    told.fills(&corners, &state, &mut texels);
                }
            }
        }
    }
    texels
}

impl Draw {
    /// The vertices of each primitive, the one that gives the flat values first, and whether they go
    /// the other way round, as every second triangle's of a strip do.
    fn primitives(&self) -> Vec<(Vec<u32>, bool)> {
        let strip = self.primitive == PrimitiveType::TriangleStrip;
        let each = if self.primitive == PrimitiveType::Point {
            1
        } else {
            3
        };
        (self.elements.split(Option::is_none))
            .flat_map(|piece| {
                let step = if strip { 1 } else { each };
                piece.windows(each).step_by(step).enumerate()
            })
            .map(|(at, corners)| {
                let corners = corners.iter().flatten().copied().collect();
                (corners, strip && at % 2 == 1)
            })
            .collect()
    }

    /// Whether the planes keep a place whose numbers are `times` its eighths.
    fn keeps(&self, [x, y]: [i32; 2], times: i32) -> bool {
        let planes = self.planes.iter().flatten();
        planes
            .into_iter()
            .all(|plane| x * plane[0] + y * plane[1] >= times * plane[2])
    }

    /// The bytes of the shader's `Step`.
    fn step(&self, at: u32) -> Vec<u8> {
        let [layer, viewport] = [self.layer, self.viewport].map(|[a, b, c]| [a, b, c, 0]);
        let planes = self
            .planes
            .unwrap_or_default()
            .map(|[x, y, z]| [x, y, z, 0]);
        let signed = [[self.moves[0], self.moves[1], 0, 0], planes[0], planes[1]];
        [[at, self.size as u32, 0, 0], layer, viewport]
            .into_iter()
            .chain(signed.map(|row| row.map(|number| number as u32)))
            .flatten()
            .flat_map(u32::to_le_bytes)
            .collect()
    }
}

/// A primitive of a draw's instance.
struct Told<'a> {
    draw: &'a Draw,
    at: u32,
    instance: u32,
    primitive: u32,
    turned: bool,
}

impl Told<'_> {
    fn fills(&self, corners: &[u32], state: &State, texels: &mut Texels) {
        let draw = self.draw;
        let layer = spread(draw.layer, self.instance);
        let viewport = spread(draw.viewport, self.instance);
        let site = &state.places[viewport as usize];
        let places: Vec<[i32; 2]> = (corners.iter())
            .map(|&corner| {
                let at = draw.vertices[corner as usize].at;
                [0, 1].map(|axis| at[axis] + draw.moves[axis] * self.instance as i32)
            })
            .collect();
        let twice: Vec<[i32; 2]> = places.iter().map(|&at| site.twice(at)).collect();
        // Twice the area, above 0 where the corners go clockwise on the target, whose y goes down.
        let cross = |[a, b]: [[i32; 2]; 2], c: [i32; 2]| {
            (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        };
        let point = twice.len() == 1;
        let area = if point {
            0
        } else {
            let turned = if self.turned { -1 } else { 1 };
            turned * cross([twice[0], twice[1]], twice[2])
        };
        let front = point || (area > 0) == (state.winding == Winding::Clockwise);
        let culled = match state.cull {
            CullMode::Front => !point && front,
            CullMode::Back => !point && !front,
            _ => false,
        };
        if culled || (!point && area == 0) {
            return;
        }
        if point && !draw.keeps(places[0], 1) {
            return;
        }
        // Four times a pixel's centre in eighths of the viewport.
        let quarters = |pixel: [i32; 2]| {
            [0, 1].map(|axis| {
                let [origin, size] = site.viewport.map(|of| of[axis]);
                (2 * (pixel[axis] - origin) + 1) * 2 * EIGHTHS / size
            })
        };
        for y in 0..SIDE {
            for x in 0..SIDE {
                let centre = [2 * x + 1, 2 * y + 1];
                let inside = if point {
                    (0..2).all(|axis| (centre[axis] - twice[0][axis]).abs() < draw.size)
                } else {
                    let sides = [0, 1, 2].map(|at| {
                        let side = cross([twice[at], twice[(at + 1) % 3]], centre);
                        side.signum()
                    });
                    assert!(!sides.contains(&0), "an edge passes through a centre");
                    sides[0] == sides[1] && sides[1] == sides[2]
                };
                if !inside || !site.takes([x, y]) {
                    continue;
                }
                let mut told = quarters([x, y]);
                if point {
                    told = places[0].map(|at| 4 * at);
                } else if !draw.keeps(told, 4) {
                    continue;
                }
                let slope = 3 * told[0] - told[1] + 40;
                let first = (draw.first + corners[0], self.instance + draw.base_instance);
                let mut told = [
                    self.at
                        | self.primitive << 8
                        | u32::from(front) << 16
                        | layer << 17
                        | viewport << 19,
                    first.0 | first.1 << 16,
                    (draw.base_vertex & 0xffff) as u32 | draw.base_instance << 16,
                    (x | y << 4 | told[0] << 8 | told[1] << 14 | slope << 20) as u32,
                ];
                if point {
                    let from = [0, 1].map(|axis| centre[axis] - (twice[0][axis] - draw.size));
                    let [x, y] = from.map(|from| (from * 8 / draw.size) as u32);
                    told[0] |= x << 22 | y << 26;
                }
                let at = layer as i32 * SIDE * SIDE + y * SIDE + x;
                texels[at as usize] = told;
            }
        }
    }
}

/// What the rows of a side draw with.
struct Table {
    /// By whether they draw points, and whether planes cut.
    pipelines: [[Handle; 2]; 2],
    target: Handle,
    vertices: Handle,
}

impl Table {
    fn new(b: &mut Bench<'_>, triangles: &str, vertices: &[u32]) -> Result<Self, Abort> {
        let format = PixelFormat::RGBA32Uint;
        let colors = [Some(ColorState::new(format))];
        let mut pipelines = [[Handle(0); 2]; 2];
        let functions = [
            ["sends_primitive", "sends_primitive_cut"],
            ["sends_point", "sends_point_cut"],
        ];
        let kinds = [
            (triangles, PrimitiveTopologyClass::Triangle),
            ("tells_point", PrimitiveTopologyClass::Point),
        ];
        for ((made, vertex), (fragment, class)) in pipelines.iter_mut().zip(functions).zip(kinds) {
            for (made, vertex) in made.iter_mut().zip(vertex) {
                let spec = RenderPipelineSpec::new(vertex, fragment, &colors).topology_class(class);
                *made = b.pipeline(FIXTURE, &spec)?;
            }
        }
        let size = [SIDE as u32; 2];
        let target = TargetSpec::plain(format, size).shaped(TargetShape::array(LAYERS));
        Ok(Self {
            pipelines,
            target: b.target(&target)?,
            vertices: b.words(vertices)?,
        })
    }

    /// The steps of `draw`.
    fn drawn(&self, b: &mut Bench<'_>, at: u32, draw: &Draw) -> Result<Vec<RenderStep>, Abort> {
        let primitive = draw.primitive;
        let points = usize::from(primitive == PrimitiveType::Point);
        let mut steps = vec![
            RenderStep::Pipeline(self.pipelines[points][usize::from(draw.planes.is_some())]),
            RenderStep::vertex_buffer(self.vertices, 0),
            RenderStep::VertexBytes {
                bytes: draw.step(at),
                index: 1,
            },
            RenderStep::FragmentBytes {
                bytes: at.to_le_bytes().to_vec(),
                index: 0,
            },
        ];
        let count = draw.elements.len() as u32;
        let instances = draw.instances;
        let Some(index_type) = draw.index else {
            steps.push(if draw.indirect {
                RenderStep::DrawIndirect {
                    primitive,
                    // One draw's arguments lie before it.
                    arguments: b.words(&[
                        0,
                        0,
                        0,
                        0,
                        count,
                        instances,
                        draw.first,
                        draw.base_instance,
                    ])?,
                    offset: 16,
                }
            } else {
                RenderStep::Draw {
                    primitive,
                    first: draw.first,
                    count,
                    instances,
                }
            });
            return Ok(steps);
        };
        // Four indices that no draw reads come first, for the call's offset, and two more for the
        // buffer's own start.
        let start = if draw.indirect { 2 } else { 0 };
        let up = draw.first as i32 - draw.base_vertex;
        let indices = (0..4 + start).map(|_| 0).chain(
            (draw.elements.iter())
                .map(|element| element.map_or(u32::MAX, |element| (element as i32 + up) as u32)),
        );
        let (bytes, each): (Vec<u8>, u64) = match index_type {
            IndexType::UInt16 => (
                indices
                    .flat_map(|index| (index as u16).to_le_bytes())
                    .collect(),
                2,
            ),
            _ => (indices.flat_map(u32::to_le_bytes).collect(), 4),
        };
        let indices = b.buffer(&bytes)?;
        let (base_vertex, base_instance) = (draw.base_vertex, draw.base_instance);
        steps.push(if draw.indirect {
            let arguments = [count, instances, start, base_vertex as u32, base_instance];
            RenderStep::DrawIndexedIndirect {
                primitive,
                index_type,
                indices,
                index_offset: 4 * each,
                arguments: b.words(&arguments)?,
                offset: 0,
            }
        } else {
            RenderStep::DrawIndexed {
                primitive,
                count,
                index_type,
                indices,
                offset: 4 * each,
                instances,
                base_vertex,
                base_instance,
            }
        });
        Ok(steps)
    }

    /// What the target's layers hold behind `turns`.
    fn left(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Texels, Abort> {
        let mut passes: Vec<Vec<RenderStep>> = vec![Vec::new()];
        let mut state = State::new();
        for turn in turns {
            if turn.begins {
                passes.push(Vec::new());
                state = State::new();
            }
            let steps = passes.last_mut().expect("one at least");
            for set in &turn.sets {
                if state.takes(set) {
                    steps.extend(setter(set));
                }
            }
            if let Some(draw) = &turn.drawn {
                steps.extend(self.drawn(b, turn.at, draw)?);
            }
        }
        // The first clears the target, whatever is left of the turns.
        let works = passes.into_iter().enumerate().filter_map(|(at, steps)| {
            let color = if at == 0 {
                PassColor::cleared(self.target, [0.0; 4])
            } else {
                PassColor::loaded(self.target)
            };
            (at == 0 || !steps.is_empty()).then(|| {
                let pass = RenderPass::clearing(vec![color]).layered(LAYERS);
                RenderWork::Pass(pass.drawing(steps))
            })
        });
        let works: Vec<_> = works.collect();
        b.render(&works)?;
        let mut texels = Vec::new();
        for layer in 0..LAYERS {
            let at = (ReadAt::new(0, layer), Plane::Whole);
            let bytes = b.texels_at(self.target, at, [SIDE as u32; 2], Element::U32, 4)?;
            let (words, _) = bytes.as_chunks::<4>();
            let words: Vec<_> = words.iter().copied().map(u32::from_le_bytes).collect();
            texels.extend_from_slice(words.as_chunks::<4>().0);
        }
        Ok(texels)
    }
}

/// The steps of `set`.
fn setter(set: &Set) -> Vec<RenderStep> {
    match set {
        Set::Cull(cull) => vec![RenderStep::Cull(*cull)],
        Set::Winding(winding) => vec![RenderStep::FrontFacing(*winding)],
        Set::Places(places) => {
            let viewports = places.iter().map(|site| {
                let [origin, size] = site.viewport.map(|of| of.map(f64::from));
                ViewportRect::new(origin, size)
            });
            let scissors = places.iter().map(|site| {
                let [[x, y], [width, height]] = site.scissor.map(|of| of.map(|of| of as u64));
                ScissorBox::new(x, y, width, height)
            });
            vec![
                RenderStep::Viewports(viewports.collect()),
                RenderStep::Scissors(scissors.collect()),
            ]
        }
    }
}

/// The hash of `texels` (FNV-1a over their bytes).
fn hashed(texels: &[[u32; 4]]) -> String {
    let bytes = texels.iter().flatten().flat_map(|word| word.to_le_bytes());
    let hash = bytes.fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}

fn primitives(b: &mut Bench<'_>) {
    drawn(b, 0..ROWS, "tells_primitive");
}

fn in_plane(b: &mut Bench<'_>) {
    drawn(b, ROWS..ROWS + 8, "tells_primitive_in_plane");
}

/// The rows, whose triangles are drawn with the fragment function `triangles`.
fn drawn(b: &mut Bench<'_>, rows: std::ops::Range<u32>, triangles: &str) {
    for row in rows {
        b.lone_row(&format!("primitives-{row}"), |b| {
            let (turns, vertices) = turns(row);
            let table = Table::new(b, triangles, &vertices)?;
            let texels = table.left(b, &turns)?;
            let layers = texels.chunks((SIDE * SIDE) as usize);
            b.shows_value("layers", Value::Lines(layers.map(hashed).collect()));
            if let Some(parted) = b.parted(&texels, || Some(left(&turns))) {
                let differs = |fewer: &[Turn]| Ok::<_, Abort>(table.left(b, fewer)? != left(fewer));
                let smallest = shrunk(parted, turns, sound, differs)?;
                let mut shown: Vec<_> = (smallest.iter())
                    .map(|turn| {
                        let Turn {
                            at,
                            begins,
                            sets,
                            drawn,
                        } = turn;
                        format!("{at} {begins} {sets:?} {drawn:?}")
                    })
                    .collect();
                let texels = table.left(b, &smallest)?;
                let parted = texels.iter().zip(left(&smallest)).enumerate();
                let parted = parted.filter(|(_, (got, right))| *got != right);
                shown.extend(parted.take(8).map(|(at, (got, right))| {
                    let at = at as i32;
                    let (x, y) = (at % SIDE, at / SIDE % SIDE);
                    let layer = at / (SIDE * SIDE);
                    format!("layer {layer} [{x}, {y}] {got:08x?}, not {right:08x?}")
                }));
                b.shows_value("smallest", Value::Lines(shown));
            }
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The rows reach each kind of draw and each way to end one, and what they draw is seen.
    #[test]
    fn the_rows_reach_every_primitive_and_state() {
        let mut met: BTreeSet<String> = BTreeSet::new();
        let mut seen = BTreeSet::new();
        for row in 0..ROWS + 8 {
            let (turns, table) = turns(row);
            assert!(sound(&turns));
            assert_eq!(table.len(), TABLE);
            assert!(
                table[TABLE - 1] == 0,
                "row {row} has more vertices than the table"
            );
            seen.extend(
                left(&turns)
                    .into_iter()
                    .map(|texel| (row, texel[0] & 0xff, texel[0] >> 17 & 3)),
            );
            let mut state = State::new();
            for turn in &turns {
                if turn.begins {
                    state = State::new();
                }
                for set in &turn.sets {
                    state.takes(set);
                }
                let draw = turn.drawn.as_ref().expect("a draw a turn");
                let planes = draw.planes.is_some();
                met.insert(format!(
                    "{:?} {:?} {}",
                    draw.primitive, draw.index, draw.indirect
                ));
                met.insert(format!("{:?} planes {planes}", draw.primitive));
                met.insert(format!(
                    "{:?} viewports {}",
                    draw.primitive, draw.viewport[2]
                ));
                met.insert(format!(
                    "{:?} {:?} {:?}",
                    draw.primitive, state.cull, state.winding
                ));
                for vertex in &draw.vertices {
                    met.insert(format!("w {}", vertex.w));
                }
            }
        }
        let primitives = [
            PrimitiveType::Triangle,
            PrimitiveType::TriangleStrip,
            PrimitiveType::Point,
        ];
        let must = |what: String| assert!(met.contains(&what), "no row has {what}: {met:#?}");
        for primitive in primitives {
            for index in [None, Some(IndexType::UInt16), Some(IndexType::UInt32)] {
                must(format!("{primitive:?} {index:?} true"));
                must(format!("{primitive:?} {index:?} false"));
            }
            for planes in [false, true] {
                must(format!("{primitive:?} planes {planes}"));
            }
            for viewports in 1..=VIEWPORTS {
                must(format!("{primitive:?} viewports {viewports}"));
            }
            for cull in [CullMode::None, CullMode::Front, CullMode::Back] {
                for winding in [Winding::Clockwise, Winding::CounterClockwise] {
                    must(format!("{primitive:?} {cull:?} {winding:?}"));
                }
            }
        }
        for w in 0..3 {
            must(format!("w {w}"));
        }
        // As many as three draws of four have, one layer each.
        assert!(
            4 * seen.len() > 3 * ((ROWS + 8) * DRAWS) as usize,
            "{} layers of draws are seen",
            seen.len()
        );
    }
}
