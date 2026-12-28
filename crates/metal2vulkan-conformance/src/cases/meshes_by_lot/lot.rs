//! What a row of mesh draws sets and draws, in a chance order that is the same each time, and what each
//! draw leaves in its texels.
//!
//! The recording is Metal's own answer and the only one a replay is held to. This one tells which
//! setters and draws a wrong answer needs.

use super::super::by_lot::{self, Lot};
use metal2vulkan::metal::CullMode;

/// The draws of a row, and the texels of each.
pub(super) const DRAWS: u32 = 12;
pub(super) const ACROSS: u32 = 64;
/// The words of a texel: those its primitive read, which primitive it is, and how many drew it.
pub(super) const TEXEL: usize = 9;
/// The places a setter names in a list and in the words.
pub(super) const PLACES: u32 = 8;
/// The object threadgroups of a draw at the most, the mesh threadgroups each launches at the most, and
/// the primitives of each at the most.
const LAUNCHED: u32 = 4;
/// What one object threadgroup's place in the list and its first mesh leave of the clusters.
const FIRSTS: u32 = 16;
/// The pipelines of a row, one of each [`Kind`].
pub(super) const PIPELINES: usize = 5;

/// The grids of threadgroups a draw or an object threadgroup launches.
const GRIDS: [[u32; 3]; 8] = [
    [1, 1, 1],
    [2, 1, 1],
    [3, 1, 1],
    [4, 1, 1],
    [1, 2, 1],
    [2, 2, 1],
    [1, 1, 3],
    [2, 1, 2],
];

/// What the functions before a pipeline's fragment function are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kind {
    /// A mesh function alone.
    Alone,
    /// An object function that launches the grid its list names, and a mesh function of triangles or
    /// of points.
    Triangles,
    Points,
    /// An object function whose threads say in threadgroup memory which of them are kept.
    Kept,
    Vertex,
}

pub(super) const KINDS: [Kind; PIPELINES] = [
    Kind::Alone,
    Kind::Triangles,
    Kind::Points,
    Kind::Kept,
    Kind::Vertex,
];

/// A stage of a render encoder's bindings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Stage {
    Object,
    Mesh,
    Vertex,
    Fragment,
}

const STAGES: [Stage; 4] = [Stage::Object, Stage::Mesh, Stage::Vertex, Stage::Fragment];

impl Kind {
    fn has(self, stage: Stage) -> bool {
        match stage {
            Stage::Object => !matches!(self, Kind::Alone | Kind::Vertex),
            Stage::Mesh => self != Kind::Vertex,
            Stage::Vertex => self == Kind::Vertex,
            Stage::Fragment => true,
        }
    }
}

/// What an object threadgroup launches.
#[derive(Clone, Copy, Debug)]
pub(super) struct Launch {
    pub(super) grid: [u32; 3],
    pub(super) first: u32,
    /// The threads that are kept, a bit each.
    pub(super) kept: u32,
}

/// The primitives of a mesh threadgroup.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cluster {
    pub(super) count: u32,
    /// Those that lie beside the target, a bit each.
    pub(super) aside: u32,
    pub(super) turned: u32,
}

/// What a slot of a word holds: a place of the words, or bytes a setter copied.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Place {
    At(u32),
    Copied(u32),
}

/// A setter of a render encoder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Set {
    Pipeline(usize),
    /// The list of an object or a mesh function, from a place on, and the offset of that alone.
    List(Stage, u32),
    ListOffset(Stage, u32),
    /// The word a stage's function reads, and the offset of its buffer alone.
    Word(Stage, Place),
    WordOffset(Stage, u32),
    /// The bytes of the object function's threadgroup memory.
    Memory(u32),
    Cull(CullMode),
    /// Whether triangles that wind the other way than Metal's default face the front.
    Turned(bool),
}

/// How a mesh draw names its grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Form {
    Threadgroups,
    /// Threads of the first function: a last threadgroup that is a part of one runs of an object function
    /// alone.
    Threads,
    /// Threadgroups that a buffer holds.
    Held,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Draw {
    Meshes {
        form: Form,
        grid: [u32; 3],
        object: [u32; 3],
        mesh: [u32; 3],
    },
    /// Triangles of a vertex function.
    Vertices { first: u32, count: u32 },
}

pub(super) type Turn = by_lot::Turn<Set, Draw>;

/// The state of an encoder.
#[derive(Clone)]
struct Held {
    pipeline: Option<usize>,
    /// By [`Stage`]; a vertex and a fragment function have no list.
    lists: [Option<u32>; 4],
    words: [Option<Place>; 4],
    memory: u32,
    cull: CullMode,
    turned: bool,
}

impl Default for Held {
    fn default() -> Held {
        Held {
            pipeline: None,
            lists: [None; 4],
            words: [None; 4],
            memory: 0,
            cull: CullMode::None,
            turned: false,
        }
    }
}

impl Held {
    /// The state behind `set`, or `None` where Metal refuses it: an offset of a slot without a buffer.
    fn behind(mut self, set: Set) -> Option<Held> {
        match set {
            Set::Pipeline(at) => self.pipeline = Some(at),
            Set::List(stage, place) => self.lists[stage as usize] = Some(place),
            Set::ListOffset(stage, place) => {
                *self.lists[stage as usize].as_mut()? = place;
            }
            Set::Word(stage, place) => self.words[stage as usize] = Some(place),
            Set::WordOffset(stage, place) => match &mut self.words[stage as usize] {
                Some(Place::At(at)) => *at = place,
                _ => return None,
            },
            Set::Memory(length) => self.memory = length,
            Set::Cull(mode) => self.cull = mode,
            Set::Turned(turned) => self.turned = turned,
        }
        Some(self)
    }

    /// Whether a triangle, one that winds the other way where `turned` holds, is drawn.
    fn shows(&self, turned: bool) -> bool {
        match self.cull {
            CullMode::Front => turned != self.turned,
            CullMode::Back => turned == self.turned,
            _ => true,
        }
    }
}

/// The word at a place of the words, and the one a setter copies.
pub(super) fn word(place: Place) -> u32 {
    match place {
        Place::At(place) => (place + 1) * 0x0102_0408,
        Place::Copied(tag) => 1 << 31 | tag,
    }
}

/// The word of the cluster at `at` of the list.
pub(super) fn cluster_word(at: u32) -> u32 {
    0x5000_0000 | at << 12 | 0xabc
}

pub(super) struct Row {
    /// Each pipeline's kind and its fragment function's number.
    pub(super) pipelines: [(Kind, u32); PIPELINES],
    pub(super) launches: Vec<Launch>,
    pub(super) clusters: Vec<Cluster>,
    pub(super) turns: Vec<Turn>,
}

impl Row {
    /// What `turns` draw: the words of each texel, or `None` where Metal refuses a setter or a draw
    /// reads what is not set.
    pub(super) fn answers(&self, turns: &[Turn]) -> Option<Vec<Vec<u32>>> {
        let mut texels = vec![vec![0; TEXEL]; (DRAWS * ACROSS) as usize];
        let mut held = Held::default();
        for turn in turns {
            if turn.begins {
                held = Held::default();
            }
            held = turn.sets.iter().copied().try_fold(held, Held::behind)?;
            let Some(draw) = turn.drawn else {
                continue;
            };
            let row = (turn.at * ACROSS) as usize;
            let row = &mut texels[row..row + ACROSS as usize];
            self.draw(&held, draw, |number, words| {
                let texel = &mut row[number as usize];
                texel[..TEXEL - 1].copy_from_slice(&words);
                texel[TEXEL - 1] += 1;
            })?;
        }
        Some(texels)
    }

    fn draw(&self, held: &Held, draw: Draw, mut drawn: impl FnMut(u32, [u32; 8])) -> Option<()> {
        let (kind, fragment) = self.pipelines[held.pipeline?];
        let read = |stage: Stage| held.words[stage as usize].map(word);
        let tint = read(Stage::Fragment)?;
        let mut drawn = |number, words: [u32; 4], [a, b, c, d]: [u32; 4]| {
            let [e, f, g, h] = words;
            drawn(number, [e, f, g, h, a, b, c, (d | fragment << 12) ^ tint]);
        };
        let (form, grid, object, mesh) = match draw {
            Draw::Vertices { first, count } => {
                if kind != Kind::Vertex {
                    return None;
                }
                let read = read(Stage::Vertex)?;
                for number in (first..first + count).filter(|_| held.shows(false)) {
                    drawn(number, [read, 1, 2, 3], [number, 4, 5, 6]);
                }
                return Some(());
            }
            Draw::Meshes {
                form,
                grid,
                object,
                mesh,
            } => (form, grid, object, mesh),
        };
        let clusters = held.lists[Stage::Mesh as usize]?;
        let meshed = read(Stage::Mesh)?;
        // The meshes of a grid that object threadgroup `group` launched, from the cluster `first` on,
        // of `count` primitives by the numbers `ids` at the most.
        let mut meshes =
            |group: u32, grid: [u32; 3], first: u32, count: u32, ids: &[u32], launched| {
                for at in 0..grid.iter().product() {
                    let at_cluster = clusters + first + at;
                    let cluster = self.clusters[at_cluster as usize];
                    for i in 0..cluster.count.min(count - 4 * at) {
                        let bit = |bits: u32| bits >> i & 1 == 1;
                        let faces = kind == Kind::Points || held.shows(bit(cluster.turned));
                        if bit(cluster.aside) || !faces {
                            continue;
                        }
                        let id = ids[(4 * at + i) as usize % ids.len()];
                        let [x, y, z] = grid;
                        drawn(
                            16 * group + 4 * at + i,
                            [launched, meshed, cluster_word(at_cluster), id],
                            [group, at, i, x | y << 4 | z << 8],
                        );
                    }
                }
            };
        // The threads of an axis of the first function's threadgroups, and those of its last one.
        let size = if kind == Kind::Alone { mesh } else { object };
        // Object threadgroups that are a part of one run; Metal leaves out such a mesh threadgroup.
        let groups = match (form, kind) {
            (Form::Threads, Kind::Alone) => std::array::from_fn(|axis| grid[axis] / size[axis]),
            (Form::Threads, _) => std::array::from_fn(|axis| grid[axis].div_ceil(size[axis])),
            _ => grid,
        };
        if kind == Kind::Alone {
            meshes(0, groups, 0, 16, &[0], 0);
            return Some(());
        }
        if kind == Kind::Vertex {
            return None;
        }
        let launches = held.lists[Stage::Object as usize]?;
        let launched = read(Stage::Object)?;
        for group in 0..groups.iter().product() {
            let launch = self.launches[(launches + group) as usize];
            if kind != Kind::Kept {
                let ids: Vec<u32> = (0..8).collect();
                meshes(group, launch.grid, launch.first, 16, &ids, launched);
                continue;
            }
            let threads: u32 = match form {
                // Such a draw has one row of threadgroups.
                Form::Threads => size[0].min(grid[0] - group * size[0]),
                _ => size.iter().product(),
            };
            if held.memory < 4 * threads {
                return None;
            }
            let ids = (0..threads.min(8)).filter(|id| launch.kept >> id & 1 == 1);
            let ids: Vec<u32> = ids.collect();
            let count = ids.len() as u32;
            meshes(
                group,
                [count.div_ceil(4), 1, 1],
                launch.first,
                count,
                &ids,
                launched,
            );
        }
        Some(())
    }
}

// ---- The chance order ----------------------------------------------------------------------------

impl Row {
    pub(super) fn new(lot: &mut Lot) -> Row {
        let launches = (0..PLACES + LAUNCHED).map(|_| Launch {
            grid: match lot.one_in(9) {
                true => [0, 1, 1],
                false => lot.of(&GRIDS),
            },
            first: lot.below(FIRSTS),
            kept: lot.below(256),
        });
        let launches = launches.collect();
        let clusters = (0..PLACES + FIRSTS + LAUNCHED).map(|_| Cluster {
            count: lot.below(5),
            aside: lot.below(16) & lot.below(16),
            turned: lot.below(16),
        });
        let clusters = clusters.collect();
        let mut row = Row {
            pipelines: KINDS.map(|kind| (kind, 1 + lot.below(2))),
            launches,
            clusters,
            turns: Vec::new(),
        };
        let mut held = Held::default();
        for at in 0..DRAWS {
            let begins = at == 0 || lot.one_in(5);
            if begins {
                held = Held::default();
            }
            let mut sets = Vec::new();
            let mut apply = |held: &mut Held, set: Set| {
                *held = held.clone().behind(set).expect("the slot holds a buffer");
                sets.push(set);
            };
            if held.pipeline.is_none() || lot.one_in(2) {
                apply(
                    &mut held,
                    Set::Pipeline(lot.below(PIPELINES as u32) as usize),
                );
            }
            for _ in 0..lot.below(4) {
                let set = row.set(lot, &held);
                apply(&mut held, set);
            }
            let kind = row.pipelines[held.pipeline.expect("one is set")].0;
            for stage in STAGES.into_iter().filter(|&stage| kind.has(stage)) {
                let listed = matches!(stage, Stage::Object | Stage::Mesh);
                if listed && held.lists[stage as usize].is_none() {
                    apply(&mut held, Set::List(stage, lot.below(PLACES)));
                }
                if held.words[stage as usize].is_none() {
                    apply(&mut held, Set::Word(stage, row.place(lot)));
                }
            }
            if kind == Kind::Kept && held.memory == 0 {
                apply(&mut held, Set::Memory(32));
            }
            let drawn = Some(row.drawn(lot, kind));
            row.turns.push(Turn {
                at,
                begins,
                sets,
                drawn,
            });
        }
        row
    }

    fn place(&self, lot: &mut Lot) -> Place {
        match lot.one_in(3) {
            true => Place::Copied(lot.below(256)),
            false => Place::At(lot.below(PLACES)),
        }
    }

    /// A setter of any kind but a pipeline's behind `held`.
    fn set(&self, lot: &mut Lot, held: &Held) -> Set {
        match lot.below(8) {
            0 | 1 => {
                let stage = lot.of(&[Stage::Object, Stage::Mesh]);
                let place = lot.below(PLACES);
                match held.lists[stage as usize].is_some() && lot.one_in(2) {
                    true => Set::ListOffset(stage, place),
                    false => Set::List(stage, place),
                }
            }
            2..5 => {
                let stage = lot.of(&STAGES);
                match held.words[stage as usize] {
                    Some(Place::At(_)) if lot.one_in(2) => {
                        Set::WordOffset(stage, lot.below(PLACES))
                    }
                    _ => Set::Word(stage, self.place(lot)),
                }
            }
            5 => Set::Memory(32 + 16 * lot.below(8)),
            6 => Set::Cull(lot.of(&[CullMode::None, CullMode::Front, CullMode::Back])),
            _ => Set::Turned(lot.one_in(2)),
        }
    }

    fn drawn(&self, lot: &mut Lot, kind: Kind) -> Draw {
        if kind == Kind::Vertex {
            return Draw::Vertices {
                first: lot.below(ACROSS - 4),
                count: 1 + lot.below(4),
            };
        }
        let object = match kind {
            Kind::Kept => lot.of(&[[8, 1, 1], [4, 1, 1], [4, 2, 1]]),
            Kind::Alone => [1; 3],
            _ => lot.of(&[[1, 1, 1], [2, 1, 1]]),
        };
        let mesh = lot.of(&[[1, 1, 1], [2, 1, 1], [4, 1, 1], [2, 2, 1]]);
        let first = if kind == Kind::Alone { mesh } else { object };
        let form = match lot.below(4) {
            0 if first[1] == 1 => Form::Threads,
            1 => Form::Held,
            _ => Form::Threadgroups,
        };
        let grid = match form {
            Form::Threads => [1 + lot.below(LAUNCHED * first[0]), 1, 1],
            _ => lot.of(&GRIDS),
        };
        Draw::Meshes {
            form,
            grid,
            object,
            mesh,
        }
    }
}
