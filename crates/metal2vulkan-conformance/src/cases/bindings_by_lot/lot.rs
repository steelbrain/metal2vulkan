//! What a row's encoders bind and draw with, from a chance order that is the same each time, and
//! what Metal's documentation says each slot holds behind them.
//!
//! The recording is Metal's own answer and the only one a replay is held to. This one tells which
//! draws and setters a wrong answer needs.

use super::super::by_lot::{self, Lot};
use super::DRAWS;
use metal2vulkan::metal::{SamplerAddressMode, TextureSwizzle};

/// The slots of each kind a stage has. The first [`WHOLE`] texture slots take textures of whole
/// numbers, the others sampled ones.
pub(super) const BUFFER_SLOTS: usize = 4;
pub(super) const WHOLE_SLOTS: usize = 3;
pub(super) const TEXTURE_SLOTS: usize = 5;
pub(super) const SAMPLER_SLOTS: usize = 2;
/// The things of each kind a row binds.
pub(super) const BUFFERS: usize = 4;
pub(super) const WHOLE: usize = 7;
pub(super) const SAMPLED: usize = 5;
/// The bytes of a buffer, and those a setter copies.
pub(super) const LENGTH: u32 = 2048;
pub(super) const COPIED: u32 = 64;
/// The words a stage hands on.
pub(super) const WORDS: usize = 8;
/// The pipelines of a row.
pub(super) const PIPELINES: usize = 4;
/// The word a function reads through the pointer at each buffer slot.
const WORD_AT: [u32; BUFFER_SLOTS] = [0, 3, 1, 7];
/// What a function hands on for a slot it does not take, as the fixture spells it, and the half of
/// it a sampled texture's slot has.
const UNREAD: u32 = 0xdead_dead;

/// The address modes of the row's samplers, with the least level each lets a sample take.
pub(super) const SAMPLERS: [(SamplerAddressMode, u32); 6] = [
    (SamplerAddressMode::ClampToEdge, 0),
    (SamplerAddressMode::Repeat, 0),
    (SamplerAddressMode::MirrorRepeat, 0),
    (SamplerAddressMode::ClampToZero, 0),
    (SamplerAddressMode::ClampToBorderColor, 0),
    (SamplerAddressMode::Repeat, 1),
];

/// The slots a function of the fixture takes.
#[derive(Debug)]
pub(super) struct Takes {
    /// The end of its name, behind the stage's.
    pub(super) name: &'static str,
    buffers: &'static [usize],
    whole: &'static [usize],
    /// The texture slots it samples, each with the sampler slot it samples by.
    sampled: &'static [(usize, usize)],
}

/// The functions of the fixture, by a stage's kind.
pub(super) type Functions = [Takes; 4];

pub(super) const FUNCTIONS: Functions = [
    Takes {
        name: "every",
        buffers: &[0, 1, 2, 3],
        whole: &[0, 1, 2],
        sampled: &[(3, 0), (4, 1)],
    },
    Takes {
        name: "odd",
        buffers: &[1, 3],
        whole: &[2],
        sampled: &[(4, 0)],
    },
    Takes {
        name: "even",
        buffers: &[0, 2],
        whole: &[0, 1],
        sampled: &[(3, 1)],
    },
    Takes {
        name: "last",
        buffers: &[3],
        whole: &[],
        sampled: &[],
    },
];

/// The functions an indirect command may run, which take buffers alone.
pub(super) const OF_BUFFERS: Functions = [
    Takes {
        name: "every",
        buffers: &[0, 1, 2, 3],
        whole: &[],
        sampled: &[],
    },
    Takes {
        name: "odd",
        buffers: &[1, 3],
        whole: &[],
        sampled: &[],
    },
    Takes {
        name: "even",
        buffers: &[0, 2],
        whole: &[],
        sampled: &[],
    },
    Takes {
        name: "last",
        buffers: &[3],
        whole: &[],
        sampled: &[],
    },
];

/// The word `at` of the buffer `buffer`.
pub(super) fn word(buffer: usize, at: u32) -> u32 {
    (buffer as u32 + 1) << 16 | at
}

/// The word `at` of the bytes a setter copies for `tag`.
pub(super) fn copied(tag: u32, at: u32) -> u32 {
    1 << 31 | tag << 8 | at
}

/// The codes of the texel of a texture of 8-bit whole numbers, by a number of its own.
pub(super) fn codes(of: u32) -> [u32; 4] {
    [1, 2, 3, 4].map(|channel| of << 3 | channel)
}

/// `texel` read through `swizzle`.
pub(super) fn swizzled(texel: [u32; 4], swizzle: [TextureSwizzle; 4]) -> [u32; 4] {
    swizzle.map(|channel| match channel {
        TextureSwizzle::Zero => 0,
        TextureSwizzle::One => 1,
        TextureSwizzle::Red => texel[0],
        TextureSwizzle::Green => texel[1],
        TextureSwizzle::Blue => texel[2],
        TextureSwizzle::Alpha => texel[3],
        other => unreachable!("no swizzle of the row's is {other:?}"),
    })
}

/// The word of the texture of whole words, and the one a texture over a buffer reads.
pub(super) const LONE_WORD: u32 = 0x0051_6273;
pub(super) const LINEAR_WORD: u32 = 0x0062_7384;
/// The swizzles of the third and the fifth texture of whole numbers.
pub(super) const SWIZZLES: [[TextureSwizzle; 4]; 2] = [
    [
        TextureSwizzle::Blue,
        TextureSwizzle::Red,
        TextureSwizzle::One,
        TextureSwizzle::Alpha,
    ],
    [
        TextureSwizzle::Alpha,
        TextureSwizzle::Zero,
        TextureSwizzle::Green,
        TextureSwizzle::Red,
    ],
];
/// The slice and the level the fourth and the fifth view of the texture of [`SLICES`] slices.
pub(super) const VIEWED: [[u32; 2]; 2] = [[2, 1], [1, 0]];
pub(super) const SLICES: u32 = 3;

/// The number [`codes`] takes for a slice's level.
pub(super) fn of_slice([slice, level]: [u32; 2]) -> u32 {
    8 + slice * 2 + level
}

/// The four numbers the texture `at` of whole numbers reads as.
fn whole(at: usize) -> [u32; 4] {
    match at {
        0 => [LONE_WORD, 0, 0, 1],
        1 => codes(1),
        2 => swizzled(codes(2), SWIZZLES[0]),
        3 => codes(of_slice(VIEWED[0])),
        4 => swizzled(codes(of_slice(VIEWED[1])), SWIZZLES[1]),
        5 => [LINEAR_WORD, 0, 0, 1],
        _ => LONE_WORD.to_le_bytes().map(u32::from),
    }
}

/// The codes of red and green of texel `x` of a level of the sampled texture `of`.
pub(super) fn sampled([of, level, x]: [u32; 3]) -> [u32; 2] {
    let code = (of + 1) << 4 | level << 2 | x;
    [code, 0x80 | code]
}

/// The codes the sampled texture `at` gives past its right edge by three eighths of its width.
fn past_the_edge(at: usize, (sampler, least): (usize, u32)) -> [u32; 2] {
    // The fourth is a view of the first one's second level, the fifth one of the second with its
    // channels the other way about.
    let (of, first, levels) = [(0, 0, 2), (1, 0, 2), (2, 0, 2), (0, 1, 1), (1, 0, 2)][at];
    let level = first + least.min(levels - 1);
    let width = 4 >> level;
    let x = match SAMPLERS[sampler].0 {
        SamplerAddressMode::ClampToZero => return [0; 2],
        SamplerAddressMode::ClampToBorderColor => return [0xff; 2],
        SamplerAddressMode::Repeat => 3 * width / 8,
        SamplerAddressMode::MirrorRepeat => 5 * width / 8,
        _ => width - 1,
    };
    let [red, green] = sampled([of, level, x]);
    match at {
        4 => [green, red],
        _ => [red, green],
    }
}

/// What a buffer slot holds: a place in a buffer, or the bytes a setter copied.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Place {
    In(usize, u32),
    Copied(u32),
}

/// What a stage's slots hold.
#[derive(Clone, Default, Debug, PartialEq)]
pub(super) struct Slots {
    pub(super) buffers: [Option<Place>; BUFFER_SLOTS],
    textures: [Option<usize>; TEXTURE_SLOTS],
    /// Each sampler with the least level it lets a sample take.
    samplers: [Option<(usize, u32)>; SAMPLER_SLOTS],
}

impl Slots {
    /// What a function that `takes` its slots hands on, or `None` where one of them is empty.
    pub(super) fn read(&self, takes: &Takes) -> Option<[u32; WORDS]> {
        let mut words = [UNREAD; WORDS];
        for &slot in takes.buffers {
            let at = WORD_AT[slot];
            words[slot] = match self.buffers[slot]? {
                Place::In(buffer, offset) => word(buffer, offset / 4 + at),
                Place::Copied(tag) => copied(tag, at),
            };
        }
        for &slot in takes.whole {
            let [x, y, z, w] = whole(self.textures[slot]?);
            words[BUFFER_SLOTS + slot] = x ^ y << 8 ^ z << 16 ^ w << 24;
        }
        if !takes.sampled.is_empty() {
            words[WORDS - 1] = 0;
        }
        for &(slot, sampler) in takes.sampled {
            let [red, green] = past_the_edge(self.textures[slot]?, self.samplers[sampler]?);
            words[WORDS - 1] |= (red | green << 8) << (16 * (slot - WHOLE_SLOTS));
        }
        Some(words)
    }
}

/// A setter of an encoder, for one of its stages: the first is a vertex function's or a kernel's.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Set {
    Pipeline(usize),
    /// The buffers of the slots from `first` on, each at an offset. One is set by the call for one or
    /// by the call for a range, as `ranged` says; so are the textures and the samplers.
    Buffers {
        stage: usize,
        first: usize,
        buffers: Vec<(usize, u32)>,
        ranged: bool,
    },
    /// The offset of the buffer a slot holds.
    Offset {
        stage: usize,
        slot: usize,
        offset: u32,
    },
    /// Bytes the call copies.
    Bytes {
        stage: usize,
        slot: usize,
        tag: u32,
    },
    Textures {
        stage: usize,
        first: usize,
        textures: Vec<usize>,
        ranged: bool,
    },
    /// Samplers, with a least level of the call's own for each where `least` holds them.
    Samplers {
        stage: usize,
        first: usize,
        samplers: Vec<usize>,
        least: Option<Vec<u32>>,
        ranged: bool,
    },
}

/// The state an encoder holds.
#[derive(Clone, Default)]
pub(super) struct Held {
    pub(super) pipeline: Option<usize>,
    pub(super) stages: [Slots; 2],
}

impl Held {
    /// The state behind `set`, or `None` where Metal refuses the call: an offset of a slot that holds
    /// no buffer.
    pub(super) fn behind(mut self, set: &Set) -> Option<Held> {
        match set {
            Set::Pipeline(at) => self.pipeline = Some(*at),
            Set::Buffers {
                stage,
                first,
                buffers,
                ..
            } => {
                for (slot, &(buffer, offset)) in (*first..).zip(buffers) {
                    self.stages[*stage].buffers[slot] = Some(Place::In(buffer, offset));
                }
            }
            Set::Offset {
                stage,
                slot,
                offset,
            } => match &mut self.stages[*stage].buffers[*slot] {
                Some(Place::In(_, at)) => *at = *offset,
                _ => return None,
            },
            Set::Bytes { stage, slot, tag } => {
                self.stages[*stage].buffers[*slot] = Some(Place::Copied(*tag));
            }
            Set::Textures {
                stage,
                first,
                textures,
                ..
            } => {
                for (slot, &texture) in (*first..).zip(textures) {
                    self.stages[*stage].textures[slot] = Some(texture);
                }
            }
            Set::Samplers {
                stage,
                first,
                samplers,
                least,
                ..
            } => {
                for (at, &sampler) in samplers.iter().enumerate() {
                    let least = least.as_ref().map_or(SAMPLERS[sampler].1, |all| all[at]);
                    self.stages[*stage].samplers[first + at] = Some((sampler, least));
                }
            }
        }
        Some(self)
    }

    /// The state behind all of `sets`.
    pub(super) fn behind_all(self, sets: &[Set]) -> Option<Held> {
        sets.iter().try_fold(self, Held::behind)
    }

    /// The words of a draw under this state, a stage behind the other, or `None` where a slot its
    /// functions take is empty.
    pub(super) fn read(&self, kit: &Kit) -> Option<Vec<u32>> {
        let functions = &kit.pipelines[self.pipeline?];
        let mut words = Vec::new();
        for (slots, &function) in self.stages.iter().zip(functions) {
            words.extend(slots.read(&kit.functions[function])?);
        }
        Some(words)
    }
}

/// What a row draws with: for each pipeline, the place in `functions` of each stage's function.
pub(super) struct Kit {
    pub(super) functions: &'static Functions,
    pub(super) pipelines: Vec<Vec<usize>>,
}

impl Kit {
    /// The pipelines of a row of render passes, two stages each, or of kernels.
    pub(super) fn new(lot: &mut Lot, functions: &'static Functions, stages: usize) -> Kit {
        let pipelines = (0..PIPELINES).map(|at| match stages {
            1 => vec![at],
            _ => (0..stages)
                .map(|_| lot.below(functions.len() as u32) as usize)
                .collect(),
        });
        Kit {
            functions,
            pipelines: pipelines.collect(),
        }
    }

    pub(super) fn stages(&self) -> usize {
        self.pipelines[0].len()
    }

    /// The words of `set`.
    pub(super) fn word(&self, set: &Set) -> String {
        match set {
            Set::Pipeline(at) => format!("a pipeline that takes {}", self.names(*at)),
            set => format!("{set:?}"),
        }
    }

    /// What the functions of the pipeline `at` take.
    pub(super) fn names(&self, at: usize) -> String {
        let functions = self.pipelines[at].iter();
        let names: Vec<_> = functions.map(|&at| self.functions[at].name).collect();
        names.join(" and ")
    }

    /// Whether a function takes a texture.
    pub(super) fn has_textures(&self) -> bool {
        !self.functions[0].whole.is_empty()
    }
}

/// A draw or a dispatch of a row, all alike, and the setters before it.
pub(super) type Turn = by_lot::Turn<Set, ()>;

/// The words each draw of `turns` hands on, with its place in the row, or `None` where Metal refuses
/// one of the calls.
pub(super) fn answers(kit: &Kit, turns: &[Turn]) -> Option<Vec<(u32, Vec<u32>)>> {
    let mut held = Held::default();
    let mut all = Vec::new();
    for turn in turns {
        if turn.begins {
            held = Held::default();
        }
        held = held.behind_all(&turn.sets)?;
        if turn.drawn.is_some() {
            all.push((turn.at, held.read(kit)?));
        }
    }
    Some(all)
}

/// A place in a buffer for `slot`. An offset of the constant address space is a multiple of 256, one of
/// the device address space may be any whole word.
pub(super) fn offset(lot: &mut Lot, slot: usize) -> u32 {
    let within = if slot % 2 == 1 { 4 * lot.below(8) } else { 0 };
    256 * lot.below(LENGTH / 256 - 1) + within
}

/// How many slots a setter takes from a chance one on, of `slots`.
fn range(lot: &mut Lot, slots: usize) -> (usize, usize) {
    let first = lot.below(slots as u32) as usize;
    (first, 1 + lot.below(3.min(slots - first) as u32) as usize)
}

fn texture(lot: &mut Lot, slot: usize) -> usize {
    let all = if slot < WHOLE_SLOTS { WHOLE } else { SAMPLED };
    lot.below(all as u32) as usize
}

fn buffers(lot: &mut Lot, stage: usize, (first, count): (usize, usize)) -> Set {
    let buffers = (first..first + count).map(|slot| {
        let buffer = lot.below(BUFFERS as u32) as usize;
        (buffer, offset(lot, slot))
    });
    Set::Buffers {
        stage,
        first,
        buffers: buffers.collect(),
        ranged: count > 1 || lot.one_in(4),
    }
}

fn textures(lot: &mut Lot, stage: usize, (first, count): (usize, usize)) -> Set {
    let textures = (first..first + count).map(|slot| texture(lot, slot));
    Set::Textures {
        stage,
        first,
        textures: textures.collect(),
        ranged: count > 1 || lot.one_in(4),
    }
}

fn samplers(lot: &mut Lot, stage: usize, (first, count): (usize, usize)) -> Set {
    let samplers = (0..count).map(|_| lot.below(SAMPLERS.len() as u32) as usize);
    let samplers = samplers.collect();
    let least = lot
        .one_in(3)
        .then(|| (0..count).map(|_| lot.below(2)).collect());
    Set::Samplers {
        stage,
        first,
        samplers,
        least,
        ranged: count > 1 || lot.one_in(4),
    }
}

/// A setter of any kind but a pipeline's behind `held`.
pub(super) fn set(lot: &mut Lot, kit: &Kit, held: &Held) -> Set {
    let stage = lot.below(kit.stages() as u32) as usize;
    match lot.below(if kit.has_textures() { 6 } else { 4 }) {
        0 | 1 => {
            let slot = lot.below(BUFFER_SLOTS as u32) as usize;
            match held.stages[stage].buffers[slot] {
                Some(Place::In(..)) => Set::Offset {
                    stage,
                    slot,
                    offset: offset(lot, slot),
                },
                _ => buffers(lot, stage, (slot, 1)),
            }
        }
        2 => {
            let slots = range(lot, BUFFER_SLOTS);
            buffers(lot, stage, slots)
        }
        3 => Set::Bytes {
            stage,
            slot: lot.below(BUFFER_SLOTS as u32) as usize,
            tag: lot.below(256),
        },
        4 => {
            let slots = range(lot, TEXTURE_SLOTS);
            textures(lot, stage, slots)
        }
        _ => {
            let slots = range(lot, SAMPLER_SLOTS);
            samplers(lot, stage, slots)
        }
    }
}

/// What fills the slots that the pipeline `at` takes and no setter has filled.
pub(super) fn missing(lot: &mut Lot, kit: &Kit, held: &Held, at: usize) -> Vec<Set> {
    let mut sets = Vec::new();
    for (stage, &function) in kit.pipelines[at].iter().enumerate() {
        let (slots, takes) = (&held.stages[stage], &kit.functions[function]);
        for &slot in takes.buffers {
            if slots.buffers[slot].is_none() {
                sets.push(buffers(lot, stage, (slot, 1)));
            }
        }
        let sampled = takes.sampled.iter().map(|(slot, _)| slot);
        for &slot in takes.whole.iter().chain(sampled) {
            if slots.textures[slot].is_none() {
                sets.push(textures(lot, stage, (slot, 1)));
            }
        }
        for &(_, slot) in takes.sampled {
            if slots.samplers[slot].is_none() {
                sets.push(samplers(lot, stage, (slot, 1)));
            }
        }
    }
    sets
}

/// The row's draws. Before each, up to four setters, one of them now and then a setter of the encoder's
/// again, and a pipeline before every third; an encoder begins before every sixth.
pub(super) fn turns(lot: &mut Lot, kit: &Kit) -> Vec<Turn> {
    let mut held = Held::default();
    let mut before: Vec<Set> = Vec::new();
    let turns = (0..DRAWS).map(|at| {
        let begins = at == 0 || lot.one_in(6);
        if begins {
            held = Held::default();
            before.clear();
        }
        let mut sets = Vec::new();
        if begins || lot.one_in(3) {
            sets.push(Set::Pipeline(lot.below(PIPELINES as u32) as usize));
        }
        let apply = |held: &mut Held, set: &Set| {
            *held = held.clone().behind(set).expect("the slot holds a buffer");
        };
        sets.iter().for_each(|set| apply(&mut held, set));
        for _ in 0..lot.below(5) {
            let again = (lot.one_in(4) && !before.is_empty())
                .then(|| before[lot.below(before.len() as u32) as usize].clone())
                .filter(|set| held.clone().behind(set).is_some());
            let set = again.unwrap_or_else(|| set(lot, kit, &held));
            apply(&mut held, &set);
            sets.push(set);
        }
        let pipeline = held.pipeline.expect("the first turn sets one");
        for set in missing(lot, kit, &held, pipeline) {
            apply(&mut held, &set);
            sets.push(set);
        }
        before.extend(sets.iter().cloned());
        Turn {
            at,
            begins,
            sets,
            drawn: Some(()),
        }
    });
    turns.collect()
}
