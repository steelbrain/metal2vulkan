//! What vertex functions store inside a pass, and the barriers that order it before the reads of
//! later draws.
//!
//! Apple's GPUs take a render barrier after the vertex stage alone, and run every vertex function of a
//! pass before its fragments. So a pass here stores nothing in its vertex functions that a draw of
//! the pass read before, or that one stored: a barrier makes a store visible to the loads behind it,
//! and orders nothing else.

use super::held::{Held, Undefined};
use super::lot::{a_part, a_source, an_image, Apart};
use super::*;
use metal2vulkan::metal::{BarrierScope, RenderStages};
use std::collections::HashMap;

/// The most resources a barrier names.
const NAMED: usize = 4;
/// The place of an image's texels in [`Stores`] that stands for all of them.
const WHOLE: u32 = u32::MAX;

/// What stores a barrier orders: those to a type of resource, or to these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ordered {
    Scope { buffers: bool, textures: bool },
    Named([Option<Memory>; NAMED]),
}

/// The stages whose loads it orders them before. Fragments come behind vertices, so the first two are
/// one to every draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Before {
    Both,
    Vertices,
    Fragments,
}

/// The stage a draw reads something in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    Vertex,
    Fragment,
}

impl Ordered {
    const ALL: Self = Self::Scope {
        buffers: true,
        textures: true,
    };

    /// The scope Metal takes, or none of a barrier that names what it orders.
    pub(super) fn scope(self) -> Option<BarrierScope> {
        let Self::Scope { buffers, textures } = self else {
            return None;
        };
        Some(match (buffers, textures) {
            (true, false) => BarrierScope::BUFFERS,
            (false, _) => BarrierScope::TEXTURES,
            _ => BarrierScope::BUFFERS.union(BarrierScope::TEXTURES),
        })
    }

    /// What it names.
    pub(super) fn named(self) -> Vec<Memory> {
        match self {
            Self::Scope { .. } => Vec::new(),
            Self::Named(named) => named.into_iter().flatten().collect(),
        }
    }

    /// Whether it orders a store to `memory`. The words under a texture are of both types.
    fn orders(self, memory: Memory) -> bool {
        match (self, memory) {
            (Self::Scope { buffers, textures }, Memory::Buffer(UNDER)) => buffers && textures,
            (Self::Scope { buffers, .. }, Memory::Buffer(_)) => buffers,
            (Self::Scope { textures, .. }, Memory::Image(_)) => textures,
            (Self::Named(named), memory) => named.contains(&Some(memory)),
        }
    }
}

impl Before {
    pub(super) fn stages(self) -> RenderStages {
        match self {
            Self::Both => RenderStages::VERTEX.union(RenderStages::FRAGMENT),
            Self::Vertices => RenderStages::VERTEX,
            Self::Fragments => RenderStages::FRAGMENT,
        }
    }
}

/// What a pass's draws so far did to a word or an image.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Did {
    Read,
    /// A vertex function stored it, and whether a barrier since is before the vertex functions and
    /// before the fragment functions behind it.
    Stored([bool; 2]),
}

/// What the draws of a pass so far read and stored: word by word of a buffer, and an image as one.
#[derive(Clone, Default)]
pub(super) struct Stores(HashMap<(Memory, u32), Did>);

impl Stores {
    /// Where `from` lies for the step at `x`, `y`, and the place that stands for it.
    fn places(from: At, x: u32, y: u32) -> Option<(Memory, u32, u32)> {
        let place = match from {
            At::Texels(Bound { image, .. }) | At::Sampled(Bound { image, .. }) => {
                let last = image.side() - 1;
                let (x, y) = (x & last, y & last);
                match image.texture {
                    LAID => y * PITCH + x,
                    _ => y * SIDE + x,
                }
            }
            At::Words(_, first) => first + y * SIDE + x,
            At::Place | At::Own(_) => return None,
        };
        let memory = from.memory()?;
        let whole = match memory {
            Memory::Buffer(_) => place,
            Memory::Image(_) => WHOLE,
        };
        Some((memory, place, whole))
    }

    /// Notes a read of `from`, where it is none of what a store that no barrier orders before it wrote.
    fn read(&mut self, from: At, stage: Stage, x: u32, y: u32) -> Result<(), Undefined> {
        let Some((memory, _, whole)) = Self::places(from, x, y) else {
            return Ok(());
        };
        match self.0.entry((memory, whole)).or_insert(Did::Read) {
            Did::Stored(ordered) if !ordered[stage as usize] => Err(Undefined),
            _ => Ok(()),
        }
    }

    /// Notes a store into `into`, where no draw of the pass read or stored it.
    fn store(&mut self, into: At, x: u32, y: u32) -> Result<(), Undefined> {
        let (memory, place, whole) = Self::places(into, x, y).ok_or(Undefined)?;
        let fresh = Did::Stored([false; 2]);
        if whole != place && *self.0.entry((memory, whole)).or_insert(fresh) != fresh {
            return Err(Undefined);
        }
        match self.0.insert((memory, place), fresh).is_none() {
            true => Ok(()),
            false => Err(Undefined),
        }
    }

    fn barrier(&mut self, of: Ordered, before: Before) {
        for ((memory, _), did) in &mut self.0 {
            if let Did::Stored(ordered) = did {
                if of.orders(*memory) {
                    ordered[0] |= before != Before::Fragments;
                    ordered[1] = true;
                }
            }
        }
    }

    /// What holds a store that no barrier orders before every stage, each once and in one order.
    fn pending(&self) -> Vec<Memory> {
        let every = images(DEEP).into_iter().map(Memory::of);
        let every = every.chain((0..BUFFERS).map(Memory::Buffer));
        let mut pending = Vec::new();
        for memory in every {
            let stored = |((held, _), did): (&(Memory, u32), &Did)| {
                *held == memory && matches!(did, Did::Stored(ordered) if *ordered != [true; 2])
            };
            if !pending.contains(&memory) && self.0.iter().any(stored) {
                pending.push(memory);
            }
        }
        pending
    }
}

impl Held {
    /// Notes that a draw reads `from` at `x`, `y` in `stage`.
    pub(super) fn reads(
        &mut self,
        from: At,
        stage: Stage,
        x: u32,
        y: u32,
    ) -> Result<(), Undefined> {
        match self.kinds.barriers {
            true => self.stores.read(from, stage, x, y),
            false => Ok(()),
        }
    }

    /// A draw whose vertex function stores.
    pub(super) fn store(
        &mut self,
        (from, into): (At, At),
        salt: u32,
        area: Area,
    ) -> Result<(), Undefined> {
        for (x, y) in area.texels() {
            self.reads(from, Stage::Vertex, x, y)?;
            self.stores.store(into, x, y)?;
            self.step((from, into), salt, x, y)?;
        }
        Ok(())
    }

    /// What the vertex function of a draw adds to its salt.
    pub(super) fn told(&mut self, (from, [x, y]): Told) -> Result<u32, Undefined> {
        self.reads(from, Stage::Vertex, x, y)?;
        Ok(match from {
            At::Texels(Bound { image, .. }) => self.texel(image, x, y).ok_or(Undefined)?[0],
            _ => word_at(self, from).ok_or(Undefined)?,
        } & 255)
    }

    pub(super) fn barrier(&mut self, of: Ordered, before: Before) {
        self.stores.barrier(of, before);
    }
}

fn word_at(held: &Held, from: At) -> Option<u32> {
    match from {
        At::Words(buffer, first) => held.buffers[buffer][first as usize],
        _ => None,
    }
}

/// What a vertex function reads for every fragment of its draw: a word of a buffer, or the texel of an
/// image of words.
pub(super) type Told = (At, [u32; 2]);

/// What the draws of a pass drawn by lot stored so far, and the last of each kind.
#[derive(Default)]
pub(super) struct Among {
    parts: Vec<(At, Area)>,
    store: Option<Command>,
    pub(super) draw: Option<Command>,
}

/// Whether two steps read or write memory through the same binding.
fn alike(one: At, other: At) -> bool {
    match (one, other) {
        (At::Words(one, _), At::Words(other, _)) => one == other,
        _ => one == other,
    }
}

impl Among {
    /// What a store of the pass wrote, and where, whether or not a barrier came since.
    fn part(&self, lot: &mut Lot) -> Option<(At, Area)> {
        let (at, area) = match self.parts.is_empty() {
            true => return None,
            false => lot.of(&self.parts),
        };
        let at = match at {
            At::Texels(Bound { image, viewed }) if image.texture < LAID => At::Texels(Bound {
                image,
                viewed: viewed ^ lot.one_in(2),
            }),
            at => at,
        };
        Some((at, area))
    }

    /// Up to two draws that store and up to one barrier, ahead of a draw or of the pass's end.
    pub(super) fn stores(
        &mut self,
        lot: &mut Lot,
        held: &mut Held,
        apart: &Apart<'_>,
        commands: &mut Vec<Command>,
    ) {
        for _ in 0..lot.below(3) {
            let Some(store) = (0..8).find_map(|_| self.a_store(lot, held, apart)) else {
                continue;
            };
            let Command::Store { into, area, .. } = store else {
                unreachable!("a store")
            };
            self.parts.push((into, area));
            self.store = Some(store);
            commands.push(store);
        }
        let pending = held.stores.pending();
        if lot.one_in(if pending.is_empty() { 6 } else { 4 }) == pending.is_empty() {
            let barrier = a_barrier(lot, &pending);
            let Command::Barrier { of, before } = barrier else {
                unreachable!("a barrier")
            };
            held.barrier(of, before);
            commands.push(barrier);
        }
    }

    /// A draw that stores, which `held` then holds: one in two like the last but for what it states in
    /// bytes. None where the lot fell on what the pass may not do.
    fn a_store(&self, lot: &mut Lot, held: &mut Held, apart: &Apart<'_>) -> Option<Command> {
        let apart = &Apart {
            stage: Some(Stage::Vertex),
            own: &[],
            ..*apart
        };
        let (from, into) = match self.store {
            Some(Command::Store { from, into, .. }) if lot.one_in(2) => {
                let behind = self.part(lot).filter(|(at, _)| alike(*at, from));
                let from = behind.map_or_else(|| moved(lot, from), |(at, _)| at);
                (Some(from), moved(lot, into))
            }
            _ => {
                let into = match lot.one_in(3) {
                    true => {
                        let (buffer, first) = a_part(lot);
                        At::Words(buffer, first)
                    }
                    false => At::Texels(an_image(lot, &[0, 1, 2], None)),
                };
                (None, into)
            }
        };
        let rendered =
            matches!(into, At::Texels(bound) if apart.rendered.contains(&bound.image.texture));
        if rendered
            || into
                .memory()
                .is_some_and(|into| apart.written.contains(&into))
        {
            return None;
        }
        let side = match into {
            At::Texels(bound) => bound.image.side(),
            _ => SIDE,
        };
        let area = Area::drawn(lot, side);
        let from = match (from, self.part(lot)) {
            (Some(from), _) => from,
            (None, Some((from, _))) if lot.one_in(2) => from,
            _ => a_source(lot, held, apart, area),
        };
        let store = Command::Store {
            from,
            salt: lot.below(256),
            into,
            area,
        };
        if from.kind() > 7 || !apart.allows(held, from, area) {
            return None;
        }
        let mut next = held.clone();
        next.command(&store).ok()?;
        *held = next;
        Some(store)
    }

    /// The last draw again, with other bytes and over another area: what the runtime takes a shorter way
    /// for. None where there was none, or the lot fell on what the pass may not read.
    pub(super) fn again(
        &self,
        lot: &mut Lot,
        held: &Held,
        apart: &Apart<'_>,
        side: u32,
    ) -> Option<Command> {
        let last = self.draw?;
        (0..4).find_map(|_| {
            let Command::Draw {
                from,
                told,
                blend,
                masked,
                tests,
                ..
            } = last
            else {
                unreachable!("a draw")
            };
            let (from, area) = match (from, self.source(lot, side)) {
                (At::Words(..), Some((at, area))) if alike(at, from) => (at, area),
                (from, _) => (moved(lot, from), Area::drawn(lot, side)),
            };
            let told = told.map(|(at, _)| match at {
                At::Texels(bound) => (at, [0; 2].map(|_| lot.below(bound.image.side()))),
                at => (moved(lot, at), [0; 2]),
            });
            let known =
                !from.both_ways(told) && told.is_none_or(|told| told_known(held, apart, told));
            (known && apart.allows(held, from, area)).then(|| Command::Draw {
                from,
                told,
                salt: lot.below(256),
                blend,
                masked,
                area,
                keeps: None,
                tests,
            })
        })
    }

    /// What a store of the pass wrote and an area for a draw of it, of an image of `side` texels a
    /// side: one time in two those it wrote.
    pub(super) fn source(&self, lot: &mut Lot, side: u32) -> Option<(At, Area)> {
        let area = Area::drawn(lot, side);
        let (at, stored) = self.part(lot)?;
        let within = |axis: usize| {
            let first = stored.origin[axis];
            (first < side).then(|| (first, stored.size[axis].min(side - first)))
        };
        let part = within(0)
            .zip(within(1))
            .map(|((x, width), (y, height))| Area {
                origin: [x, y],
                size: [width, height],
            });
        match part {
            Some(part) if lot.one_in(2) => Some((at, part)),
            _ => Some((at, area)),
        }
    }

    /// What a draw's vertex function reads for its fragments: in one draw of three, and of what the pass
    /// stored where it can.
    pub(super) fn told(&self, lot: &mut Lot, held: &Held, apart: &Apart<'_>) -> Option<Told> {
        if !lot.one_in(3) {
            return None;
        }
        (0..6).find_map(|_| {
            let from = match self.part(lot) {
                Some((from, area)) if lot.one_in(2) => match from {
                    At::Words(buffer, first) => {
                        let [x, y] = area.origin;
                        (At::Words(buffer, first + y * SIDE + x), [0; 2])
                    }
                    at => (at, area.origin),
                },
                _ => match lot.one_in(2) {
                    true => {
                        let (buffer, first) = a_part(lot);
                        (At::Words(buffer, first), [0; 2])
                    }
                    false => {
                        let bound = an_image(lot, &[2], None);
                        let at = [0; 2].map(|_| lot.below(bound.image.side()));
                        (At::Texels(bound), at)
                    }
                },
            };
            told_known(held, apart, from).then_some(from)
        })
    }
}

/// `at` through the same binding, from another word on where it is of a buffer.
fn moved(lot: &mut Lot, at: At) -> At {
    match at {
        At::Words(buffer, _) => At::Words(buffer, a_part(lot).1),
        at => at,
    }
}

/// Whether a vertex function that hands on one word may read `told`.
fn told_known(held: &Held, apart: &Apart<'_>, (at, origin): Told) -> bool {
    let apart = Apart {
        stage: Some(Stage::Vertex),
        ..*apart
    };
    let area = Area {
        origin,
        size: [1; 2],
    };
    matches!(at.kind(), 3 | 6 | 7) && apart.allows(held, at, area)
}

/// A barrier behind stores to `pending`, which it may leave some of.
fn a_barrier(lot: &mut Lot, pending: &[Memory]) -> Command {
    let laid = pending.contains(&Memory::Buffer(UNDER));
    let of = match lot.below(4) {
        0 => Ordered::ALL,
        1 if !pending.is_empty() => Ordered::Scope {
            buffers: laid || pending.iter().any(|held| matches!(held, Memory::Buffer(_))),
            textures: laid || pending.iter().any(|held| matches!(held, Memory::Image(_))),
        },
        2 if !pending.is_empty() => {
            Ordered::Named(std::array::from_fn(|at| pending.get(at).copied()))
        }
        _ => {
            let buffers = lot.one_in(2);
            Ordered::Scope {
                buffers,
                textures: !buffers,
            }
        }
    };
    Command::Barrier {
        of,
        before: lot.of(&[Before::Both, Before::Vertices, Before::Fragments]),
    }
}
