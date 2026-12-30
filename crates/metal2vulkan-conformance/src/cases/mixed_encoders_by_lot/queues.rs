//! A row's encoders on three queues, which events alone order.
//!
//! Each queue has an event of its own. An encoder waits for the last one of each other queue that
//! writes what it touches, or touches what it writes, often in the middle of a command buffer; what
//! meets nothing of another queue's runs beside it. A texture is waited for whole, whichever of its
//! levels two encoders meet in. Metal states that a signal comes behind the commands of its own command
//! buffer, so each command buffer signals behind the last of its encoders that a wait is for.
//!
//! The host writes a buffer, or the program makes an object anew, as the command buffers are encoded,
//! so either ends every command buffer before it, and the host writes no buffer that a command so far
//! uses.

use super::*;
use std::collections::BTreeSet;

/// The queues, and as many events.
const QUEUE_COUNT: usize = 3;

/// What one encoder waits for another over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Unit {
    Texture(usize),
    Buffer(usize),
}

impl Unit {
    pub(super) fn of(image: Image) -> Self {
        match Memory::of(image) {
            Memory::Buffer(buffer) => Self::Buffer(buffer),
            Memory::Image(image) => Self::Texture(image.texture),
        }
    }

    fn at(at: At) -> Option<Self> {
        match at {
            At::Place | At::Own(_) => None,
            At::Texels(bound) | At::Sampled(bound) => Some(Self::of(bound.image)),
            At::Words(buffer, _) => Some(Self::Buffer(buffer)),
        }
    }
}

/// What an encoder reads and writes.
#[derive(Clone, Default)]
pub(super) struct Touched {
    pub(super) read: Vec<Unit>,
    pub(super) written: Vec<Unit>,
    /// What the vertex functions of a pass use of those, and what anything else does.
    pub(super) early: Vec<Unit>,
    pub(super) late: Vec<Unit>,
}

impl Touched {
    pub(super) fn of(encoder: &Encoder, commands: &[Command]) -> Self {
        let mut touched = Self::default();
        if let Encoder::Pass { targets, deep, .. } = encoder {
            let colors = targets.iter().flatten().map(|target| target.into.image);
            let planes = deep.iter().map(|deep| deep.into.image);
            touched.written.extend(colors.chain(planes).map(Unit::of));
            touched.late.clone_from(&touched.written);
        }
        for command in commands {
            let (read, written) = match *command {
                Command::Draw {
                    from, told, keeps, ..
                } => {
                    let told = told.and_then(|(at, _)| Unit::at(at));
                    touched.read.extend(told);
                    touched.early.extend(told);
                    (Unit::at(from), keeps.map(|(kept, _)| Unit::Buffer(kept)))
                }
                Command::Dispatch { from, into, .. } | Command::Store { from, into, .. } => {
                    (Unit::at(from), Unit::at(into))
                }
                Command::Barrier { .. } => (None, None),
                Command::Bytes { from, into, .. } => {
                    (Some(Unit::Buffer(from.0)), Some(Unit::Buffer(into.0)))
                }
                Command::Fill { buffer, .. } => (None, Some(Unit::Buffer(buffer.0))),
                Command::Rows {
                    buffer,
                    image,
                    inward,
                    ..
                } => {
                    let (buffer, image) = (Unit::Buffer(buffer.0), Unit::of(image.image));
                    match inward {
                        true => (Some(buffer), Some(image)),
                        false => (Some(image), Some(buffer)),
                    }
                }
                Command::Across { from, into, .. } => {
                    (Some(Unit::of(from.image)), Some(Unit::of(into.image)))
                }
                Command::Mipmaps(texture) => (None, Some(Unit::Texture(texture))),
            };
            let stage = match command {
                Command::Store { .. } => &mut touched.early,
                _ => &mut touched.late,
            };
            stage.extend(read.into_iter().chain(written));
            touched.read.extend(read);
            touched.written.extend(written);
        }
        touched
    }

    pub(super) fn all(&self) -> impl Iterator<Item = Unit> + '_ {
        self.read.iter().chain(&self.written).copied()
    }

    pub(super) fn written(&self) -> impl Iterator<Item = Unit> + '_ {
        self.written.iter().copied()
    }

    /// Whether one writes what the other touches.
    pub(super) fn meets(&self, other: &Self) -> bool {
        let reaches =
            |one: &Self, other: &Self| one.written.iter().any(|unit| other.touches(*unit));
        reaches(self, other) || reaches(other, self)
    }

    fn touches(&self, unit: Unit) -> bool {
        self.all().any(|held| held == unit)
    }

    fn forgets(&mut self, unit: Unit) {
        self.read.retain(|held| *held != unit);
        self.written.retain(|held| *held != unit);
    }
}

/// The queue each encoder of a row is on: one to three of them, then another queue's.
fn queues(row: u32) -> Vec<usize> {
    let lot = &mut Lot::of_row(ROWS + row);
    let mut queues = Vec::new();
    let mut queue = 0;
    while queues.len() < ENCODERS as usize {
        let run = 1 + lot.below(3) as usize;
        queues.extend(vec![queue; run]);
        queue = (queue + 1 + lot.below(2) as usize) % QUEUE_COUNT;
    }
    queues
}

/// One command buffer: its queue and its encoders by their places in the row's. Two whose `behind`
/// is one may be encoded in either order.
struct Made {
    queue: usize,
    turns: Vec<usize>,
    behind: u32,
}

/// What orders the encoders of a row.
pub(super) struct Orders {
    made: Vec<Made>,
    /// What each encoder waits for: an event and its value.
    waits: Vec<Vec<(usize, u64)>>,
    /// The encoders behind which their queue's event is signalled, with one more than their place.
    signals: BTreeSet<usize>,
}

/// A command buffer and its queue.
pub(super) type Placed = (usize, Vec<RenderWork>);

impl Orders {
    /// Those of `turns`, whose command buffers end where another queue's begins when each is committed
    /// `at_once`, so that it waits for none that is not committed yet.
    pub(super) fn of(row: u32, turns: &[Turn], at_once: bool) -> Self {
        let queues = queues(row);
        let mut made: Vec<Made> = Vec::new();
        let mut open = [None; QUEUE_COUNT];
        let mut behind = 0;
        let mut seen: [Vec<(usize, Touched)>; QUEUE_COUNT] = Default::default();
        let mut waited = [[0; QUEUE_COUNT]; QUEUE_COUNT];
        let mut waits = vec![Vec::new(); turns.len()];
        let mut signals = BTreeSet::new();
        // The command buffer of each encoder.
        let mut within = vec![None; turns.len()];
        for (at, turn) in turns.iter().enumerate() {
            let queue = queues[turn.at as usize];
            if turn.begins {
                open[queue] = None;
            }
            let Some(encoder) = &turn.drawn else { continue };
            let while_encoding = matches!(encoder, Encoder::Host { .. } | Encoder::Anew(_));
            if while_encoding {
                open = [None; QUEUE_COUNT];
                behind += 1;
            }
            if at_once && open[queue].is_none_or(|open| open + 1 != made.len()) {
                open = [None; QUEUE_COUNT];
            }
            let into = *open[queue].get_or_insert_with(|| {
                made.push(Made {
                    queue,
                    turns: Vec::new(),
                    behind,
                });
                made.len() - 1
            });
            made[into].turns.push(at);
            behind += u32::from(while_encoding);
            within[at] = Some(into);
            if *encoder == Encoder::Anew(Object::Buffer) {
                // The words of the next are of memory no command used.
                let held = seen.iter_mut().flatten();
                held.for_each(|(_, touched)| touched.forgets(Unit::Buffer(SHARED)));
            }
            let touched = Touched::of(encoder, &turn.sets);
            for other in (0..QUEUE_COUNT).filter(|&other| other != queue) {
                let met: Vec<usize> = (seen[other].iter())
                    .filter(|(at, held)| *at >= waited[queue][other] && held.meets(&touched))
                    .map(|(at, _)| *at)
                    .collect();
                let Some(&last) = met.last() else { continue };
                waited[queue][other] = last + 1;
                waits[at].push((other, last as u64 + 1));
                // The last it meets of each command buffer.
                for (n, &at) in met.iter().enumerate() {
                    let next = met.get(n + 1).map(|&next| within[next]);
                    if next != Some(within[at]) {
                        signals.insert(at);
                    }
                }
            }
            seen[queue].push((at, touched));
        }
        if !at_once {
            let lot = &mut Lot::of_row(2 * ROWS + row);
            for at in 1..made.len() {
                let (one, other) = (&made[at - 1], &made[at]);
                if one.queue != other.queue && one.behind == other.behind && lot.one_in(2) {
                    made.swap(at - 1, at);
                }
            }
        }
        Self {
            made,
            waits,
            signals,
        }
    }

    /// How many waits there are, and how many of them are in the middle of a command buffer.
    #[cfg(test)]
    pub(super) fn counted(&self) -> [usize; 2] {
        let middles = self.made.iter().flat_map(|made| made.turns.iter().skip(1));
        [
            self.waits.iter().flatten().count(),
            middles.flat_map(|&at| &self.waits[at]).count(),
        ]
    }

    /// The command buffers of `turns`, in the order they are committed, each encoder encoded by
    /// `encoded`, which gives none for one that is empty.
    pub(super) fn placed(
        &self,
        turns: &[Turn],
        mut encoded: impl FnMut(&Turn) -> Result<Option<RenderWork>, Abort>,
    ) -> Result<Vec<Placed>, Abort> {
        let mut placed = Vec::new();
        for made in &self.made {
            let mut work = Vec::new();
            for &at in &made.turns {
                let waits = self.waits[at].iter();
                work.extend(
                    waits.map(|&(event, value)| RenderWork::WaitForEventAt { event, value }),
                );
                work.extend(encoded(&turns[at])?);
                if self.signals.contains(&at) {
                    work.push(RenderWork::SignalEventAt {
                        event: made.queue,
                        value: at as u64 + 1,
                    });
                }
            }
            if !work.is_empty() {
                placed.push((made.queue, work));
            }
        }
        Ok(placed)
    }
}
