//! Places of an untracked heap that several resources take by turns, ordered by fences alone.
//!
//! Three places hold the textures and the private buffers of a row by turns: colour targets, depths
//! and buffers. What takes a place leaves nothing defined of what held it, and writes each image whole
//! before a command reads or loads it, as Metal asks of a resource whose place another was last in.
//! No command reads what another has taken the place of, not even a copy whose bytes nothing shows, and
//! no blit copies a box inside one texture, which Metal defines in no placement heap.
//!
//! Metal orders nothing of an untracked heap by itself. Each encoder updates a fence behind its last
//! stage, and a pass another behind its vertex functions. An encoder waits for the last that wrote a
//! place it uses and, where it writes the place, for those that read it since: a pass ahead of the
//! first stage that needs it, and for what only the vertex functions of a pass used, behind them. A
//! fence no encoder will wait for again is updated anew by another. Within an encoder one place holds
//! one resource, and two blits of one never meet, so the program needs no order there.

use super::held::Undefined;
use super::queues::{Touched, Unit};
use super::*;
use crate::render::HeapPlace;
use metal2vulkan::metal::RenderStages;

/// How many places the heap has.
const PLACES: usize = 3;
/// The bytes from one place to the next, more than any resource of a row takes.
const APART: u64 = 1 << 20;
/// What lies in the heap.
const PLACED: [Unit; 8] = [
    Unit::Texture(CODES),
    Unit::Texture(DEPTH),
    Unit::Buffer(PRIVATE),
    Unit::Texture(FLOATS),
    Unit::Texture(BOTH),
    Unit::Buffer(UNDER),
    Unit::Texture(2),
    Unit::Texture(LOOSE),
];

/// The place of `unit` in the heap of a row, or none of one that has memory of its own.
fn place(row: u32, unit: Unit) -> Option<usize> {
    let at = PLACED.iter().position(|held| *held == unit)?;
    // Each row has another three share a place.
    let step = [1, 3, 5, 7][row as usize % 4];
    Some((at * step + row as usize / 4) % PLACED.len() % PLACES)
}

/// The heap of a row.
pub(super) struct Placed {
    row: u32,
    heap: Handle,
}

impl Placed {
    pub(super) fn new(b: &mut Bench<'_>, row: u32) -> Result<Self, Abort> {
        let heap = HeapSpec::placement(PLACES as u64 * APART, Storage::Private);
        let heap = b.heap(&heap.tracked(HazardTrackingMode::Untracked))?;
        Ok(Self { row, heap })
    }

    /// Where `unit` lies.
    pub(super) fn of(&self, unit: Unit) -> Option<HeapPlace> {
        let heap = self.heap;
        place(self.row, unit).map(|place| HeapPlace {
            heap,
            offset: place as u64 * APART,
        })
    }
}

/// What holds each place, and what of that nothing wrote yet.
#[derive(Clone, Default)]
pub(super) struct Holders {
    held: [Option<Unit>; PLACES],
    fresh: Vec<Image>,
    /// How many times a resource took a place another was in.
    pub(super) taken: u32,
}

impl Holders {
    /// Has `unit` take its place, and says whether it was not there.
    fn takes(&mut self, row: u32, unit: Unit) -> bool {
        let Some(place) = place(row, unit) else {
            return false;
        };
        let before = self.held[place].replace(unit);
        if before == Some(unit) {
            return false;
        }
        self.taken += u32::from(before.is_some());
        true
    }
}

impl super::held::Held {
    /// The row whose places these are, where it has some.
    fn places(&self) -> Option<u32> {
        self.kinds.places
    }

    /// Whether `unit` is where the next command finds it.
    pub(super) fn holds(&self, unit: Unit) -> bool {
        let place = self.places().and_then(|row| place(row, unit));
        place.is_none_or(|place| self.holders.held[place] == Some(unit))
    }

    /// Whether a pass may load `image`.
    pub(super) fn loadable(&self, image: Image) -> bool {
        self.holds(Unit::of(image)) && !self.holders.fresh.contains(&image)
    }

    /// Has each of `units` take its place.
    pub(super) fn take_places(&mut self, units: impl IntoIterator<Item = Unit>) {
        let Some(row) = self.places() else { return };
        for unit in units {
            if !self.holders.takes(row, unit) {
                continue;
            }
            let there = PLACED
                .into_iter()
                .filter(|held| place(row, *held) == place(row, unit));
            for lost in there {
                for image in images(self.kinds)
                    .into_iter()
                    .filter(|image| Unit::of(*image) == lost)
                {
                    self.over(image, image.side(), |_| None);
                    self.holders.fresh.retain(|fresh| *fresh != image);
                    if lost == unit && image.texture != LAID {
                        self.holders.fresh.push(image);
                    }
                }
                if let Unit::Buffer(buffer) = lost {
                    self.buffers[buffer].fill(None);
                }
            }
        }
    }

    /// Notes a write of `area` of `image`, which is whole where nothing wrote the image since it took its
    /// place.
    pub(super) fn writes(&mut self, image: Image, area: Area) -> Result<(), Undefined> {
        if self.places().is_none() {
            return Ok(());
        }
        let fresh = self.holders.fresh.contains(&image);
        if !self.holds(Unit::of(image)) || fresh && area != Area::whole(image) {
            return Err(Undefined);
        }
        self.holders.fresh.retain(|held| *held != image);
        Ok(())
    }

    /// The same of what a step writes.
    pub(super) fn writes_at(&mut self, into: At, area: Area) -> Result<(), Undefined> {
        match into {
            At::Texels(Bound { image, .. }) => self.writes(image, area),
            At::Words(buffer, _) if !self.holds(Unit::Buffer(buffer)) => Err(Undefined),
            _ => Ok(()),
        }
    }

    /// The same of a pass that has `image` as an attachment.
    pub(super) fn attaches(&mut self, image: Image, load: LoadAction) -> Result<(), Undefined> {
        match load {
            LoadAction::Load if !self.loadable(image) => Err(Undefined),
            _ => {
                self.holders.fresh.retain(|held| *held != image);
                Ok(())
            }
        }
    }

    /// Takes the places of what `encoder` writes, where one resource of each place is all it uses, no
    /// two blits of it meet in the heap, and what it reads is there.
    pub(super) fn takes_places(
        &mut self,
        encoder: &Encoder,
        commands: &[Command],
    ) -> Result<(), Undefined> {
        let Some(row) = self.places() else {
            return Ok(());
        };
        if matches!(encoder, Encoder::Host { .. } | Encoder::Anew(_)) {
            return Err(Undefined);
        }
        let touched = Touched::of(encoder, commands);
        let shared = |unit: Unit| {
            let beside = |other: Unit| other != unit && place(row, other) == place(row, unit);
            place(row, unit).is_some() && touched.all().any(beside)
        };
        if touched.all().any(shared) {
            return Err(Undefined);
        }
        // Metal defines a copy inside one texture of a placement heap only by the call that copies whole
        // levels and slices.
        let inside = |command: &Command| match command {
            Command::Across { from, into, .. } => {
                let unit = Unit::of(from.image);
                unit == Unit::of(into.image) && place(row, unit).is_some()
            }
            _ => false,
        };
        if commands.iter().any(inside) {
            return Err(Undefined);
        }
        if matches!(encoder, Encoder::Blits) {
            let blits: Vec<_> = (commands.iter())
                .map(|command| Touched::of(encoder, std::slice::from_ref(command)))
                .collect();
            let meet = |at: usize| blits[..at].iter().any(|held| held.meets(&blits[at]));
            if (1..blits.len()).any(meet) {
                return Err(Undefined);
            }
        }
        self.take_places(touched.written().collect::<Vec<_>>());
        match touched.read.iter().all(|&unit| self.holds(unit)) {
            true => Ok(()),
            false => Err(Undefined),
        }
    }
}

/// The accesses of a place that the next one waits for: the last that wrote it and those that read it
/// since, as the numbers of the fences that tell when.
#[derive(Default)]
struct Since {
    written: Option<usize>,
    read: Vec<usize>,
}

/// The fences of a row, and what each place waits for.
#[derive(Default)]
pub(super) struct Fences {
    made: Vec<Handle>,
    since: [Since; PLACES],
}

impl Fences {
    /// A fence that nothing waits for any more, or a new one.
    fn free(&mut self, b: &mut Bench<'_>, but: Option<usize>) -> Result<usize, Abort> {
        let held = |fence: usize| {
            but == Some(fence)
                || (self.since.iter())
                    .any(|since| since.written == Some(fence) || since.read.contains(&fence))
        };
        if let Some(free) = (0..self.made.len()).find(|&fence| !held(fence)) {
            return Ok(free);
        }
        self.made.push(b.fence()?);
        Ok(self.made.len() - 1)
    }

    /// `work`, which is `encoder` and its `commands`, between its waits and its updates.
    pub(super) fn around(
        &mut self,
        b: &mut Bench<'_>,
        row: u32,
        (encoder, commands): (&Encoder, &[Command]),
        work: RenderWork,
    ) -> Result<RenderWork, Abort> {
        let touched = Touched::of(encoder, commands);
        let place = |unit: &Unit| place(row, *unit);
        let of = |units: &[Unit]| -> Vec<usize> { units.iter().filter_map(place).collect() };
        let (read, written) = (of(&touched.read), of(&touched.written));
        // Those a vertex function uses, and those another stage does.
        let (early, late) = (of(&touched.early), of(&touched.late));
        let mut waits: Vec<(usize, bool)> = Vec::new();
        let mut wait = |fence: usize, before_vertices: bool| {
            match waits.iter_mut().find(|(held, _)| *held == fence) {
                Some((_, held)) => *held |= before_vertices,
                None => waits.push((fence, before_vertices)),
            };
        };
        for (place, since) in self.since.iter().enumerate() {
            let needed = early.contains(&place);
            if read.contains(&place) || written.contains(&place) {
                since.written.iter().for_each(|&fence| wait(fence, needed));
            }
            if written.contains(&place) {
                since.read.iter().for_each(|&fence| wait(fence, needed));
            }
        }
        // Waited for ahead of the updates, so the encoder's own may be one of those.
        let behind = self.free(b, None)?;
        let behind_vertices = match encoder {
            Encoder::Pass { .. } => Some(self.free(b, Some(behind))?),
            _ => None,
        };
        for (place, since) in self.since.iter_mut().enumerate() {
            let fence = match behind_vertices {
                Some(fence) if !late.contains(&place) => fence,
                _ => behind,
            };
            if written.contains(&place) {
                *since = Since {
                    written: Some(fence),
                    read: Vec::new(),
                };
            } else if read.contains(&place) {
                since.read.push(fence);
            }
        }
        let waits: Vec<_> = (waits.into_iter())
            .map(|(fence, before_vertices)| (self.made[fence], before_vertices))
            .collect();
        let (behind, behind_vertices) = (
            self.made[behind],
            behind_vertices.map(|fence| self.made[fence]),
        );
        Ok(match work {
            RenderWork::Pass(mut pass) => {
                let mut steps: Vec<_> = (waits.iter())
                    .map(|&(fence, before_vertices)| RenderStep::WaitForFence {
                        fence,
                        before: match before_vertices {
                            true => RenderStages::VERTEX,
                            false => RenderStages::FRAGMENT,
                        },
                    })
                    .collect();
                steps.append(&mut pass.steps);
                let after = [RenderStages::VERTEX, RenderStages::FRAGMENT];
                let updates = [behind_vertices, Some(behind)].into_iter().zip(after);
                steps.extend(updates.filter_map(|(fence, after)| {
                    fence.map(|fence| RenderStep::UpdateFence { fence, after })
                }));
                pass.steps = steps;
                RenderWork::Pass(pass)
            }
            RenderWork::Compute {
                dispatching,
                steps: dispatches,
            } => {
                let waits = (waits.iter()).map(|&(fence, _)| ComputeStep::WaitForFence { fence });
                let mut steps: Vec<_> = waits.chain(dispatches).collect();
                steps.push(ComputeStep::UpdateFence { fence: behind });
                RenderWork::Compute { dispatching, steps }
            }
            RenderWork::Blit(mut pass) => {
                pass.waits = waits.iter().map(|&(fence, _)| fence).collect();
                pass.updates = Some(behind);
                RenderWork::Blit(pass)
            }
            _ => unreachable!("no encoder of these rows"),
        })
    }
}
