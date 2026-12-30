//! What the cases drawn by lot share: a chance order that is the same each time, the turns a row is
//! made of, and the way a wrong answer shrinks to the turns it needs.

use crate::scene::Parted;
use metal2vulkan::metal::state::StencilDescriptor;
use metal2vulkan::metal::{CompareFunction, StencilOperation};

/// Numbers in a chance order that is the same each time.
pub(super) struct Lot(u32);

impl Lot {
    pub(super) fn of_row(row: u32) -> Lot {
        Lot(0x2545_f491_u32.wrapping_mul(row + 1))
    }

    /// One of the numbers below `end`.
    pub(super) fn below(&mut self, end: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) % end
    }

    /// Whether a chance of one in `times` falls.
    pub(super) fn one_in(&mut self, times: u32) -> bool {
        self.below(times) == 0
    }

    pub(super) fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len() as u32) as usize]
    }
}

/// A draw of a row and what comes before it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Turn<S, D> {
    /// Its place in the row, which what it writes names.
    pub(super) at: u32,
    /// An encoder begins with it.
    pub(super) begins: bool,
    /// The setters before it.
    pub(super) sets: Vec<S>,
    /// The draw, or none where [`shrunk`] left the setters alone.
    pub(super) drawn: Option<D>,
}

/// The fewest of `turns` that are `sound` and that `differs` still answers true for: a draw, an
/// encoder's beginning and a setter are taken away one at a time, over and over, until each that is
/// left is needed. `_parted` says that the row may be drawn that often ([`Bench::parted`]).
///
/// [`Bench::parted`]: crate::scene::Bench::parted
pub(super) fn shrunk<S: Clone, D: Clone, E>(
    _parted: Parted,
    turns: Vec<Turn<S, D>>,
    sound: impl Fn(&[Turn<S, D>]) -> bool,
    mut differs: impl FnMut(&[Turn<S, D>]) -> Result<bool, E>,
) -> Result<Vec<Turn<S, D>>, E> {
    let mut kept = turns;
    loop {
        let mut found = false;
        let mut parts = Vec::new();
        parts.extend((0..kept.len()).map(|at| (at, Part::Draw)));
        parts.extend((1..kept.len()).map(|at| (at, Part::Beginning)));
        for (at, turn) in kept.iter().enumerate() {
            // The last first, so the places of those before it stand.
            parts.extend((0..turn.sets.len()).rev().map(|set| (at, Part::Set(set))));
        }
        for (at, part) in parts {
            let mut less = kept.clone();
            if part.leaves(&mut less[at]) && sound(&less) && differs(&less)? {
                (kept, found) = (less, true);
            }
        }
        if !found {
            kept.retain(|turn| turn.begins || turn.drawn.is_some() || !turn.sets.is_empty());
            return Ok(kept);
        }
    }
}

/// What [`shrunk`] takes away of a turn.
#[derive(Clone, Copy)]
enum Part {
    Draw,
    /// The end of the encoder before it.
    Beginning,
    Set(usize),
}

impl Part {
    /// Take it from `turn`; whether there was one.
    fn leaves<S, D>(self, turn: &mut Turn<S, D>) -> bool {
        match self {
            Part::Draw => turn.drawn.take().is_some(),
            Part::Beginning => {
                let began = turn.begins;
                turn.begins = false;
                began
            }
            Part::Set(at) => {
                turn.sets.remove(at);
                true
            }
        }
    }
}

/// Whether `new` passes `compare` over what is `kept`.
pub(super) fn compares(compare: CompareFunction, new: f64, kept: f64) -> bool {
    match compare {
        CompareFunction::Never => false,
        CompareFunction::Less => new < kept,
        CompareFunction::Equal => new == kept,
        CompareFunction::LessEqual => new <= kept,
        CompareFunction::Greater => new > kept,
        CompareFunction::NotEqual => new != kept,
        CompareFunction::GreaterEqual => new >= kept,
        CompareFunction::Always => true,
        other => unreachable!("Metal has no {other:?} here"),
    }
}

/// What `operation` leaves of a stencil of `kept`.
pub(super) fn stencil_left(
    face: &StencilDescriptor,
    operation: StencilOperation,
    kept: u32,
    to: u32,
) -> u32 {
    let new = match operation {
        StencilOperation::Keep => kept,
        StencilOperation::Zero => 0,
        StencilOperation::Replace => to,
        StencilOperation::IncrementClamp => (kept + 1).min(0xff),
        StencilOperation::DecrementClamp => kept.saturating_sub(1),
        StencilOperation::Invert => !kept,
        StencilOperation::IncrementWrap => kept + 1,
        StencilOperation::DecrementWrap => kept.wrapping_sub(1),
        other => unreachable!("Metal has no {other:?} here"),
    };
    (kept & !face.write_mask | new & face.write_mask) & 0xff
}

#[cfg(test)]
mod tests {
    use crate::transcript::Node;

    fn names(node: &Node, name: &str) -> bool {
        node.name.as_str() == name || node.children.iter().any(|child| names(child, name))
    }

    /// A case drawn by lot says `smallest` where a side's answer parts from its own model of Metal's
    /// documents. A recording with one holds a wrong answer of Metal's, or a wrong model.
    #[test]
    fn metal_answers_every_lot_as_its_documents_say() {
        let wrong: Vec<_> = (crate::cases::all().iter())
            .filter_map(|case| crate::recording::read(case.name()).ok())
            .filter(|recording| {
                let outcomes = recording.answers.iter().flat_map(|answer| &answer.outcomes);
                (outcomes.into_iter()).any(|outcome| names(&outcome.transcript.root, "smallest"))
            })
            .map(|recording| recording.case)
            .collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }
}
