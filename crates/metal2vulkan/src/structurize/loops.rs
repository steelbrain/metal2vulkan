//! P2: the loops of the reducible working graph, as the later passes read them.
//!
//! [`Loops`] holds the graph's `graph::LoopForest` (every loop is reducible after P1, so each is
//! the natural loop of its header) and what the later passes read beside it: the order they take
//! the loops and each loop's own blocks in, by the graph's reverse postorder, and each loop's exit
//! targets. No block outside a natural loop joins it: a loop-exit tail runs after its loop, as AGX
//! runs it.

use super::cfg::{at, at_mut, to_u32, with_scratch, Charged, Node, StructCfg};
use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::graph::{Cfg, LoopForest};

pub(super) use crate::graph::LoopId;

pub(super) const NONE: u32 = u32::MAX;

/// The working graph's control flow and loop forest, charged to the ledger until
/// [`LoopGraph::release`] or [`Loops::of`].
#[derive(Debug)]
pub struct LoopGraph {
    pub(super) cfg: Cfg<Node>,
    pub(super) forest: LoopForest<Node>,
}

impl LoopGraph {
    /// `sc`'s. On error nothing stays charged to `meter`'s ledger.
    pub(super) fn of(sc: &StructCfg, meter: &mut Meter) -> Result<LoopGraph, Error> {
        let cfg = Cfg::build(sc, meter)?;
        match LoopForest::compute(&cfg, meter) {
            Ok(forest) => Ok(LoopGraph { cfg, forest }),
            Err(e) => {
                meter.release(cfg.ledger_bytes());
                Err(e.into())
            }
        }
    }

    /// Return the ledger bytes it keeps charged.
    pub(super) fn release(self, meter: &mut Meter) {
        meter.release(self.forest.ledger_bytes());
        meter.release(self.cfg.ledger_bytes());
    }
}

/// The loops of the prepared graph: its natural loops.
///
/// Every loop is single-entry: its header dominates its blocks, and every edge into the loop from
/// outside targets the header.
#[derive(Clone, Debug)]
pub struct Loops {
    pub(super) forest: LoopForest<Node>,
    /// The loops in a preorder walk of the forest, siblings by ascending RPO of their headers.
    order: Vec<LoopId>,
    /// Loop -> its place in `order` and one past its last descendant's.
    place: Vec<(u32, u32)>,
    /// The blocks of loops by innermost loop, each loop's in RPO.
    own: Vec<Node>,
    /// Loop -> exit targets in RPO: `exits[exit_start[l]..exit_start[l + 1]]`.
    exit_start: Vec<u32>,
    exits: Vec<Node>,
    ledger_bytes: usize,
}

impl Loops {
    /// P2 over a reducible `sc` and its `graph`, whose charge ends here but for the forest `Loops`
    /// keeps. On error nothing of either stays charged to `meter`'s ledger.
    pub(super) fn of(
        sc: &StructCfg,
        LoopGraph { cfg, forest }: LoopGraph,
        meter: &mut Meter,
    ) -> Result<Loops, Error> {
        let mut kept = Charged::default();
        let mut held = forest.ledger_bytes();
        let built = with_scratch(meter, |meter, scratch| {
            Self::build(sc, &cfg, forest, (&mut kept, scratch), meter)
        });
        held += kept.bytes();
        meter.release(cfg.ledger_bytes());
        match built {
            Ok(mut loops) => {
                loops.ledger_bytes = held;
                Ok(loops)
            }
            Err(e) => {
                meter.release(held);
                Err(e)
            }
        }
    }

    fn build(
        sc: &StructCfg,
        cfg: &Cfg<Node>,
        forest: LoopForest<Node>,
        (kept, scratch): (&mut Charged, &mut Charged),
        meter: &mut Meter,
    ) -> Result<Loops, Error> {
        if !forest.is_reducible_graph() {
            return Err(invariant("P2 requires a reducible graph (run P1 first)"));
        }
        let (m, n) = (forest.len(), cfg.node_count());

        // How many loops each loop is and holds.
        let mut size = scratch.filled(meter, m, 1u32)?;
        for l in forest.innermost_first() {
            meter.tick(1)?;
            if let Some(p) = forest.parent(l) {
                let nested = *at(&size, l.index())?;
                *at_mut(&mut size, p.index())? += nested;
            }
        }
        // A loop's header dominates the headers of the loops nested in it, so in RPO every loop
        // comes after its parent and the siblings placed before it.
        let mut place = kept.filled(meter, m, (0u32, 0u32))?;
        let mut next = scratch.filled(meter, m, 0u32)?;
        let mut top = 0u32;
        for h in cfg.rpo() {
            meter.tick(1)?;
            let Some(l) = forest.loop_of_header(h) else {
                continue;
            };
            let slot = match forest.parent(l) {
                Some(p) => at_mut(&mut next, p.index())?,
                None => &mut top,
            };
            let first = *slot;
            *slot += *at(&size, l.index())?;
            *at_mut(&mut place, l.index())? = (first, *slot);
            *at_mut(&mut next, l.index())? = first + 1;
        }
        let mut order = kept.with_capacity(meter, m)?;
        order.extend(forest.loops());
        order.sort_unstable_by_key(|l| place.get(l.index()).copied());

        let mut own = kept.with_capacity(meter, n)?;
        own.extend(cfg.rpo().filter(|&v| forest.innermost(v).is_some()));
        own.sort_by_key(|&v| forest.innermost(v));

        // Exit targets per loop, in RPO.
        let mut exit_start = kept.with_capacity(meter, m + 1)?;
        exit_start.push(0u32);
        let mut exits: Vec<Node> = Vec::new();
        let mut mark = scratch.filled(meter, n, None)?;
        for l in forest.loops() {
            let first = exits.len();
            for b in forest.blocks(l) {
                for s in sc.block(b)?.term.targets() {
                    meter.tick(1)?;
                    if !forest.contains(l, s) && *at(&mark, s.index())? != Some(l) {
                        *at_mut(&mut mark, s.index())? = Some(l);
                        kept.push(meter, &mut exits, s)?;
                    }
                }
            }
            if let Some(these) = exits.get_mut(first..) {
                these.sort_unstable_by_key(|&s| cfg.rpo_number(s));
            }
            exit_start.push(to_u32(exits.len())?);
        }
        Ok(Loops {
            forest,
            order,
            place,
            own,
            exit_start,
            exits,
            ledger_bytes: 0,
        })
    }

    /// All loops, inner before outer: every loop comes after all of its descendants, and siblings
    /// come by descending RPO of their headers.
    pub(super) fn innermost_first(&self) -> impl Iterator<Item = LoopId> + '_ {
        self.order.iter().rev().copied()
    }

    /// The blocks whose innermost loop is `l` (its header first), in RPO.
    pub(super) fn own_blocks(&self, l: LoopId) -> impl Iterator<Item = Node> + '_ {
        let of = move |b: &Node| self.forest.innermost(*b);
        let from = self.own.partition_point(|b| of(b) < Some(l));
        (self.own.iter().skip(from))
            .take_while(move |b| of(b) == Some(l))
            .copied()
    }

    /// The loops directly nested in `l`, by ascending RPO of their headers.
    pub(super) fn children(&self, l: LoopId) -> impl Iterator<Item = LoopId> + '_ {
        let (at, end) = self.place.get(l.index()).copied().unwrap_or((0, 0));
        self.siblings(at.saturating_add(1), end)
    }

    /// The outermost loops, by ascending RPO of their headers.
    pub(super) fn top_level(&self) -> impl Iterator<Item = LoopId> + '_ {
        self.siblings(0, self.order.len() as u32)
    }

    /// The loop at place `first` and its later siblings, up to place `end`.
    fn siblings(&self, first: u32, end: u32) -> impl Iterator<Item = LoopId> + '_ {
        let mut at = first;
        std::iter::from_fn(move || {
            let l = *self.order.get(at as usize).filter(|_| at < end)?;
            at = self.place.get(l.index())?.1;
            Some(l)
        })
    }

    /// The exit targets of `l` (blocks outside `l` with a predecessor in it), in RPO.
    pub(super) fn exits(&self, l: LoopId) -> impl ExactSizeIterator<Item = Node> + '_ {
        let from = self.exit_start.get(l.index()).copied().unwrap_or(0) as usize;
        let to = self.exit_start.get(l.index() + 1).copied().unwrap_or(0) as usize;
        self.exits.get(from..to).unwrap_or(&[]).iter().copied()
    }

    /// Bytes this structure keeps charged to the ledger it was built under.
    pub(super) fn ledger_bytes(&self) -> usize {
        self.ledger_bytes
    }
}
