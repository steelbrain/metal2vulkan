//! Calls of one function made one call.
//!
//! The inliner copies a function for each of its calls, though the calls may stand in the arms of
//! one switch, of which a thread takes one. Where the entry's inlined body would pass
//! [`WHOLE`](super::share::WHOLE) instructions, calls merge first: each goes to one block, which calls the function
//! with the arguments of the call the thread came from, and a switch on that call's number goes
//! back. The function is then inlined once, and threads that came from different places run its
//! body together.
//!
//! **Calls that exclude each other.** The calls of one innermost loop, or those outside every loop,
//! are taken together. Over the blocks of that loop, without the edges back to its header, a call's
//! *level* is the most calls of the function a path makes before it. No path of one turn makes two
//! calls of one level, since the second would have a higher one, so the calls of a level merge, and
//! no thread runs more of the function than before.
//!
//! **Calls one after another.** What is left is a copy for each level. Where the copies past the
//! first would cost more than [`KEEP`] instructions, the calls of all levels merge into one
//! instead, and a thread goes *round* to it: back from one call, on to the next, and to the same
//! block. That makes a loop of its own, inside the loop the calls are in. Its header chooses where
//! the thread goes on: at the start of the round, or behind one of the calls. The start is at the
//! end of the nearest block every path to the calls passes, so nothing else enters the loop.
//!
//! **Calls in loops.** A round goes through the turns of the loops inside too, where each turn
//! makes one of its calls: a loop whose every way round passes a call passes the round's header
//! there, and is no loop of its own any more. So loops that stand one after another, or in each
//! other, come to one copy together.
//!
//! **What keeps calls apart.** The calls of an irreducible loop stay. A merged call cannot choose
//! among pointers to the thread's own memory, so two that pass different ones stay apart, but for
//! variables the call can be given a copy of ([`own`]). A function in which threads
//! [meet](meets), or that calls such a one, keeps its copies: the threads that answer together are
//! those that made the same call. So does one an intrinsic's immediates come to as parameters
//! ([`super::share::Node::binds`]). Nothing merges under an entry whose functions hand each other an
//! object that holds an address ([`super::share::Node::hands`]).
//!
//! **Where threads meet.** No round leads through a meeting, as threads would come to it in
//! different turns. Over a turn as above, the *epoch* of a place is the most meetings a path makes
//! before it. A path from one place to another of its epoch passes no meeting, since the second
//! would be later. So a round takes calls of one epoch that is its start's too, and does not go
//! through the turns of a loop with a meeting in it: every meeting is then before the round's loop
//! or after it, where the threads are together again. In a kernel where an immediate comes from a
//! value a body makes ([`super::share::Node::made`]) no round is made, as the round could keep
//! that value from being the constant it is.
//!
//! **Which functions.** Those whose copies cost more than the calls, callers first: a function's
//! calls have then all come into the entry's body when they merge, and those of two callers that
//! exclude each other merge too.
//!
//! **Values.** A value made before a call and read after it no longer dominates its reader. It is
//! kept for the reader in a variable, or comes to it through PHIs ([`lost`]), undefined where the
//! thread came from another call. In the merged body every value kept over one of the calls seems
//! needed over all of them, and a driver would find each a register: so values share a variable
//! where the body, as it was, never needed both at once.
//!
//! **What does not fit.** A loop with a way round that makes no call stays, and its calls apart from
//! those outside it: where such loops nest the copies multiply all the same. An entry that comes out
//! larger than [`BODY`] instructions is left as it was, for [`super::share`]. So is one of more than
//! [`TEXT`] times the instructions it has there: a merged body spares the thread that form's walk
//! between its bodies, and what its text adds to a driver's work is worth it up to that.

mod lost;
mod own;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::devirt::declare;
use super::draft::{int, Draft};
use super::inline;
use super::link::Stubs;
use super::recursion::redirect;
use super::rewrite::{filled, hold, invariant, retarget, scoped};
use super::share::{meets, Bounds, Graph as Calls};
use crate::budget::Meter;
use crate::error::Error;
use crate::graph::{Cfg, DomTree, Graph, LoopForest, LoopId, Sccs};
use crate::ir::{AddrSpace, BlockId, Body, Call, Callee, Const, Constant, FastMath, FuncId};
use crate::ir::{Idx, Inst, InstId, InstKind, ModuleParts, Type, TypeId, TypeLayouts, Value};

/// The most instructions an entry whose calls merged may have. Past that too many of its calls stay
/// apart, and it keeps the calls it had.
pub(super) const BODY: u64 = 1 << 15;

/// The most an entry whose calls merged may have of the instructions it has with one body for each
/// function whose copies cost most ([`Calls::shared`]), as a multiple.
const TEXT: u64 = 4;

/// The most instructions the copies a function keeps past its first may cost. Past that the calls
/// one path makes go round to one copy.
pub(super) const KEEP: u64 = 1 << 12;

/// Merge the calls under `entry`, where its inlined body would pass [`WHOLE`](super::share::WHOLE) instructions, and
/// inline the functions they call, where it then comes within [`BODY`] and [`TEXT`].
pub(super) fn merge(
    parts: &mut ModuleParts,
    stubs: &Stubs,
    entry: FuncId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    let Some(calls) = Calls::of(&parts.funcs, (&parts.types, &parts.consts), entry, m, held)?
    else {
        return Ok(());
    };
    let chosen = chosen(&calls, m, held)?;
    if chosen.is_empty() || calls.0.iter().any(|node| node.hands) {
        return Ok(());
    }
    let (_, without) = calls.shared(m, held)?;
    let most = Bounds::now().body.min(without.saturating_mul(TEXT));
    // A call of a chosen function calls its marker, which the inliner leaves.
    let mut marks = BTreeMap::new();
    for &f in &chosen {
        let ty = (parts.funcs.get(f).map(|f| f.ty)).ok_or_else(|| invariant("a function"))?;
        hold(m, held, std::mem::size_of::<(FuncId, FuncId)>() * 2)?;
        marks.insert(f, declare(parts, (b"merged call", ty), m)?);
    }
    let under: Vec<FuncId> = calls.0.iter().map(|node| node.func).collect();
    hold(m, held, under.len() * std::mem::size_of::<Arc<Body>>())?;
    let bodies = under.iter().map(|&f| Ok(Arc::clone(body_of(parts, f)?)));
    let bodies = bodies.collect::<Result<Vec<Arc<Body>>, Error>>()?;
    redirect(parts, stubs, &under, &marks, m)?;
    for &f in &chosen {
        take(parts, f, m)?;
    }
    let mut hidden = false;
    for &f in &under {
        hidden = hidden || hides(f, parts, m)?;
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    *held += layouts.retained_bytes();
    let mut rule = Rule {
        chosen: &chosen,
        marks: &marks,
        alone: BTreeMap::new(),
        rounds: !calls.0.iter().any(|node| node.made),
        own: (!hidden).then_some(&layouts),
    };
    // How large each function is with its own calls merged, callees first.
    for &f in chosen.iter().rev() {
        let own = Arc::clone(body_of(parts, f)?);
        let size = match rule.fold(parts, f, Bounds::now().body, m)? {
            true => body_of(parts, f)?.insts.len() as u64,
            false => Bounds::now().body,
        };
        hold(m, held, std::mem::size_of::<(FuncId, u64)>() * 2)?;
        rule.alone.insert(f, size);
        restore(parts, f, own, m)?;
    }
    take(parts, entry, m)?;
    let fits = rule.fold(parts, entry, most, m)?;
    // The entry has every function it needs in it, so the others keep the bodies they had.
    for (f, body) in under.into_iter().zip(bodies) {
        if !fits || f != entry {
            restore(parts, f, body, m)?;
        }
    }
    Ok(())
}

/// The functions whose calls merge, and what decides how.
struct Rule<'a> {
    /// Callers first.
    chosen: &'a [FuncId],
    /// Per function, what its calls call until they have merged.
    marks: &'a BTreeMap<FuncId, FuncId>,
    /// Per function, the instructions it has with its own calls merged.
    alone: BTreeMap<FuncId, u64>,
    /// Calls that one path makes may go round to one copy (*Where threads meet* above).
    rounds: bool,
    /// The types' layouts, where no function under the entry puts an address of the thread's own
    /// memory in memory, so that a call reaches the variables it is given alone.
    own: Option<&'a TypeLayouts>,
}

impl Rule<'_> {
    /// Merge the calls `root` makes of the functions, and inline the functions into it: whether it
    /// stays within `most` instructions, past which nothing more is merged.
    fn fold(
        &self,
        parts: &mut ModuleParts,
        root: FuncId,
        most: u64,
        m: &mut Meter,
    ) -> Result<bool, Error> {
        for &f in self.chosen {
            let marker = self.marks.get(&f).copied();
            let marker = marker.ok_or_else(|| invariant("a merged function without its marker"))?;
            let one = self.alone.get(&f).copied().unwrap_or(0);
            let mut called = false;
            loop {
                let body = Arc::clone(body_of(parts, root)?);
                let calls = calls_of(&body, marker, m)?;
                called |= calls > 0;
                if calls < 2 {
                    break;
                }
                let mut round = false;
                let new = scoped(m, |m, held| {
                    let mut groups = groups(&body, marker, (false, self.own), parts, m, held)?;
                    let merged: usize = groups.iter().map(|group| group.calls.len() - 1).sum();
                    let more = calls.saturating_sub(merged + 1) as u64;
                    round = self.rounds && more.saturating_mul(one) > Bounds::now().keep;
                    if round {
                        groups = self::groups(&body, marker, (true, self.own), parts, m, held)?;
                    }
                    if groups.is_empty() {
                        return Ok(None);
                    }
                    joined(&body, marker, &groups, parts, m, held).map(Some)
                })?;
                let Some(new) = new else {
                    break;
                };
                drop(body);
                set(parts, root, new, m)?;
                if !round {
                    break;
                }
            }
            if called {
                // No copy is made where they would not all fit.
                let body = body_of(parts, root)?;
                let copies = (calls_of(body, marker, m)? as u64).saturating_mul(one);
                if copies.saturating_add(body.insts.len() as u64) > most {
                    return Ok(false);
                }
                let of = |_: &ModuleParts, call: &Call| {
                    (call.callee == Callee::Direct(marker)).then_some(f)
                };
                retarget(parts, root, of, m)?;
                take(parts, root, m)?;
            }
            if body_of(parts, root)?.insts.len() as u64 > most {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Give `f` back the body it had.
fn restore(
    parts: &mut ModuleParts,
    f: FuncId,
    body: Arc<Body>,
    m: &mut Meter,
) -> Result<(), Error> {
    let f = parts
        .funcs
        .get_mut(f)
        .ok_or_else(|| invariant("a function out of range"))?;
    if let Some(made) = f.body.replace(body) {
        Body::release_shared(made, m);
    }
    Ok(())
}

/// The functions whose calls are to merge, callers first.
fn chosen(calls: &Calls, m: &mut Meter, held: &mut usize) -> Result<Vec<FuncId>, Error> {
    let bounds = Bounds::now();
    let nodes = &calls.0;
    let mut sites = filled(m, held, nodes.len(), 0u64)?;
    let mut meets = filled(m, held, nodes.len(), false)?;
    let mut whole: Vec<u64> = Vec::with_capacity(nodes.len());
    for (n, node) in nodes.iter().enumerate() {
        let (mut size, mut met) = (node.own, node.meets || node.made);
        for &(g, count) in &node.calls {
            m.tick(1)?;
            let of = whole.get(g).copied().unwrap_or(0);
            size = size.saturating_add(count.saturating_mul(of));
            met |= meets.get(g).copied().unwrap_or(false);
            if let Some(sites) = sites.get_mut(g) {
                *sites = sites.saturating_add(count);
            }
        }
        whole.push(size);
        if let Some(slot) = meets.get_mut(n) {
            *slot = met;
        }
    }
    let Some((&all, whole)) = whole.split_last().filter(|(&all, _)| all > bounds.whole) else {
        return Ok(Vec::new());
    };
    debug_assert!(all > bounds.whole);
    hold(m, held, whole.len() * std::mem::size_of::<FuncId>())?;
    Ok((nodes.iter().zip(whole).zip(sites.iter().zip(&meets)))
        .rev()
        .filter(|((node, &whole), (&sites, &meets))| {
            let copied = meets || !node.binds.is_empty();
            !copied
                && sites.saturating_sub(1).saturating_mul(whole) > sites.saturating_mul(bounds.call)
        })
        .map(|((node, _), _)| node.func)
        .collect())
}

/// The body of defined function `f`.
fn body_of(parts: &ModuleParts, f: FuncId) -> Result<&Arc<Body>, Error> {
    (parts.funcs.get(f).and_then(|f| f.body.as_ref()))
        .ok_or_else(|| invariant("a function without its body"))
}

/// Give defined function `f` the body `body`.
fn set(parts: &mut ModuleParts, f: FuncId, body: Body, m: &mut Meter) -> Result<(), Error> {
    (parts.funcs.get_mut(f))
        .ok_or_else(|| invariant("a function out of range"))?
        .set_body(body, m);
    Ok(())
}

/// Inline what `f` calls.
fn take(parts: &mut ModuleParts, f: FuncId, m: &mut Meter) -> Result<(), Error> {
    let named = (&parts.types, &parts.symbols);
    match inline::inline(&parts.funcs, named, &mut parts.consts, f, m)? {
        Some(body) => set(parts, f, body, m),
        None => Ok(()),
    }
}

/// How many calls of `marker` `body` makes.
fn calls_of(body: &Body, marker: FuncId, m: &mut Meter) -> Result<usize, Error> {
    let mut calls = 0;
    for inst in body.insts.values() {
        m.tick(1)?;
        calls += usize::from(call_of(inst, marker).is_some());
    }
    Ok(calls)
}

/// The call of `marker` that `inst` is.
fn call_of(inst: &Inst, marker: FuncId) -> Option<&Call> {
    match &inst.kind {
        InstKind::Call(call) if call.callee == Callee::Direct(marker) => Some(call),
        _ => None,
    }
}

/// The blocks of one loop, or of the whole body, without the edges back to the loop's header.
struct Turn<'a> {
    body: &'a Body,
    inside: &'a [bool],
    header: Option<BlockId>,
}

impl Turn<'_> {
    fn holds(&self, b: BlockId) -> bool {
        self.inside.get(b.index()).copied().unwrap_or(false)
    }
}

impl Graph for Turn<'_> {
    type Node = BlockId;

    fn node_count(&self) -> usize {
        self.body.blocks.len()
    }

    fn entry(&self) -> BlockId {
        self.header.unwrap_or(BlockId::new(0))
    }

    fn successors(&self, node: BlockId) -> impl Iterator<Item = BlockId> + '_ {
        let from = self.holds(node);
        (Body::successors(self.body, node))
            .filter(move |&to| from && self.holds(to) && Some(to) != self.header)
    }
}

/// Calls that become one call.
struct Group {
    calls: Vec<InstId>,
    /// Where the first call of a round is not the same on every path: the block all paths to them
    /// pass, at whose end the round starts.
    head: Option<BlockId>,
}

/// The calls of `marker` in `body` that become one call, for each such call (see the module docs),
/// and none of one call alone: those of one level, or with `round` each loop's of one kind.
fn groups(
    body: &Body,
    marker: FuncId,
    (round, own): (bool, Option<&TypeLayouts>),
    parts: &ModuleParts,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<Group>, Error> {
    let params = params(marker, parts)?;
    let cfg = Cfg::build(body, m)?;
    let forest = LoopForest::compute(&cfg, m)?;
    *held += cfg.ledger_bytes() + forest.ledger_bytes();
    let movable = match own {
        Some(layouts) => own::movable(body, &cfg, (parts, layouts), m, held)?,
        None => BTreeMap::new(),
    };
    // Per loop, its calls.
    let mut by_loop: BTreeMap<Option<LoopId>, Calling> = BTreeMap::new();
    for (block, _) in body.blocks.iter() {
        for (i, inst) in body.block_insts(block) {
            m.tick(1)?;
            if cfg.is_reachable(block) && call_of(inst, marker).is_some() {
                hold(m, held, std::mem::size_of::<(BlockId, Vec<InstId>)>() * 2)?;
                let calling = by_loop.entry(forest.innermost(block)).or_default();
                calling.entry(block).or_default().push(i);
            }
        }
    }
    let mut out = Vec::new();
    let doms = match round {
        true => Some(DomTree::compute(&cfg, m)?),
        false => None,
    };
    *held += doms.as_ref().map_or(0, DomTree::ledger_bytes);
    let mut meetings = Vec::new();
    if let Some(doms) = &doms {
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            if meets(&inst.kind) {
                hold(m, held, std::mem::size_of::<InstId>() * 2)?;
                meetings.push(i);
            }
        }
        let kind = |call: &Call| threads(call, &params, &movable, parts);
        let at = (&cfg, &forest, doms, meetings.as_slice());
        if let Some(group) = across(body, marker, at, &by_loop, kind, m, held)? {
            return Ok(vec![group]);
        }
    }
    for (l, calling) in by_loop {
        if l.is_some_and(|l| !forest.is_reducible(l))
            || calling.values().map(Vec::len).sum::<usize>() < 2
        {
            continue;
        }
        let inside = inside(body, &forest, l, m, held)?;
        let turn = Turn {
            body,
            inside: &inside,
            header: l.map(|l| forest.header(l)),
        };
        // The components come with what they lead to before them.
        let order = Sccs::compute(&turn, m)?;
        *held += order.ledger_bytes();
        let mut level = filled(m, held, body.blocks.len(), 0u32)?;
        let level_of = |level: &[u32], b: BlockId| level.get(b.index()).copied().unwrap_or(0);
        // Per kind of call, its calls by their level.
        type Levels = BTreeMap<u32, Vec<(BlockId, InstId)>>;
        let mut alike: BTreeMap<Vec<Own>, Levels> = BTreeMap::new();
        let components = u32::try_from(order.len()).map_err(|_| invariant("components"))?;
        for c in (0..components).rev() {
            let mut on = (order.members(c).map(|b| level_of(&level, b)).max()).unwrap_or(0);
            for b in order.members(c) {
                m.tick(1)?;
                for &i in calling.get(&b).into_iter().flatten() {
                    let call = body.insts.get(i).and_then(|inst| call_of(inst, marker));
                    let call = call.ok_or_else(|| invariant("a call out of range"))?;
                    let own = threads(call, &params, &movable, parts);
                    hold(m, held, std::mem::size_of_val::<[Own]>(&own) + 128)?;
                    let levels = alike.entry(own).or_default();
                    levels.entry(on).or_default().push((b, i));
                    on += 1;
                }
            }
            for b in order.members(c) {
                for to in turn.successors(b) {
                    m.tick(1)?;
                    if let Some(level) = level.get_mut(to.index()) {
                        *level = on.max(*level);
                    }
                }
            }
        }
        let plain = |calls: &[(BlockId, InstId)]| calls.iter().map(|&(_, i)| i).collect();
        if let Some(doms) = &doms {
            // Two rounds of one loop could start in one block: the next pass takes the other kind.
            let epochs = Epochs::of(&turn, &order, &meetings, m, held)?;
            let mut round = None;
            for levels in alike.values().filter(|levels| levels.len() > 1) {
                // The calls of one level alone need no round.
                let mut at = BTreeMap::new();
                for (&level, calls) in levels {
                    hold(
                        m,
                        held,
                        calls.len() * std::mem::size_of::<(InstId, u32)>() * 2,
                    )?;
                    at.extend(calls.iter().map(|&(_, i)| (i, level)));
                }
                let apart = |calls: &[(BlockId, InstId)]| {
                    let mut levels = calls.iter().map(|(_, i)| at.get(i));
                    let first = levels.next();
                    levels.any(|level| Some(level) != first)
                };
                let calls = levels.values().flatten().copied();
                round = epochs.round(calls, l, (&forest, doms), apart, m, held)?;
                if round.is_some() {
                    break;
                }
            }
            if let Some(round) = round {
                out.push(round);
                continue;
            }
        }
        for calls in alike.values().flat_map(BTreeMap::values) {
            if calls.len() > 1 {
                out.push(Group {
                    calls: plain(calls),
                    head: None,
                });
            }
        }
    }
    Ok(out)
}

/// The blocks of loop `l`, or with none every block.
fn inside(
    body: &Body,
    forest: &LoopForest<BlockId>,
    l: Option<LoopId>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<bool>, Error> {
    let mut inside = filled(m, held, body.blocks.len(), l.is_none())?;
    for b in l.iter().flat_map(|&l| forest.blocks(l)) {
        m.tick(1)?;
        if let Some(slot) = inside.get_mut(b.index()) {
            *slot = true;
        }
    }
    Ok(inside)
}

/// How many of `meetings`, ascending, are in block `b`, those before `end` where it names one.
fn met(body: &Body, meetings: &[InstId], b: BlockId, end: Option<InstId>) -> u32 {
    let before = |i: InstId| meetings.partition_point(|&met| met < i);
    let count = body.blocks.get(b).map_or(0, |block| {
        before(end.unwrap_or(block.end)).saturating_sub(before(block.start))
    });
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// The epochs of one turn's blocks (*Where threads meet*, in the module docs).
struct Epochs<'a> {
    body: &'a Body,
    /// The meetings of the body, ascending.
    meetings: &'a [InstId],
    /// Per block, the most meetings a path of the turn makes before it; none where it is in a loop
    /// of the turn with a meeting in it.
    before: Vec<Option<u32>>,
}

impl<'a> Epochs<'a> {
    /// The epochs of `turn`, whose components `order` lists with what they lead to before them.
    fn of(
        turn: &Turn<'a>,
        order: &Sccs<BlockId>,
        meetings: &'a [InstId],
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Epochs<'a>, Error> {
        let body = turn.body;
        let mut most = filled(m, held, body.blocks.len(), 0u32)?;
        let mut before = filled(m, held, body.blocks.len(), None)?;
        let components = u32::try_from(order.len()).map_err(|_| invariant("components"))?;
        for c in (0..components).rev() {
            let (mut on, mut here) = (0, 0u32);
            for b in order.members(c) {
                m.tick(1)?;
                on = most.get(b.index()).copied().unwrap_or(0).max(on);
                here = here.saturating_add(met(body, meetings, b, None));
            }
            for b in order.members(c) {
                if let Some(before) = before.get_mut(b.index()) {
                    *before = (here == 0 || !order.is_cyclic(c)).then_some(on);
                }
                for to in turn.successors(b) {
                    m.tick(1)?;
                    if let Some(most) = most.get_mut(to.index()) {
                        *most = on.saturating_add(here).max(*most);
                    }
                }
            }
        }
        Ok(Epochs {
            body,
            meetings,
            before,
        })
    }

    /// The epoch of `call` in block `b`, or of the block's end.
    fn at(&self, b: BlockId, call: Option<InstId>) -> Option<u32> {
        let before = self.before.get(b.index()).copied().flatten()?;
        Some(before.saturating_add(met(self.body, self.meetings, b, call)))
    }

    /// The first block of those that dominate `call` in block `b` within the turn, from whose end no
    /// path to it passes a meeting: `b` itself where there is none.
    fn anchor(
        &self,
        (b, epoch): (BlockId, u32),
        (header, doms): (Option<BlockId>, &DomTree<BlockId>),
        m: &mut Meter,
    ) -> Result<BlockId, Error> {
        let (mut first, mut at) = (b, b);
        while Some(at) != header {
            m.tick(1)?;
            let Some(up) = doms.idom(at) else { break };
            if self.at(up, None) != Some(epoch) {
                // One further up is of a lower epoch, or in a loop with a meeting in it.
                break;
            }
            (first, at) = (up, up);
        }
        Ok(first)
    }

    /// A round of those of `calls`, whose innermost loop that holds them all is `l`, that are of one
    /// epoch, their round's start's too: the first such calls, more than one, that `takes` says to
    /// take.
    fn round(
        &self,
        calls: impl Iterator<Item = (BlockId, InstId)>,
        l: Option<LoopId>,
        (forest, doms): (&LoopForest<BlockId>, &DomTree<BlockId>),
        takes: impl Fn(&[(BlockId, InstId)]) -> bool,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<Group>, Error> {
        let header = l.map(|l| forest.header(l));
        type Places = BTreeMap<(u32, Option<BlockId>), Vec<(BlockId, InstId)>>;
        let mut places: Places = BTreeMap::new();
        for (b, i) in calls {
            m.tick(1)?;
            let Some(epoch) = self.at(b, Some(i)) else {
                continue;
            };
            let anchor = match self.meetings.is_empty() {
                true => None,
                false => Some(self.anchor((b, epoch), (header, doms), m)?),
            };
            hold(m, held, std::mem::size_of::<(BlockId, InstId)>() * 2)?;
            places.entry((epoch, anchor)).or_default().push((b, i));
        }
        for ((epoch, _), calls) in places {
            if calls.len() < 2 || !takes(&calls) {
                continue;
            }
            let round = round_of(&calls, l, (forest, doms), m)?;
            if round.head.is_none_or(|b| self.at(b, None) == Some(epoch)) {
                return Ok(Some(round));
            }
        }
        Ok(None)
    }
}

/// Blocks that call, with their calls.
type Calling = BTreeMap<BlockId, Vec<InstId>>;

/// The round of `calls`, whose innermost loop that holds them all is `l`.
fn round_of(
    calls: &[(BlockId, InstId)],
    l: Option<LoopId>,
    (forest, doms): (&LoopForest<BlockId>, &DomTree<BlockId>),
    m: &mut Meter,
) -> Result<Group, Error> {
    let first = calls.first().map(|&(b, _)| b);
    let mut at = first.ok_or_else(|| invariant("a round of no call"))?;
    while forest.innermost(at) != l || !calls.iter().all(|&(b, _)| doms.dominates(at, b)) {
        m.tick(1)?;
        at = (doms.idom(at)).ok_or_else(|| invariant("calls no block dominates"))?;
    }
    Ok(Group {
        calls: calls.iter().map(|&(_, i)| i).collect(),
        head: (!calls.iter().any(|&(b, _)| b == at)).then_some(at),
    })
}

/// A round that goes through the turns of loops inside it, if there is one: calls of one `kind`, of
/// which `by_loop` lists each at its innermost loop.
///
/// A round leads from one of its calls on to the next and to one block, so where each turn of a loop
/// makes one of the calls every cycle of the loop passes the round's header, and nothing is left of
/// the loop. A loop with a turn that makes none stays, and so do its calls, as does one in which
/// threads meet. No other round is made beside it: its loop may be one this takes apart.
fn across(
    body: &Body,
    marker: FuncId,
    (cfg, forest, doms, meetings): (
        &Cfg<BlockId>,
        &LoopForest<BlockId>,
        &DomTree<BlockId>,
        &[InstId],
    ),
    by_loop: &BTreeMap<Option<LoopId>, Calling>,
    kind: impl Fn(&Call) -> Vec<Own>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Group>, Error> {
    let mut kinds: BTreeMap<Vec<Own>, BTreeMap<Option<LoopId>, Calling>> = BTreeMap::new();
    for (&l, calling) in by_loop {
        for (&block, calls) in calling {
            for &i in calls {
                m.tick(1)?;
                let call = body.insts.get(i).and_then(|inst| call_of(inst, marker));
                let kind = kind(call.ok_or_else(|| invariant("a call out of range"))?);
                let bytes = std::mem::size_of_val::<[Own]>(&kind);
                hold(
                    m,
                    held,
                    bytes + std::mem::size_of::<(BlockId, Vec<InstId>)>() * 4,
                )?;
                let calling = kinds.entry(kind).or_default().entry(l).or_default();
                calling.entry(block).or_default().push(i);
            }
        }
    }
    let mut seen = filled(m, held, cfg.node_count(), None)?;
    let whole = |l: Option<LoopId>| l.is_none_or(|l| forest.is_reducible(l));
    for mut places in kinds.into_values() {
        for l in forest.innermost_first() {
            let (at, out) = (Some(l), forest.parent(l));
            let Some(calling) = places.get(&at).filter(|_| whole(at) && whole(out)) else {
                continue;
            };
            if forest.blocks(l).any(|b| met(body, meetings, b, None) > 0) {
                continue;
            }
            if each_turn_calls(body, forest, l, calling, &mut seen, m)? {
                let calling = places.remove(&at).unwrap_or_default();
                places.entry(out).or_default().extend(calling);
            }
        }
        for calling in places.into_values() {
            let holds = |l: LoopId| calling.keys().all(|&b| forest.contains(l, b));
            let mut at = calling.keys().next().and_then(|&b| forest.innermost(b));
            while let Some(l) = at.filter(|&l| !holds(l)) {
                at = forest.parent(l);
            }
            if calling.keys().any(|&b| forest.innermost(b) != at) {
                let calls = calling
                    .iter()
                    .flat_map(|(&b, calls)| calls.iter().map(move |&i| (b, i)));
                let inside = inside(body, forest, at, m, held)?;
                let turn = Turn {
                    body,
                    inside: &inside,
                    header: at.map(|l| forest.header(l)),
                };
                let order = Sccs::compute(&turn, m)?;
                *held += order.ledger_bytes();
                let epochs = Epochs::of(&turn, &order, meetings, m, held)?;
                let inner = |calls: &[(BlockId, InstId)]| {
                    calls.iter().any(|&(b, _)| forest.innermost(b) != at)
                };
                let round = epochs.round(calls, at, (forest, doms), inner, m, held)?;
                if round.is_some() {
                    return Ok(round);
                }
            }
        }
    }
    Ok(None)
}

/// Whether every turn of loop `l` passes a call `calling` lists. `seen` holds per block the last loop
/// this came to it for, so a loop is asked about once.
fn each_turn_calls(
    body: &Body,
    forest: &LoopForest<BlockId>,
    l: LoopId,
    calling: &Calling,
    seen: &mut [Option<LoopId>],
    m: &mut Meter,
) -> Result<bool, Error> {
    let header = forest.header(l);
    let mut open = vec![header];
    while let Some(b) = open.pop() {
        m.tick(1)?;
        if calling.contains_key(&b) {
            continue;
        }
        for to in body.successors(b).filter(|&to| forest.contains(l, to)) {
            if to == header {
                return Ok(false);
            }
            match seen.get_mut(to.index()) {
                Some(seen) if *seen != Some(l) => *seen = Some(l),
                _ => continue,
            }
            open.push(to);
        }
    }
    Ok(true)
}

/// Whether `ty` is a pointer to the thread's own memory.
fn is_thread(ty: TypeId, parts: &ModuleParts) -> bool {
    let space = AddrSpace::Thread;
    parts.types.get(ty) == Some(&Type::Ptr { space })
}

/// Whether `f` puts an address of the thread's own memory in memory.
fn hides(f: FuncId, parts: &ModuleParts, m: &mut Meter) -> Result<bool, Error> {
    let params = params(f, parts)?;
    let body = body_of(parts, f)?;
    for inst in body.insts.values() {
        m.tick(1)?;
        if let InstKind::Store { val, .. } = &inst.kind {
            let ty = match *val {
                Value::Inst(i) => body.insts.get(i).map(|inst| inst.ty),
                Value::Arg(n) => params.get(n.index()).copied(),
                Value::Const(_) => None,
            };
            if ty.is_some_and(|ty| is_thread(ty, parts)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The parameter types of declared function `f`.
fn params(f: FuncId, parts: &ModuleParts) -> Result<Vec<TypeId>, Error> {
    match (parts.funcs.get(f)).and_then(|f| parts.types.get(f.ty)) {
        Some(Type::Function { params, .. }) => Ok(params.to_vec()),
        _ => Err(invariant("a function without a function type")),
    }
}

/// A pointer to the thread's own memory that a call passes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Own {
    /// This one: a merged call cannot choose among such.
    Same(Value),
    /// The address of a variable of this type, which can be copied ([`own`]).
    Copied(TypeId),
}

/// The arguments of `call` that point to the thread's own memory.
fn threads(
    call: &Call,
    params: &[TypeId],
    movable: &BTreeMap<InstId, TypeId>,
    parts: &ModuleParts,
) -> Vec<Own> {
    (call.args.iter().zip(params))
        .filter(|&(_, &ty)| is_thread(ty, parts))
        .map(|(&arg, _)| match arg {
            Value::Inst(i) => movable
                .get(&i)
                .map_or(Own::Same(arg), |&ty| Own::Copied(ty)),
            _ => Own::Same(arg),
        })
        .collect()
}

/// `body` with the calls of `marker` each of `groups` lists made one call.
fn joined(
    body: &Body,
    marker: FuncId,
    groups: &[Group],
    parts: &mut ModuleParts,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Body, Error> {
    let params = params(marker, parts)?;
    let void = parts.types.intern(Type::Void, m)?;
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let bytes: usize = body.insts.values().map(|i| i.kind.heap_bytes()).sum();
    hold(
        m,
        held,
        bytes + body.insts.len() * std::mem::size_of::<Inst>(),
    )?;
    let mut d = Draft {
        insts: body.insts.values().cloned().collect(),
        blocks: Vec::new(),
        names: Vec::new(),
    };
    // The block each old block starts and ends as, and what each merged call's block goes on as.
    let mut first = filled(m, held, body.blocks.len(), BlockId::new(0))?;
    let mut last = filled(m, held, body.blocks.len(), BlockId::new(0))?;
    let merged: BTreeSet<InstId> = groups
        .iter()
        .flat_map(|group| group.calls.iter().copied())
        .collect();
    hold(m, held, merged.len() * std::mem::size_of::<[InstId; 8]>())?;
    let mut around: BTreeMap<InstId, (BlockId, BlockId)> = BTreeMap::new();
    for (b, block) in body.blocks.iter() {
        let mut at = d.block(m, held)?;
        if let Some(name) = d.names.get_mut(at.index()) {
            *name = block.name;
        }
        if let Some(slot) = first.get_mut(b.index()) {
            *slot = at;
        }
        for (i, _) in body.block_insts(b) {
            m.tick(1)?;
            if merged.contains(&i) {
                let after = d.block(m, held)?;
                around.insert(i, (at, after));
                at = after;
            } else {
                d.place(at, i.raw(), m, held)?;
            }
        }
        if let Some(slot) = last.get_mut(b.index()) {
            *slot = at;
        }
    }
    // Where a round starts, the block ends, and a new one ends as it did.
    let mut heads: BTreeMap<BlockId, (BlockId, BlockId)> = BTreeMap::new();
    for b in groups.iter().filter_map(|group| group.head) {
        let rest = d.block(m, held)?;
        let slot = last.get_mut(b.index());
        let slot = slot.ok_or_else(|| invariant("a round out of range"))?;
        let end = d.blocks.get_mut(slot.index()).and_then(Vec::pop);
        let end = end.ok_or_else(|| invariant("a block without an end"))?;
        d.place(rest, end, m, held)?;
        heads.insert(b, (*slot, rest));
        *slot = rest;
    }
    let of = |map: &[BlockId], b: BlockId| {
        (map.get(b.index()).copied()).ok_or_else(|| invariant("a branch out of range"))
    };
    for inst in &mut d.insts {
        if let InstKind::Phi { incoming, .. } = &mut inst.kind {
            for (_, b) in incoming.iter_mut() {
                *b = of(&last, *b)?;
            }
        }
        inst.kind.try_map_successors(|b| of(&first, b))?;
    }
    let mut replace: BTreeMap<u32, Value> = BTreeMap::new();
    // Where a thread went on from the block that now goes to a merged call.
    let mut onward: BTreeMap<u32, u32> = BTreeMap::new();
    for Group { calls, head } in groups {
        let mut from = Vec::with_capacity(calls.len());
        let mut after = Vec::with_capacity(calls.len());
        let mut made: Vec<(&Inst, &Call)> = Vec::with_capacity(calls.len());
        for i in calls {
            let inst = body.insts.get(*i).ok_or_else(|| invariant("a call"))?;
            made.push((
                inst,
                call_of(inst, marker).ok_or_else(|| invariant("a call"))?,
            ));
            let &(before, then) = around.get(i).ok_or_else(|| invariant("a call"))?;
            from.push(before);
            after.push(then);
        }
        let &(&Inst { ty, .. }, one) = made.first().ok_or_else(|| invariant("no call"))?;
        let mut call = Call::plain(Callee::Direct(marker), one.args.clone());
        let at = d.block(m, held)?;
        // Per call, what gives its caller's variables back.
        let mut back: Vec<Vec<u32>> = calls.iter().map(|_| Vec::new()).collect();
        let phi = |values: Vec<Value>| InstKind::Phi {
            incoming: values.into_iter().zip(from.iter().copied()).collect(),
            fmf: FastMath::NONE,
        };
        for (n, (arg, &ty)) in call.args.iter_mut().zip(&params).enumerate() {
            m.tick(1)?;
            let given = |&(_, call): &(&Inst, &Call)| call.args.get(n).copied();
            let values: Option<Vec<Value>> = made.iter().map(given).collect();
            let values = values.ok_or_else(|| invariant("a call without an argument"))?;
            if values.iter().all(|v| v == arg) {
                continue;
            }
            if !is_thread(ty, parts) {
                *arg = d.push(at, ty, phi(values), m, held)?;
                continue;
            }
            let variable = match *arg {
                Value::Inst(i) => body.insts.get(i).map(|inst| inst.kind.clone()),
                _ => None,
            };
            let Some(InstKind::Alloca { ty: of, .. }) = variable else {
                return Err(invariant("a merged call of unlike pointers"));
            };
            let one = int(parts, i32t, 1, m)?;
            *arg = d.push(at, ty, InstKind::alloca(of, one, None), m, held)?;
            for ((&theirs, &before), back) in values.iter().zip(&from).zip(&mut back) {
                for copy in own::copied(&mut d, of, (theirs, *arg), parts, m, held)? {
                    d.place(before, copy, m, held)?;
                }
                back.extend(own::copied(&mut d, of, (*arg, theirs), parts, m, held)?);
            }
        }
        let head = head.and_then(|b| heads.get(&b).copied());
        let numbers = (u64::from(head.is_some())..)
            .take(calls.len())
            .map(|n| int(parts, i32t, n, m));
        let numbers = numbers.collect::<Result<Vec<Value>, Error>>()?;
        let number = d.push(at, i32t, phi(numbers), m, held)?;
        let mut result = d.push(at, ty, InstKind::Call(Box::new(call)), m, held)?;
        for &before in &from {
            let to = InstKind::Br {
                dest: at,
                hints: None,
            };
            d.push(before, void, to, m, held)?;
        }
        let ways = match head {
            None => d.choose(parts, (at, number, None), &after, m, held)?,
            Some((before, rest)) => {
                onward.insert(before.raw(), rest.raw());
                let round = d.block(m, held)?;
                for from in [before, at] {
                    let (dest, hints) = (round, None);
                    d.push(from, void, InstKind::Br { dest, hints }, m, held)?;
                }
                let start = int(parts, i32t, 0, m)?;
                let none = Constant {
                    ty,
                    value: Const::Undef,
                };
                let none = match ty == void {
                    true => None,
                    false => Some(parts.consts.intern(none, m)?),
                };
                let mut comes = |ty, start, then| {
                    let kind = InstKind::Phi {
                        incoming: Box::new([(start, before), (then, at)]),
                        fmf: FastMath::NONE,
                    };
                    d.push(round, ty, kind, m, held)
                };
                let to = comes(i32t, start, number)?;
                if let Some(none) = none {
                    result = comes(ty, Value::Const(none), result)?;
                }
                let ways: Vec<BlockId> =
                    std::iter::once(rest).chain(after.iter().copied()).collect();
                let mut ways = d.choose(parts, (round, to, None), &ways, m, held)?;
                ways.remove(0);
                ways
            }
        };
        let places = from.iter().zip(&after).zip(ways);
        for ((i, ((from, then), way)), mut back) in calls.iter().zip(places).zip(back) {
            onward.insert(from.raw(), then.raw());
            // Each call's result is a value of its own, as another may be made before its last reader.
            let mut given = result;
            if ty != void {
                let incoming = Box::new([(result, way)]);
                let fmf = FastMath::NONE;
                let own = d.make(ty, InstKind::Phi { incoming, fmf }, m, held)?;
                back.insert(0, own);
                given = Value::Inst(InstId::new(own));
            }
            hold(m, held, std::mem::size_of::<(u32, Value)>() * 2)?;
            replace.insert(i.raw(), given);
            let block = d.blocks.get_mut(then.index());
            block
                .ok_or_else(|| invariant("a call's rest"))?
                .splice(0..0, back);
        }
    }
    for inst in &mut d.insts {
        m.tick(1)?;
        inst.kind.for_each_value_mut(|v| {
            if let Value::Inst(i) = v {
                *v = replace.get(&i.raw()).copied().unwrap_or(*v);
            }
        });
    }
    lost::repair(&mut d, (body, &onward), parts, m, held)?;
    d.laid_out(&BTreeMap::new(), m, held)
}
