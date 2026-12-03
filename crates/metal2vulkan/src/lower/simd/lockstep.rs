//! Lockstep pairs (device memory too): the threadgroup-memory and device-memory accesses a kernel
//! leaves to the lockstep of Apple's simdgroups.
//!
//! **What it does.** It orders nothing: documented Metal orders the threads of a simdgroup only
//! through barriers and atomics, and calls their conflicting accesses between barriers a data race
//! (docs/API.md, accepted differences). It finds the pairs ([`find`]), and a kernel holding one
//! records `PrecisionNote::SimdgroupAccessOrder` (`Lockstep::unordered`).
//!
//! **What Metal guarantees.** The Metal Shading Language specification (4.1, §4.4.1, §5.2.3.6,
//! §6.10) defines a simdgroup as threads that execute concurrently, and orders threadgroup
//! memory between threads only through `threadgroup_barrier` and `simdgroup_barrier` with
//! `mem_threadgroup` (or atomics). It never states that the threads of a simdgroup execute in
//! lockstep, and two threads' conflicting non-atomic accesses between barriers are a data race
//! it does not define.
//!
//! **What Apple GPUs do.** Measured on Apple GPUs, a simdgroup's 32 threads execute in lockstep: an
//! instruction completes for every active thread before the next starts. So two conflicting
//! threadgroup accesses of different threads of one simdgroup between two barriers run in program
//! order there, and kernels rely on it (a lane reads a slot another lane of its simdgroup wrote one
//! instruction earlier). Vulkan gives no such order, not even within a subgroup: lavapipe runs a
//! workgroup in short chunks of invocations, each up to the next barrier, and returns other bytes
//! from the same SPIR-V.
//!
//! **Detection.** Within a barrier interval (the stretch between two barriers that order
//! threadgroup memory), a pair of accesses `a` then `b` conflicts when `b` is reachable from `a`
//! on a barrier-free path, one of them writes, and the IR does not prove that two different
//! threads of one simdgroup touch disjoint bytes (`facts`):
//!
//! - different objects (root sets), or byte ranges of one object that the bounds of every index
//!   keep apart (spans: constants, and values bounded by a threadgroup's 1024 threads, a
//!   simdgroup's 32, masks and shifts, a loop counter's exit test, or an unsigned test of a
//!   branch that dominates the access, `if (t < 4)`);
//! - disjoint constant ranges off one anchor (the address up to its last non-constant step,
//!   with a constant that step's index adds folded into the offset where it cannot wrap) that is
//!   either the same for both threads or differs between them by an amount whose bounds keep the
//!   ranges apart, or by a multiple of a power of two `g` plus at most `l` either way (a lattice:
//!   the anchor's GEPs down to a uniform base add terms whose low zero bits reach `g`, which
//!   divides the index width's range so a wrap keeps the multiple, and terms whose ranges span
//!   `l` bytes in all; a tile's `4 (t & 31) + 32 (t & -32)` is `l = 124`, `g = 1024`) that no
//!   multiple of `g` puts the ranges together by;
//! - disjoint ranges into one array row: when the last non-constant index steps through an
//!   array whose earlier steps are all multiples of its size, and its bounds keep the offset
//!   inside the array, two addresses meet only where their offsets into it do, whatever the
//!   earlier indices are (so they need not be uniform, nor settled across iterations);
//! - two extended indices of one GEP shape where one is a sum `u + t` that does not wrap, `u`
//!   uniform in the simdgroup, and the other runs only under a branch that tested it below `u`
//!   (a tree reduction's `if (t < h) a[t] += a[t + h]`), unsigned for zero-extended indices and
//!   signed, with `t` not negative, for sign-extended ones. The test and the index compare
//!   through the extensions of that order, so a guard on `t` widened once meets an index
//!   widened from `t` straight to its own width (a `ushort` `t` tested as a `uint`); an
//!   extension of the other kind does not, its value differing in that order;
//! - one base in every thread of the simdgroup plus an offset computed from the thread's place
//!   and constants alone (its index in the threadgroup or the simdgroup, or, where each simdgroup
//!   lies within one row, the `x` of its position), whose bytes meet at no two lanes of any
//!   simdgroup: both offsets evaluated at each of a threadgroup's 1024 places, a simdgroup being
//!   the 32 from a multiple of 32 (`facts::Lanes`). It is exact for strides of any size, where
//!   the lattice above needs powers of two (`4 (t >> 3) + 144 (t & 7)` against the same plus 64
//!   bytes takes none, `12 t` against `12 t + 36` keeps its barrier: lanes 3 apart meet).
//!
//! An anchor or row index differs between threads when it depends on the thread through
//! `thread_index_in_simdgroup` or `thread_index_in_threadgroup` and exact additions, scalings,
//! extensions, truncations, and masks to a power of two, with the bounds a threadgroup's 1024
//! threads and a simdgroup's 32 put on the values (two threads of one simdgroup are 1 to 31
//! apart), or through a loop counter that starts there and steps by more than the starts differ
//! (every value is the start plus a multiple of the step, so two threads' values differ at
//! whatever iterations); a counter whose back edge is never taken is its start. A cell
//! `s + p * n` differs between threads by 1 or more wherever their `p`s do, at whatever
//! iterations (`out[(y * w + x) * n + s]` over `s < n`): `s` a loop counter below `n` (it starts
//! below `n`, as the bounds or a branch before the loop show, and the exit test lets a next value
//! through only below `n`, or stepping by one, unequal to it), `n` one value in every thread of
//! the simdgroup (uniform, or a texture's size query, a sample count being at most 64) and `p` an
//! index as above; settled across iterations where `p * n` is. A component of
//! `thread_position_in_grid` or `thread_position_in_threadgroup` does not differ between every two
//! threads (two threads of a simdgroup share its `x` in a threadgroup narrower than 32), but it is
//! the simdgroup's threadgroup origin plus a position below 1024: two threads' are equal or 1 to
//! 1023 apart, so through the same steps it clears a pair whose bytes are apart both at one anchor
//! and at anchors that far apart (`out[12 * gid + k]` against `out[12 * gid + j]`, `j != k`), but
//! never by itself makes one thread at most run an access. Two commutative
//! updates of one class whose
//! results are unused never conflict, and neither do two stores of one value every thread of the
//! simdgroup stores alike (to locations equal or apart by their alignment), nor such a store at
//! one address for the whole simdgroup and a read that follows it in every thread (the read
//! finds that value whichever thread's store landed last), nor a plain store and itself in a later
//! iteration at an address each thread keeps through the loops holding it, in a block every thread
//! of the simdgroup runs as often (in every order the last store to a location is one thread's
//! last there, as under lockstep; a read between is a pair of its own), nor two accesses one thread
//! of a simdgroup at most runs: both run only where one value that differs between any two threads
//! of the simdgroup, as an index above may, equals one value they share (`if (tid == 0)`), both
//! computed outside every loop holding the pair. Any other pair may conflict, which is the sound
//! side: the cost of a false conflict is a barrier. Pairs on a path through a loop's back edge are
//! conflicts across iterations, and only values computed outside every loop holding the pair clear
//! them (for a stepping counter, its start). Two threads executing the same instruction are left
//! alone: lockstep orders instructions, not the threads of one.
//!
//! **The search.** Each conflicting pair is answered with the place one barrier would order it
//! at, on every barrier-free path from `a` to `b`: right after `a`, right before `b`, at the start
//! of a block `Z` every such path crosses (a post-dominator of `a`'s block that dominates `b`'s but
//! not `a`'s), or, for a pair across iterations, in the header of a loop holding both that no
//! barrier-free path from `a` to `b` avoids. A place uniform across the threadgroup
//! (`uniform::Uniformity::under_barriers`, which takes Metal's barrier contract) answers it with a
//! threadgroup barrier, else one uniform within each simdgroup with a simdgroup barrier, else a
//! simdgroup barrier right before `b`. [`search`] tries no pair a place it found already answers,
//! and the kernel's first pair ends the search: no barrier is inserted.
//!
//! **Device memory**. The same holds for a kernel's buffers: a lane may read a device word another
//! lane of its simdgroup stored one instruction earlier, and Apple's lockstep orders the pair where
//! Vulkan orders nothing (NVIDIA's independent thread scheduling and its compiler's reordering of
//! accesses it proves apart within one thread included). The analysis runs a second pass over
//! device memory ([`facts::Space::Device`]): its objects are the buffer parameters, device globals,
//! and the buffer a pointer loaded from buffer memory names (two loads of one argument-buffer
//! member name one; a pointer loaded from thread, threadgroup or payload memory is a copy and names
//! no object of its own, so it meets every object), and its intervals end at the barriers that
//! order device or threadgroup memory. Two bindings of one buffer, or a binding and a pointer
//! loaded from buffer memory into it, are taken as distinct objects: a pair that meets only through
//! such an overlap is not found. `constant` memory is never written; texture memory
//! (`mem_texture`) is not searched.
//!
//! **Residue.** Lockstep also fixes which thread's store wins when threads of one simdgroup
//! store to one location in one instruction, and the order in which a simdgroup runs the arms of
//! a branch its threads diverge on; neither is visible in the IR, and Metal defines neither.
//!
//! The analysis is metered: work per instruction, per block reached, and per pair, the lane checks
//! sixteen steps to a unit (their steps are that much cheaper), and its tables are charged while
//! they live. The pair search ([`search`]) does not try a pair whose barrier is
//! already wanted, and stops walking where every pair beyond has its barrier, so a long
//! barrier-free body whose pairs conflict costs about linear work in its blocks.

mod facts;
mod search;

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

use crate::air::abi::Stage as AbiStage;
use crate::air::ir::{BlockId, Idx, TypeLayouts};
use crate::air::{Entry, Lockstep};
use crate::budget::{tree_bytes, Meter};
use crate::error::Error;
use crate::graph::{LoopForest, PostDomTree};

use super::uniform::{Among, Uniformity};
use facts::{Access, Accesses, Addr, AddrFacts, Row, Space, Spread, LANE_STEPS_PER_UNIT};
use search::Search;

/// The barrier one position of a block needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Order {
    /// `threadgroup_barrier(mem_threadgroup)`.
    Threadgroup,
    /// `simdgroup_barrier(mem_threadgroup)`, exact where it stands.
    Simdgroup,
    /// `simdgroup_barrier(mem_threadgroup)`, exact on emulated simdgroups only.
    Emulated,
}

/// The positions of one block where a barrier orders a pair: before the instruction at index
/// `lo..=hi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Want {
    block: u32,
    order: Order,
    hi: u32,
    lo: u32,
}

/// The ways a block reaches another on barrier-free paths.
mod via {
    /// A path that crosses no retreating edge.
    pub const SAME: u8 = 1;
    /// A path that crosses a retreating edge (a later iteration of a loop).
    pub const CROSS: u8 = 2;
}

/// The facts the placement reads.
struct Shape<'a> {
    e: &'a Entry,
    acc: &'a Accesses,
    /// Uniformity among the threads of a workgroup, and of a simdgroup.
    u: &'a Uniformity,
    us: &'a Uniformity,
    pdom: &'a PostDomTree<BlockId>,
    loops: &'a LoopForest<BlockId>,
    /// The lane steps `facts::Lanes::apart` took since the search last charged them.
    lanes_work: Cell<u64>,
}

impl Shape<'_> {
    /// The whole work units of the lane steps counted since the last charge
    /// ([`LANE_STEPS_PER_UNIT`] each), leaving the rest for the next.
    fn lane_units(&self) -> u32 {
        let steps = self.lanes_work.get();
        self.lanes_work.set(steps % LANE_STEPS_PER_UNIT);
        u32::try_from(steps / LANE_STEPS_PER_UNIT).unwrap_or(u32::MAX)
    }

    /// Every thread of a simdgroup executes block `b` together.
    fn sg(&self, b: BlockId) -> bool {
        self.wg(b) || self.us.is_uniform(b)
    }

    /// Every thread of the threadgroup executes block `b` together.
    fn wg(&self, b: BlockId) -> bool {
        self.u.is_uniform(b)
    }

    fn first(&self, b: BlockId) -> u32 {
        self.acc.first.get(b.index()).copied().unwrap_or(0)
    }

    fn term(&self, b: BlockId) -> u32 {
        self.acc.term.get(b.index()).copied().unwrap_or(0)
    }

    /// The interval of the pair `a` then `b`, with `b` reached as `flags` say, and whether it
    /// was reached inside `a`'s block (`inb`): after `a`, and before `b` when `b` follows in the
    /// block.
    fn after(&self, a: &Access, b: &Access, inb: bool) -> (u32, u32) {
        let hi = if inb { b.pos } else { self.term(a.block) };
        (a.pos.saturating_add(1), hi)
    }

    /// The interval before `b`.
    fn before(&self, a: &Access, b: &Access, inb: bool) -> (u32, u32) {
        let lo = if inb {
            a.pos.saturating_add(1)
        } else {
            self.first(b.block)
        };
        (lo, b.pos)
    }

    /// Where a barrier orders the conflicting pair `a` then `b`.
    fn place(
        &self,
        (a, b): (&Access, &Access),
        inb: bool,
        avoid: &mut Avoid,
        m: &mut Meter,
    ) -> Result<Want, Error> {
        let (x, y) = (a.block, b.block);
        let want = |block: BlockId, order, (lo, hi): (u32, u32)| Want {
            block: block.raw(),
            order,
            hi,
            lo,
        };
        if self.wg(x) {
            return Ok(want(x, Order::Threadgroup, self.after(a, b, inb)));
        }
        if self.wg(y) {
            return Ok(want(y, Order::Threadgroup, self.before(a, b, inb)));
        }
        // A block every path from `a` to `b` crosses: it post-dominates `a`'s block, dominates
        // `b`'s, and does not dominate `a`'s (so a path reaching `a` without it must take it to
        // reach `b`).
        let mut z = self.pdom.ipdom(x);
        let mut steps = 0u32;
        let mut simd_z = None;
        while let Some(zb) = z {
            m.tick(1)?;
            steps += 1;
            if zb == y || steps > 64 {
                break;
            }
            if self.e.dom.dominates(zb, y) && !self.e.dom.dominates(zb, x) {
                if self.wg(zb) {
                    let at = (self.first(zb), self.term(zb));
                    return Ok(want(zb, Order::Threadgroup, at));
                }
                if self.sg(zb) && simd_z.is_none() {
                    simd_z = Some(zb);
                }
            }
            z = self.pdom.ipdom(zb);
        }
        // The same positions where every thread of the simdgroup runs the barrier together.
        if self.sg(x) {
            return Ok(want(x, Order::Simdgroup, self.after(a, b, inb)));
        }
        if self.sg(y) {
            return Ok(want(y, Order::Simdgroup, self.before(a, b, inb)));
        }
        if let Some(zb) = simd_z {
            let at = (self.first(zb), self.term(zb));
            return Ok(want(zb, Order::Simdgroup, at));
        }
        // Across a back edge: the header of a loop holding both that every barrier-free path
        // from `a` to `b` enters (a later iteration starts there).
        if !inb {
            let mut l = self.loops.innermost(x);
            while let Some(lp) = l {
                m.tick(1)?;
                l = self.loops.parent(lp);
                let h = self.loops.header(lp);
                if h == x || h == y || !self.loops.contains(lp, y) || !(self.wg(h) || self.sg(h)) {
                    continue;
                }
                if !avoid.reaches(self, (x, h), y, m)? {
                    let order = if self.wg(h) {
                        Order::Threadgroup
                    } else {
                        Order::Simdgroup
                    };
                    return Ok(want(h, order, (self.first(h), self.term(h))));
                }
            }
        }
        Ok(want(y, Order::Emulated, self.before(a, b, inb)))
    }
}

impl Shape<'_> {
    /// Whether `a` then `b` may touch one byte from two threads of one simdgroup in an order
    /// that matters, `b` reached across a back edge when `cross`.
    fn conflict(&self, (a, fa): (&Access, &Addr), (b, fb): (&Access, &Addr), cross: bool) -> bool {
        if !(a.write || b.write) {
            return false;
        }
        if a.update.is_some() && a.update == b.update && a.size == b.size {
            return false;
        }
        if let (Some(ra), Some(rb)) = (&fa.roots, &fb.roots) {
            if !ra.iter().any(|r| rb.contains(r)) {
                return false;
            }
        }
        if let (Some(pa), Some(pb), Some(sa), Some(sb)) = (fa.span, fb.span, a.size, b.size) {
            // Every byte one may touch lies before every byte the other may.
            let before = |hi: i64, s: u64, lo: i64| {
                i64::try_from(s)
                    .ok()
                    .and_then(|s| hi.checked_add(s))
                    .is_some_and(|end| end <= lo)
            };
            if pa.root == pb.root && (before(pa.hi, sa, pb.lo) || before(pb.hi, sb, pa.lo)) {
                return false;
            }
        }
        // Across iterations a value must be one value in both: computed outside every loop
        // holding either access.
        let invariant = |h: BlockId| {
            [a.block, b.block].iter().all(|&blk| {
                let mut l = self.loops.innermost(blk);
                while let Some(lp) = l {
                    if self.loops.contains(lp, h) {
                        return false;
                    }
                    l = self.loops.parent(lp);
                }
                true
            })
        };
        let settled = |homes: &[BlockId]| !cross || homes.iter().all(|&h| invariant(h));
        // One plain store against itself in a later iteration, at an address that keeps one value
        // in each thread through the loops holding it, in a block every thread of the simdgroup
        // runs as often: whatever order the threads' iterations take, the last store to a location
        // is one thread's last there, as under lockstep (which thread's is lockstep's residue of
        // one instruction), and a read of it between is a pair of its own.
        if cross
            && a.at == b.at
            && a.stored.is_some()
            && !a.read
            && self.sg(a.block)
            && fa
                .leaves
                .as_ref()
                .is_some_and(|l| l.iter().all(|&h| invariant(h)))
        {
            return false;
        }
        // One thread of a simdgroup at most runs either access: each runs only where one value
        // that differs between the simdgroup's threads equals one value they share, both
        // computed outside every loop holding the pair, so each thread holds one value of each
        // through every dynamic instance of the pair, across iterations too.
        if fa
            .lone
            .iter()
            .any(|l| fb.lone.contains(l) && l.homes.iter().flatten().all(|&h| invariant(h)))
        {
            return false;
        }
        if let (Some(xa), Some(xb), Some(sa), Some(sb)) = (fa.anchor, fb.anchor, a.size, b.size) {
            if xa.id == xb.id
                && apart((xa.spread, xb.spread), (xa.off, sa), (xb.off, sb))
                && settled(&fa.homes)
                && settled(&fb.homes)
            {
                return false;
            }
            // One group, one core at least a uniform `u` (a sum with it that does not wrap)
            // and the other below `u` where its access runs, both in the order the cores'
            // extension gives them: the first core exceeds the second in every pair of
            // threads, by at least one step of `stride` bytes.
            if let (Some(ga), Some(gb)) = (xa.group, xb.group) {
                let above = |fh: &Addr, kl, fl: &Addr| {
                    fh.sum.iter().any(|&(u, home)| {
                        self.us.is_uniform_value(self.e, u)
                            && fl.below.contains(&(kl, u, ga.signed))
                            && (!cross || home.is_none_or(invariant))
                    })
                };
                let past = |o1: i64, o2: i64, s2: u64| {
                    i128::from(o1) + i128::from(ga.stride) >= i128::from(o2) + i128::from(s2)
                };
                if ga.id == gb.id
                    && ga.signed == gb.signed
                    && settled(&fa.group_homes)
                    && settled(&fb.group_homes)
                    && ((above(fa, gb.core, fb) && past(xa.off, xb.off, sb))
                        || (above(fb, ga.core, fa) && past(xb.off, xa.off, sa)))
                {
                    return false;
                }
            }
        }
        if let (Some(ra), Some(rb), Some(sa), Some(sb)) = (&fa.row, &fb.row, a.size, b.size) {
            // Offsets that stay inside the array: differing multiples of its size put the
            // bytes in different arrays, so only the offsets into it can meet.
            let inside = |r: &Row, s: u64| {
                r.lo >= 0 && i128::from(r.hi) + i128::from(s) <= i128::from(r.size)
            };
            if ra.id == rb.id
                && inside(ra, sa)
                && inside(rb, sb)
                && apart((ra.spread, rb.spread), (ra.off, sa), (rb.off, sb))
                && settled(&ra.homes)
                && settled(&rb.homes)
            {
                return false;
            }
        }
        // Each lane of every simdgroup at its address: from one base, no two lanes' bytes meet.
        if let (Some(la), Some(lb), Some(sa), Some(sb)) = (&fa.lanes, &fb.lanes, a.size, b.size) {
            let settled_base = |h: Option<BlockId>| !cross || h.is_none_or(invariant);
            let mut work = 0;
            let apart = la.apart(sa, lb, sb, &mut work);
            self.lanes_work
                .set(self.lanes_work.get().saturating_add(work));
            if settled_base(la.base_home) && settled_base(lb.base_home) && apart {
                return false;
            }
        }
        !self.one_value((a, fa), b, cross, &invariant)
    }

    /// Whether the order of `a` then `b` cannot change what memory holds or what `b` reads,
    /// because `a` stores a value every thread of the simdgroup stores alike (uniform among
    /// them, and across a back edge computed outside the loops holding the pair):
    ///
    /// - `b` stores the same value with the same power-of-two size, both at addresses aligned
    ///   to it, so their bytes are one location or apart;
    /// - or `a` stores it at one address for the whole simdgroup (and across a back edge, on
    ///   every iteration), and `b` reads after `a` in every thread that reaches it (`a`
    ///   dominates `b`): the bytes `b` reads there hold the value whichever thread's store
    ///   landed last, its own included.
    fn one_value(
        &self,
        (a, fa): (&Access, &Addr),
        b: &Access,
        cross: bool,
        invariant: &dyn Fn(BlockId) -> bool,
    ) -> bool {
        let Some((va, align_a)) = a.stored else {
            return false;
        };
        if !self.us.is_uniform_value(self.e, va)
            || (cross && fa.stored_home.is_some_and(|h| !invariant(h)))
        {
            return false;
        }
        if let Some((vb, align_b)) = b.stored {
            return a
                .size
                .filter(|&s| s.is_power_of_two() && b.size == Some(s))
                .is_some_and(|s| va == vb && align_a >= s && align_b >= s);
        }
        if b.write || b.ptr.is_none() {
            return false;
        }
        let one_address = fa.span.is_some_and(|p| p.lo == p.hi)
            || (fa.anchor.is_some_and(|x| x.spread == Some(Spread::Same))
                && (!cross || fa.homes.iter().all(|&h| invariant(h))));
        let first = if a.block == b.block {
            a.pos < b.pos
        } else {
            self.e.dom.strictly_dominates(a.block, b.block)
        };
        one_address && first
    }
}

/// Whether the bytes `[ca, ca + sa)` and `[cb, cb + sb)` from two threads' anchors are
/// disjoint for every difference `d` between the anchors their spreads allow: when
/// `d >= ca + sa - cb` or `d <= ca - cb - sb`.
fn apart(
    (xa, xb): (Option<Spread>, Option<Spread>),
    (ca, sa): (i64, u64),
    (cb, sb): (i64, u64),
) -> bool {
    let (ca, cb) = (i128::from(ca), i128::from(cb));
    let (sa, sb) = (i128::from(sa), i128::from(sb));
    let (up, down) = (ca + sa - cb, ca - cb - sb);
    match (xa, xb) {
        (Some(Spread::Same), Some(Spread::Same)) => 0 >= up || 0 <= down,
        (Some(Spread::Apart { min, max, same }), Some(t)) if xa == Some(t) => {
            let (lo, hi) = (i128::from(min), i128::from(max));
            (lo >= up || hi <= down)
                && (-lo <= down || -hi >= up)
                && (!same || 0 >= up || 0 <= down)
        }
        // A difference `n * g + e`, `|e| <= l`, lies between `down` and `up` (both excluded)
        // only for a multiple `n * g` strictly between `down - l` and `up + l`: none where the
        // first multiple above `down - l` is at least `up + l`. Each fact holds, so either
        // keeps the bytes apart.
        (Some(Spread::Lattice { facts }), Some(t)) if xa == Some(t) => {
            facts.iter().any(|&(low, granule)| {
                let (l, g) = (i128::from(low), i128::from(granule));
                g > 0 && ((down - l).div_euclid(g) + 1) * g >= up + l
            })
        }
        _ => false,
    }
}

/// By a block and a block to avoid: the blocks reached from the end of the first on
/// barrier-free paths that never enter the second, computed on demand and kept.
struct Avoid {
    memo: BTreeMap<(u32, u32), Vec<BlockId>>,
}

impl Avoid {
    /// Whether `y` is reached from the end of `x` on a barrier-free path that avoids `h`.
    fn reaches(
        &mut self,
        s: &Shape<'_>,
        (x, h): (BlockId, BlockId),
        y: BlockId,
        m: &mut Meter,
    ) -> Result<bool, Error> {
        let key = (x.raw(), h.raw());
        if let std::collections::btree_map::Entry::Vacant(slot) = self.memo.entry(key) {
            let cfg = &s.e.cfg;
            let mut seen: BTreeSet<BlockId> = BTreeSet::new();
            let mut stack: Vec<BlockId> = Vec::new();
            m.grow(&mut stack, cfg.successors(x).len())?;
            stack.extend(cfg.successors(x).filter(|&t| t != h));
            while let Some(z) = stack.pop() {
                m.tick(1)?;
                if !seen.insert(z) {
                    continue;
                }
                m.charge(tree_bytes(1, std::mem::size_of::<BlockId>()))?;
                if !s.acc.has_barrier(z) {
                    m.grow(&mut stack, cfg.successors(z).len())?;
                    stack.extend(cfg.successors(z).filter(|&t| t != h));
                }
            }
            m.release(crate::budget::vec_bytes(&stack));
            m.charge(tree_bytes(
                1,
                std::mem::size_of::<((u32, u32), Vec<BlockId>)>(),
            ))?;
            slot.insert(seen.into_iter().collect());
        }
        Ok(self
            .memo
            .get(&key)
            .is_some_and(|list| list.binary_search(&y).is_ok()))
    }
}

/// Find the pairs of kernel `e`'s threadgroup-memory and device-memory accesses that only Apple's
/// simdgroup lockstep orders (see the module documentation), and record whether it holds one
/// ([`Lockstep::unordered`]). No barrier is inserted: the entry is returned as it came, its
/// pairs left as the program wrote them. An entry of another stage is returned unchanged.
pub fn find(mut e: Entry, m: &mut Meter) -> Result<Entry, Error> {
    if !matches!(e.ep.stage, AbiStage::Kernel { .. }) {
        return Ok(e);
    }
    let before = m.ledger();
    let found = holds_pair(&e, m);
    let spent = usize::try_from(m.ledger().saturating_sub(before)).unwrap_or(usize::MAX);
    m.release(spent);
    e.lockstep = Lockstep { unordered: found? };
    Ok(e)
}

/// Whether kernel `e` holds a pair of conflicting accesses of one memory space between barriers.
fn holds_pair(e: &Entry, m: &mut Meter) -> Result<bool, Error> {
    let Some(body) = e.module.func(e.func).and_then(|f| f.body.as_ref()) else {
        return Ok(false);
    };
    let layouts = TypeLayouts::new(&e.layout, e.module.types(), m)?;
    let mut spaces = Vec::new();
    for space in [Space::Threadgroup, Space::Device] {
        m.tick(1)?;
        let acc = Accesses::of(e, body, &layouts, space, m)?;
        if acc.writes {
            spaces.push(acc);
        }
    }
    if spaces.is_empty() {
        return Ok(false);
    }
    let loops = LoopForest::compute(&e.cfg, m)?;
    let u = Uniformity::under_barriers(e, body, Among::Workgroup, &loops, m)?;
    let us = Uniformity::under_barriers(e, body, Among::Simdgroup, &loops, m)?;
    let pdom = PostDomTree::compute(&e.cfg, m)?;
    let mut af = AddrFacts::new(e, body, &layouts, &us, m)?;
    for acc in &spaces {
        let mut found = BTreeSet::new();
        pairs(e, acc, (&u, &us), (&pdom, &loops), &mut af, &mut found, m)?;
        if !found.is_empty() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Collect into `wants` where barriers must order the conflicting pairs of `acc`, the accesses of
/// one memory space: each pair is searched within that space's barrier intervals ([`search`]).
fn pairs<'a>(
    e: &'a Entry,
    acc: &'a Accesses,
    (u, us): (&'a Uniformity, &'a Uniformity),
    (pdom, loops): (&'a PostDomTree<BlockId>, &'a LoopForest<BlockId>),
    af: &mut AddrFacts<'a>,
    wants: &mut BTreeSet<Want>,
    m: &mut Meter,
) -> Result<(), Error> {
    let mut addrs: Vec<Addr> = Vec::new();
    m.reserve(&mut addrs, acc.list.len())?;
    for a in &acc.list {
        let addr = af.of(a, m)?;
        m.charge(addr.roots.as_ref().map_or(0, crate::budget::vec_bytes))?;
        addrs.push(addr);
    }
    let shape = Shape {
        e,
        acc,
        u,
        us,
        pdom,
        loops,
        lanes_work: Cell::new(0),
    };
    let mut s = Search::new(&shape, &addrs, wants, m)?;
    // Two reads never conflict, so a pair holds a write: a write's pairs are searched from it
    // forward, and a read's from the writes it reaches, walked back from their blocks. A body of
    // many reads and few writes costs walks from the writes' blocks alone (the contract, which
    // the device pass's reads of every buffer access keep).
    let mut writes: Vec<u32> = Vec::new();
    for (i, a) in acc.list.iter().enumerate() {
        if a.write {
            m.grow(&mut writes, 1)?;
            writes.push(u32::try_from(i).unwrap_or(u32::MAX));
        }
    }
    let writes_of = |b: BlockId| {
        let (s, e) = acc.range.get(b.index()).copied().unwrap_or((0, 0));
        let lo = writes.partition_point(|&i| i < s);
        let hi = writes.partition_point(|&i| i < e);
        writes.get(lo..hi).unwrap_or(&[])
    };
    // The pairs inside a block: an access and the later ones before its next barrier, and those
    // reached around a loop into the block's start (`around`: how the block's end reaches its
    // start).
    for (ai, a) in acc.list.iter().enumerate() {
        let next = acc.barrier_after(a.block, a.pos);
        let escapes = next.is_none();
        let start = acc.range.get(a.block.index()).map_or(0, |r| r.0 as usize);
        let first_bar = acc.first_barrier(a.block);
        let in_block = |b: &Access, self_flags: u8| {
            let inb = b.pos > a.pos && next.is_none_or(|p| b.pos < p);
            let around = self_flags != 0 && first_bar.is_none_or(|p| b.pos < p);
            (inb || around).then_some((inb, if around { self_flags } else { 0 }))
        };
        if a.write {
            let self_flags = if escapes {
                s.self_flags(a.block, m)?
            } else {
                0
            };
            for (k, b) in acc.in_block(a.block).iter().enumerate() {
                if let Some((inb, flags)) = in_block(b, self_flags) {
                    s.consider((ai, start + k), inb, flags, m)?;
                }
            }
        } else {
            // A read: the writes of its block; those of other blocks come from the walks back.
            let ws = writes_of(a.block);
            if ws.is_empty() {
                continue;
            }
            let self_flags = if escapes {
                s.self_flags(a.block, m)?
            } else {
                0
            };
            for &bi in ws {
                let Some(b) = acc.list.get(bi as usize) else {
                    continue;
                };
                if let Some((inb, flags)) = in_block(b, self_flags) {
                    s.consider((ai, bi as usize), inb, flags, m)?;
                }
            }
        }
    }
    // Across blocks: from each block's writes after its last barrier forward, and from each
    // block's writes before its first barrier back to the reads that reach them.
    let blocks = u32::try_from(acc.range.len()).unwrap_or(u32::MAX);
    let mut ends: Vec<u32> = Vec::new();
    for ahead in [true, false] {
        for raw in 0..blocks {
            let x = BlockId::new(raw);
            let bar = if ahead { None } else { acc.first_barrier(x) };
            ends.clear();
            for &i in writes_of(x) {
                let Some(w) = acc.list.get(i as usize) else {
                    continue;
                };
                let open = if ahead {
                    acc.barrier_after(x, w.pos).is_none()
                } else {
                    bar.is_none_or(|p| w.pos < p)
                };
                if open {
                    m.grow(&mut ends, 1)?;
                    ends.push(i);
                }
            }
            if ends.is_empty() {
                continue;
            }
            if ahead {
                s.ahead(x, &ends, m)?;
            } else {
                s.behind(x, &ends, m)?;
            }
        }
    }
    m.release(crate::budget::vec_bytes(&ends));
    s.finish(m);
    Ok(())
}
