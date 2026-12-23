//! The pair search over the accesses of one memory space: the pairs inside each block, then, from
//! each written block, a walk forward to the accesses it reaches and a walk back to the reads
//! that reach it, on barrier-free paths. It ends at the first pair that conflicts.
//!
//! Two reads never conflict, so a pair holds a write: a write's pairs are searched from it
//! forward, and a read's from the writes it reaches, walked back from their blocks. A body of many
//! reads and few writes costs walks from the writes' blocks alone.

use crate::air::ir::{BlockId, Idx};
use crate::budget::{vec_bytes, Meter};
use crate::error::Error;

use super::facts::Addr;
use super::Shape;

/// The ways a walk reached a block, as bits.
mod via {
    /// A path that crosses no retreating edge.
    pub const SAME: u8 = 1;
    /// A path that crosses a retreating edge (a later iteration of a loop).
    pub const CROSS: u8 = 2;
}

/// The direction of a walk: forward from a block's end, or back from a block's start.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir {
    Ahead,
    Behind,
}

struct Search<'s, 'a> {
    shape: &'s Shape<'a>,
    /// By access: what is known of its address.
    addrs: &'s [Addr],
    /// Scratch: by block, how the current walk reached it ([`via`]).
    seen: Vec<u8>,
    /// Scratch: the current walk's blocks, each with whether its path crossed a retreating edge.
    queue: Vec<(BlockId, bool)>,
}

/// Whether two accesses of `shape`, `addrs` their addresses, conflict between barriers.
pub(super) fn conflicts(shape: &Shape<'_>, addrs: &[Addr], m: &mut Meter) -> Result<bool, Error> {
    let mut seen = Vec::new();
    m.reserve_exact(&mut seen, shape.e.cfg.node_count())?;
    seen.resize(shape.e.cfg.node_count(), 0);
    let mut writes: Vec<u32> = Vec::new();
    for (i, a) in shape.acc.list.iter().enumerate() {
        if a.write {
            m.grow(&mut writes, 1)?;
            writes.push(u32::try_from(i).unwrap_or(u32::MAX));
        }
    }
    let mut s = Search {
        shape,
        addrs,
        seen,
        queue: Vec::new(),
    };
    let mut ends: Vec<u32> = Vec::new();
    let found = s.within_blocks(&writes, m)? || s.across_blocks(&writes, &mut ends, m)?;
    m.release(vec_bytes(&s.seen) + vec_bytes(&s.queue) + vec_bytes(&writes) + vec_bytes(&ends));
    Ok(found)
}

impl Search<'_, '_> {
    /// Those of `writes`, the body's writes in order, that lie in block `b`.
    fn writes_of<'w>(&self, writes: &'w [u32], b: BlockId) -> &'w [u32] {
        let (start, end) = self.shape.acc.range_of(b);
        let lo = writes.partition_point(|&i| i < start);
        let hi = writes.partition_point(|&i| i < end);
        writes.get(lo..hi).unwrap_or(&[])
    }

    /// Whether the pair `a` then `b` (indices into the accesses) conflicts, `b` reached across a
    /// back edge when `cross`.
    fn conflict(&self, (ai, bi): (u32, u32), cross: bool, m: &mut Meter) -> Result<bool, Error> {
        m.tick(1)?;
        let (ai, bi) = (ai as usize, bi as usize);
        let list = &self.shape.acc.list;
        let (Some(a), Some(b)) = (list.get(ai), list.get(bi)) else {
            return Ok(false);
        };
        let (Some(fa), Some(fb)) = (self.addrs.get(ai), self.addrs.get(bi)) else {
            return Ok(false);
        };
        let found = self.shape.conflict((a, fa), (b, fb), cross);
        m.tick(self.shape.lane_units())?;
        Ok(found)
    }

    /// The pairs inside a block: an access and the later ones before its next barrier.
    fn within_blocks(&self, writes: &[u32], m: &mut Meter) -> Result<bool, Error> {
        let acc = self.shape.acc;
        for (ai, a) in (0u32..).zip(&acc.list) {
            let next = acc.barrier_after(a.block, a.pos);
            let before = |bi: u32| {
                acc.list
                    .get(bi as usize)
                    .is_some_and(|b| next.is_none_or(|p| b.pos < p))
            };
            if a.write {
                let (_, end) = acc.range_of(a.block);
                for bi in (ai + 1..end).take_while(|&bi| before(bi)) {
                    if self.conflict((ai, bi), false, m)? {
                        return Ok(true);
                    }
                }
            } else {
                let ws = self.writes_of(writes, a.block);
                let later = ws.partition_point(|&bi| bi <= ai);
                for &bi in ws.iter().skip(later).take_while(|&&bi| before(bi)) {
                    if self.conflict((ai, bi), false, m)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// The pairs of accesses on a path from one block's end to another's start (or its own):
    /// from each block's writes after its last barrier forward, and from each block's writes
    /// before its first barrier back to the reads that reach them.
    fn across_blocks(
        &mut self,
        writes: &[u32],
        ends: &mut Vec<u32>,
        m: &mut Meter,
    ) -> Result<bool, Error> {
        let acc = self.shape.acc;
        for dir in [Dir::Ahead, Dir::Behind] {
            for x in
                (0..self.seen.len()).map(|b| BlockId::new(u32::try_from(b).unwrap_or(u32::MAX)))
            {
                let first_bar = acc.first_barrier(x);
                ends.clear();
                for &i in self.writes_of(writes, x) {
                    let open = acc.list.get(i as usize).is_some_and(|w| match dir {
                        Dir::Ahead => acc.barrier_after(x, w.pos).is_none(),
                        Dir::Behind => first_bar.is_none_or(|p| w.pos < p),
                    });
                    if open {
                        m.grow(ends, 1)?;
                        ends.push(i);
                    }
                }
                if !ends.is_empty() && self.walk(dir, x, ends, m)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Whether a pair of the writes `ends` of block `from` conflicts with an access it reaches
    /// ahead, or a read that reaches it from behind, on a barrier-free path.
    fn walk(
        &mut self,
        dir: Dir,
        from: BlockId,
        ends: &[u32],
        m: &mut Meter,
    ) -> Result<bool, Error> {
        self.queue.clear();
        self.step(dir, from, false, m)?;
        let mut head = 0;
        while let Some(&(at, cross)) = self.queue.get(head) {
            head += 1;
            m.tick(1)?;
            let Some(seen) = self.seen.get_mut(at.index()) else {
                continue;
            };
            let way = if cross { via::CROSS } else { via::SAME };
            if *seen & way != 0 {
                continue;
            }
            *seen |= way;
            // A path back to the walk's own block goes round a loop.
            let round = cross || at == from;
            let found = match dir {
                Dir::Ahead => self.reaches(ends, at, round, m)?,
                Dir::Behind => self.reached(at, ends, round, m)?,
            };
            if found {
                return Ok(true);
            }
            if !self.shape.acc.has_barrier(at) {
                self.step(dir, at, cross, m)?;
            }
        }
        for &(at, _) in &self.queue {
            if let Some(seen) = self.seen.get_mut(at.index()) {
                *seen = 0;
            }
        }
        Ok(false)
    }

    /// Queue the blocks one edge past `at`.
    fn step(&mut self, dir: Dir, at: BlockId, cross: bool, m: &mut Meter) -> Result<(), Error> {
        let cfg = &self.shape.e.cfg;
        match dir {
            Dir::Ahead => {
                m.grow(&mut self.queue, cfg.successors(at).len())?;
                self.queue.extend(
                    cfg.successors(at)
                        .map(|to| (to, cross || cfg.is_retreating(at, to))),
                );
            }
            Dir::Behind => {
                m.grow(&mut self.queue, cfg.predecessors(at).len())?;
                self.queue.extend(
                    cfg.predecessors(at)
                        .map(|p| (p, cross || cfg.is_retreating(p, at))),
                );
            }
        }
        Ok(())
    }

    /// Whether one of the writes `ends` conflicts with an access of block `y` before its first
    /// barrier.
    fn reaches(&self, ends: &[u32], y: BlockId, cross: bool, m: &mut Meter) -> Result<bool, Error> {
        let acc = self.shape.acc;
        let first_bar = acc.first_barrier(y);
        let (start, _) = acc.range_of(y);
        for (bi, b) in (start..).zip(acc.in_block(y)) {
            if first_bar.is_some_and(|p| b.pos >= p) {
                break;
            }
            for &ai in ends {
                if self.conflict((ai, bi), cross, m)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Whether a read of block `w` after its last barrier conflicts with one of the writes
    /// `ends`.
    fn reached(&self, w: BlockId, ends: &[u32], cross: bool, m: &mut Meter) -> Result<bool, Error> {
        let acc = self.shape.acc;
        let last_bar = acc.last_barrier(w);
        let (start, _) = acc.range_of(w);
        for (ai, a) in (start..).zip(acc.in_block(w)) {
            if a.write || last_bar.is_some_and(|p| a.pos < p) {
                continue;
            }
            for &bi in ends {
                if self.conflict((ai, bi), cross, m)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}
