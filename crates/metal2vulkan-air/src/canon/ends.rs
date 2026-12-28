//! An end of its own for a branch whose arms end where other paths do.
//!
//! `if (a) { r = f(x); if (b) { r = g(r); } }` and `a ? (b ? f(x) : y) : z` leave their function
//! with one block that every path enters, and one PHI over all of them. The inner branch's two
//! ways then join in a block of their own once that block is split: it picks between the two, and
//! goes on to the shared one. The words the program computes stay the same.

use super::rewrite::{hold, invariant, scoped};
use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{BlockId, Body, Idx, Inst, InstId, InstKind, Value};

/// Two blocks whose ways into `join`, which others enter too, get a block of their own.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shared {
    pub from: [BlockId; 2],
    pub join: BlockId,
}

/// `body` with a block before `join` for each of `shared`, in their order after the blocks `body`
/// has: each PHI of `join` picks the two ways' value there, where they differ. Every block and
/// instruction of `body` keeps its ID.
pub(super) fn apart(body: &Body, shared: &[Shared], m: &mut Meter) -> Result<Body, Error> {
    scoped(m, |m, held| {
        let bytes = |n: usize| n * std::mem::size_of::<(BlockId, InstId, Value)>();
        let (mut insts, mut picked) = (Vec::new(), Vec::new());
        let mut next = body.insts.len();
        for (n, s) in shared.iter().enumerate() {
            let own = block(body, n)?;
            let mut held_here = 0;
            for (id, inst) in body.block_insts(s.join) {
                let InstKind::Phi { incoming, fmf } = &inst.kind else {
                    break;
                };
                m.tick(1)?;
                let of = |b: BlockId| incoming.iter().find(|&&(_, p)| p == b).map(|&(v, _)| v);
                let [Some(a), Some(b)] = s.from.map(of) else {
                    return Err(invariant("a phi without a value for an edge"));
                };
                held_here += 1;
                if a == b {
                    picked.push((own, id, a));
                    continue;
                }
                let kind = InstKind::Phi {
                    incoming: Box::new([(a, s.from[0]), (b, s.from[1])]),
                    fmf: *fmf,
                };
                let made = InstId::from_index(next).ok_or_else(|| invariant("instruction ids"))?;
                next += 1;
                picked.push((own, id, Value::Inst(made)));
                insts.push((own, Inst { ty: inst.ty, kind }));
            }
            let end = (body.terminator(s.from[0])).ok_or_else(|| invariant("a block's end"))?;
            let kind = InstKind::Br {
                dest: s.join,
                hints: None,
            };
            insts.push((own, Inst { ty: end.ty, kind }));
            next += 1;
            hold(m, held, bytes(2 * held_here + 1))?;
        }
        let mut out = Body::with_capacity(next, body.blocks.len() + shared.len(), m)?;
        for (b, old) in body.blocks.iter() {
            let start = out.next_inst()?;
            for (id, inst) in body.block_insts(b) {
                m.tick(1)?;
                let mut kind = inst.kind.clone();
                match &mut kind {
                    InstKind::Phi { incoming, .. } if shared.iter().any(|s| s.join == b) => {
                        let gone = |p: BlockId| {
                            (shared.iter()).any(|s| s.join == b && s.from.contains(&p))
                        };
                        let own = picked.iter().filter(|&&(_, i, _)| i == id);
                        *incoming = (incoming.iter().copied())
                            .filter(|&(_, p)| !gone(p))
                            .chain(own.map(|&(p, _, v)| (v, p)))
                            .collect();
                    }
                    InstKind::Br { dest, .. } => lead(body, shared, b, &mut [dest])?,
                    InstKind::CondBr { t, f, .. } => lead(body, shared, b, &mut [t, f])?,
                    _ => {}
                }
                out.push_inst(Inst { ty: inst.ty, kind }, m)?;
            }
            out.push_block(start, old.name, m)?;
        }
        let mut insts = insts.into_iter().peekable();
        for n in 0..shared.len() {
            let own = block(body, n)?;
            let start = out.next_inst()?;
            while let Some((_, inst)) = insts.next_if(|(b, _)| *b == own) {
                out.push_inst(inst, m)?;
            }
            out.push_block(start, None, m)?;
        }
        Ok(out)
    })
}

/// The block [`apart`] makes for the `n`th of its pairs.
pub(super) fn block(body: &Body, n: usize) -> Result<BlockId, Error> {
    BlockId::from_index(body.blocks.len() + n).ok_or_else(|| invariant("block ids"))
}

/// Lead the ways `to` of block `from` that a pair of `shared` names to that pair's own block.
fn lead(
    body: &Body,
    shared: &[Shared],
    from: BlockId,
    to: &mut [&mut BlockId],
) -> Result<(), Error> {
    for dest in to {
        let named = |s: &Shared| s.join == **dest && s.from.contains(&from);
        if let Some(n) = shared.iter().position(named) {
            **dest = block(body, n)?;
        }
    }
    Ok(())
}
