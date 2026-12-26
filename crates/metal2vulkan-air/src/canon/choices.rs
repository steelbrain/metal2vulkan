//! A choice among loads of one constant buffer, read as one load at a chosen offset.
//!
//! `i == 0 ? items[0] : i == 1 ? items[1] : ...` over structs loads every member on each way, and
//! once [`promote`](super::promote) has read the struct as values, each member is a PHI of loads
//! where the ways meet: as many loads and PHIs as ways times members. Where the ways differ only in
//! where the struct starts, one PHI of that start does, and the members are loaded once, after the
//! ways have met.
//!
//! PHIs of one block, of scalars or vectors of numbers, are read so together, as a **choice**, when
//!
//! - each entry of each is a plain load from constant memory, at a constant byte offset from one
//!   address, the same for all of them, or a PHI of an earlier choice of that address;
//! - nothing but the PHI reads that load or that PHI; and
//! - each PHI's offsets are those of the first PHI plus one distance.
//!
//! Constant memory holds the same bytes at every time a function reads them, so a load gives there
//! what it gave on its way. The address is defined on every way to the block, so it is defined at
//! the block. The runs of the loads stay as they were, one a run of the block instead of one a way.
//! What a choice's PHIs are read as is loaded only where something other than a later choice reads
//! it, so a chain of choices leaves one PHI a choice and the members' loads after the last.

use crate::budget::Meter;
use crate::error::Error;
use crate::graph::Cfg;
use crate::ir::{AddrSpace, Align, BlockId, Body, CastOp, Const, Constant, FastMath, Idx};
use crate::ir::{Inst, InstId, InstKind, ModuleParts, Type, TypeId, TypeLayouts, Value};

use super::forward::{layout_bytes, past_index, Cx};
use super::pieces::gep_offset;
use super::promote::is_value;
use super::rewrite::{filled, grown, invariant, push, scoped, Growth};

/// The address steps from a load to the address its offset counts from.
const STEPS: usize = 16;

/// Where a value is loaded from: a byte offset from `root`, past what `choice` chose where there is
/// one.
#[derive(Clone, Copy, Debug)]
struct From {
    root: Value,
    choice: Option<u32>,
    at: u64,
    align: Option<Align>,
}

/// One choice.
#[derive(Debug)]
struct Choice {
    block: BlockId,
    root: Value,
    /// Its PHIs' predecessors, one an entry.
    ways: Vec<BlockId>,
    /// Per entry of its PHIs, where its struct starts: an offset, or that of an earlier choice.
    starts: Vec<Start>,
}

/// Where one way's struct starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Start {
    At(u64),
    Chosen(u32),
}

/// A PHI that is part of a choice: the distance of its member from the start, and the alignment
/// every way's load assumes.
#[derive(Clone, Copy, Debug)]
struct Member {
    choice: u32,
    past: u64,
    align: Option<Align>,
}

/// The body with every choice among constant loads read as one load at a chosen offset, or `None`
/// where there is none (module docs); `params` type its arguments.
pub(super) fn merged(
    body: &Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Option<Body>, Error> {
    let phi = |i: &Inst| matches!(i.kind, InstKind::Phi { .. });
    if !body.insts.values().any(phi) {
        return Ok(None);
    }
    scoped(m, |m, held| {
        let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
        *held += layout_bytes(parts);
        let cx = Cx {
            body,
            parts,
            layouts: &layouts,
            params,
        };
        let mut find = Find {
            cx,
            uses: filled(m, held, body.insts.len(), 0)?,
            members: filled(m, held, body.insts.len(), None)?,
            order: Vec::new(),
            taken: Vec::new(),
            choices: Vec::new(),
        };
        find.run(m, held)?;
        let Find {
            uses,
            members,
            order,
            taken,
            choices,
            ..
        } = find;
        if choices.is_empty() {
            return Ok(None);
        }
        let found = Found {
            uses,
            members,
            order,
            taken,
            choices,
        };
        let edit = found.edit(body, parts, params, m, held)?;
        grown(body, &edit, m).map(Some)
    })
}

/// The search for a body's choices.
struct Find<'a> {
    cx: Cx<'a>,
    /// Per instruction: the operands that name it.
    uses: Vec<u32>,
    /// Per instruction: what a PHI is of a choice.
    members: Vec<Option<Member>>,
    /// The PHIs of the choices, in the order they were read.
    order: Vec<InstId>,
    /// The loads and PHIs the choices' PHIs alone read.
    taken: Vec<InstId>,
    choices: Vec<Choice>,
}

/// A body's choices.
struct Found {
    uses: Vec<u32>,
    members: Vec<Option<Member>>,
    order: Vec<InstId>,
    taken: Vec<InstId>,
    choices: Vec<Choice>,
}

impl Find<'_> {
    fn run(&mut self, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        let body = self.cx.body;
        for inst in body.insts.values() {
            m.tick(1)?;
            inst.kind.for_each_value(|v| {
                if let Value::Inst(i) = v {
                    if let Some(n) = self.uses.get_mut(i.index()) {
                        *n = n.saturating_add(1);
                    }
                }
            });
        }
        let cfg = Cfg::build(body, m)?;
        *held += cfg.ledger_bytes();
        for b in cfg.rpo() {
            let first = self.choices.len();
            for (i, inst) in body.block_insts(b) {
                m.tick(1)?;
                let InstKind::Phi { incoming, .. } = &inst.kind else {
                    break;
                };
                if is_value(self.cx.parts, inst.ty) && !incoming.is_empty() {
                    self.phi((b, first), i, incoming, m, held)?;
                }
            }
        }
        Ok(())
    }

    /// Read PHI `i` of block `b`, whose choices start at `first`, as part of a choice where its
    /// entries `incoming` allow it.
    fn phi(
        &mut self,
        (b, first): (BlockId, usize),
        i: InstId,
        incoming: &[(Value, BlockId)],
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let mut from: Vec<From> = Vec::with_capacity(incoming.len());
        m.hold::<From>(held, incoming.len())?;
        for &(v, _) in incoming {
            m.tick(1)?;
            match self.source(v) {
                Some(f) if from.first().is_none_or(|g| g.root == f.root) => from.push(f),
                _ => return Ok(()),
            }
        }
        let Some(&head) = from.first() else {
            return Ok(());
        };
        // A load that states none may be at any byte, so none is the least of them.
        let align = (from.iter()).fold(head.align, |a, f| a.min(f.align));
        // An earlier choice's PHI is the start of its struct, so what is read past it is the
        // member's distance; of offsets alone, the first PHI's are the starts.
        let chosen = from.iter().find(|f| f.choice.is_some());
        let starts = |past: u64| {
            let start = |f: &From| match f.choice {
                Some(c) => (f.at == past).then_some(Start::Chosen(c)),
                None => f.at.checked_sub(past).map(Start::At),
            };
            from.iter().map(start).collect::<Option<Vec<Start>>>()
        };
        let mut found = None;
        for (c, choice) in self.choices.iter().enumerate().skip(first) {
            m.tick(1)?;
            let past = match (chosen, choice.starts.first()) {
                (Some(f), _) => Some(f.at),
                (None, Some(&Start::At(at))) => head.at.checked_sub(at),
                (None, _) => None,
            };
            let ways = || {
                incoming
                    .iter()
                    .map(|&(_, b)| b)
                    .eq(choice.ways.iter().copied())
            };
            if choice.root == head.root
                && ways()
                && past.and_then(starts).as_ref() == Some(&choice.starts)
            {
                found = past.map(|past| (c, past));
                break;
            }
        }
        let (c, past) = match found {
            Some(found) => found,
            None => {
                let past = chosen.map_or(0, |f| f.at);
                let Some(starts) = starts(past) else {
                    return Ok(());
                };
                m.hold::<(Start, BlockId)>(held, starts.len())?;
                let choice = Choice {
                    block: b,
                    root: head.root,
                    ways: incoming.iter().map(|&(_, b)| b).collect(),
                    starts,
                };
                push(&mut self.choices, choice, m, held)?;
                (self.choices.len() - 1, past)
            }
        };
        let choice = u32::try_from(c).map_err(|_| past_index())?;
        *self.members.get_mut(i.index()).ok_or_else(past_index)? = Some(Member {
            choice,
            past,
            align,
        });
        push(&mut self.order, i, m, held)?;
        for &(v, _) in incoming {
            if let Value::Inst(v) = v {
                push(&mut self.taken, v, m, held)?;
            }
        }
        Ok(())
    }

    /// Where `v`, which one operand alone names, is loaded from.
    fn source(&self, v: Value) -> Option<From> {
        let Value::Inst(i) = v else {
            return None;
        };
        if self.uses.get(i.index()) != Some(&1) {
            return None;
        }
        if let Some(member) = self.members.get(i.index()).copied().flatten() {
            return Some(From {
                root: self.choices.get(member.choice as usize)?.root,
                choice: Some(member.choice),
                at: member.past,
                align: member.align,
            });
        }
        let &InstKind::Load {
            ptr,
            align,
            volatile: false,
            atomic: None,
            ..
        } = &self.cx.body.insts.get(i)?.kind
        else {
            return None;
        };
        let space = self.cx.parts.types.get(self.cx.ty_of(ptr)?)?;
        if !matches!(space, Type::Ptr { space } if *space == AddrSpace::Constant) {
            return None;
        }
        let (mut root, mut at) = (ptr, 0u64);
        for _ in 0..STEPS {
            let Value::Inst(p) = root else {
                break;
            };
            match &self.cx.body.insts.get(p)?.kind {
                InstKind::Gep {
                    src_ty,
                    base,
                    indices,
                    ..
                } => match gep_offset(self.cx.parts, self.cx.layouts, *src_ty, indices) {
                    Some(by) => (root, at) = (*base, at.checked_add(by)?),
                    None => break,
                },
                InstKind::Cast {
                    op: CastOp::Bitcast,
                    v,
                } => root = *v,
                _ => break,
            }
        }
        // A program's own constant is a table the compiler laid out, read best where its index is
        // known, and a start is a signed 32-bit offset.
        (!matches!(root, Value::Const(_)) && at <= i32::MAX as u64).then_some(From {
            root,
            choice: None,
            at,
            align,
        })
    }
}

impl Found {
    /// The change that reads the choices so.
    fn edit(
        mut self,
        body: &Body,
        parts: &mut ModuleParts,
        params: &[TypeId],
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Growth, Error> {
        let mut out = Growth::of(body, m, held)?;
        // Offsets are counted in words where every one is whole.
        let whole = |at: u64| at.is_multiple_of(4);
        let mut starts = self.choices.iter().flat_map(|c| &c.starts);
        let words = starts.all(|s| !matches!(s, Start::At(at) if !whole(*at)))
            && self.members.iter().flatten().all(|p| whole(p.past));
        let unit = if words { 4 } else { 1 };
        let word = parts.types.intern(Type::Int(32), m)?;
        let src_ty = match words {
            true => word,
            false => parts.types.intern(Type::Int(8), m)?,
        };
        let index = |parts: &mut ModuleParts, at: u64, m: &mut Meter| {
            let at = i32::try_from(at / unit).map_err(|_| invariant("a choice's offset"))?;
            let value = Const::Int(u64::from(at.unsigned_abs()));
            let at = parts.consts.intern(Constant { ty: word, value }, m)?;
            Ok::<Value, Error>(Value::Const(at))
        };
        let mut taken = filled(m, held, body.insts.len(), false)?;
        for i in &self.taken {
            m.tick(1)?;
            *taken.get_mut(i.index()).ok_or_else(past_index)? = true;
        }
        // Which choices something reads: those with a member no later choice took, and those they
        // start from, which come before them.
        let mut read = filled(m, held, self.choices.len(), false)?;
        for i in &self.order {
            m.tick(1)?;
            let member = self.members.get(i.index()).copied().flatten();
            let member = member.ok_or_else(past_index)?;
            if !taken.get(i.index()).copied().unwrap_or(true) {
                *(read.get_mut(member.choice as usize)).ok_or_else(past_index)? = true;
            }
        }
        for (c, choice) in self.choices.iter().enumerate().rev() {
            if read.get(c) != Some(&true) {
                continue;
            }
            for s in &choice.starts {
                m.tick(1)?;
                if let Start::Chosen(before) = s {
                    *read.get_mut(*before as usize).ok_or_else(past_index)? = true;
                }
            }
        }
        // Each choice's start, and its struct's address.
        let mut chosen: Vec<Option<(Value, Value)>> = filled(m, held, self.choices.len(), None)?;
        for (c, choice) in self.choices.iter().enumerate() {
            if read.get(c) != Some(&true) {
                continue;
            }
            let mut starts: Vec<Value> = Vec::with_capacity(choice.starts.len());
            for s in &choice.starts {
                m.tick(1)?;
                starts.push(match *s {
                    Start::At(at) => index(parts, at, m)?,
                    Start::Chosen(before) => (chosen.get(before as usize).copied().flatten())
                        .map(|(start, _)| start)
                        .ok_or_else(past_index)?,
                });
            }
            let one = starts.first().copied().ok_or_else(past_index)?;
            let start = if starts.iter().all(|&s| s == one) {
                one
            } else {
                let entries = starts.iter().copied().zip(choice.ways.iter().copied());
                let kind = InstKind::Phi {
                    incoming: entries.collect(),
                    fmf: FastMath::default(),
                };
                Value::Inst(out.make(choice.block, Inst { ty: word, kind }, m, held)?)
            };
            let kind = InstKind::Gep {
                src_ty,
                base: choice.root,
                indices: Box::new([start]),
                inbounds: true,
            };
            let ty = body.value_ty(&parts.consts, params, choice.root);
            let ty = ty.ok_or_else(|| invariant("an address without a type"))?;
            let at = out.make(choice.block, Inst { ty, kind }, m, held)?;
            *chosen.get_mut(c).ok_or_else(past_index)? = Some((start, Value::Inst(at)));
        }
        for &i in &self.order {
            m.tick(1)?;
            let member = (self.members.get(i.index()).copied().flatten()).ok_or_else(past_index)?;
            if taken.get(i.index()).copied().unwrap_or(true) {
                out.delete(i);
                continue;
            }
            let c = member.choice as usize;
            let block = self.choices.get(c).ok_or_else(past_index)?.block;
            let start = chosen.get(c).copied().flatten().ok_or_else(past_index)?.1;
            let phi = body.insts.get(i).ok_or_else(past_index)?;
            let ptr = match member.past {
                0 => start,
                past => {
                    let kind = InstKind::Gep {
                        src_ty,
                        base: start,
                        indices: Box::new([index(parts, past, m)?]),
                        inbounds: true,
                    };
                    let ty = out.made_ty(start).ok_or_else(past_index)?;
                    Value::Inst(out.make(block, Inst { ty, kind }, m, held)?)
                }
            };
            let kind = InstKind::load(ptr, member.align);
            let load = out.make(block, Inst { ty: phi.ty, kind }, m, held)?;
            out.replace(i, Value::Inst(load));
        }
        // The loads on the ways, and the addresses nothing else reads.
        // A choice's own address stays: the choice names it.
        let mut stays = filled(m, held, body.insts.len(), false)?;
        for choice in &self.choices {
            m.tick(1)?;
            if let Value::Inst(root) = choice.root {
                *stays.get_mut(root.index()).ok_or_else(past_index)? = true;
            }
        }
        let mut gone: Vec<InstId> = Vec::new();
        for &i in &self.taken {
            if self.members.get(i.index()).is_some_and(Option::is_none) {
                push(&mut gone, i, m, held)?;
            }
        }
        while let Some(i) = gone.pop() {
            m.tick(1)?;
            out.delete(i);
            let kind = &body.insts.get(i).ok_or_else(past_index)?.kind;
            let base = match kind {
                InstKind::Load { ptr, .. } => *ptr,
                InstKind::Gep { base, .. } => *base,
                InstKind::Cast { v, .. } => *v,
                _ => continue,
            };
            let Value::Inst(base) = base else {
                continue;
            };
            let uses = self.uses.get_mut(base.index()).ok_or_else(past_index)?;
            *uses = uses.saturating_sub(1);
            let address = body.insts.get(base).is_some_and(|i| {
                matches!(
                    i.kind,
                    InstKind::Gep { .. }
                        | InstKind::Cast {
                            op: CastOp::Bitcast,
                            ..
                        }
                )
            });
            if *uses == 0 && address && stays.get(base.index()) == Some(&false) {
                push(&mut gone, base, m, held)?;
            }
        }
        Ok(out)
    }
}
