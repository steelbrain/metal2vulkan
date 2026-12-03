//! Handle words merged at a join ([`WordWebs`]).
//!
//! A frontend may copy a texture or sampler handle through an integer as wide as the handle and
//! merge the integers rather than the handles: a `phi`, `select`, or `freeze` of integers, each of
//! which is a plain load of an integer (the copy of the handle the bytes there hold), the
//! `ptrtoint` of a pointer, the `ptrtoint` of a constant pointer (a constexpr sampler's address),
//! or another such merge, and whose every use is another of those merges or an `inttoptr` back to a
//! pointer as wide (a sink). [`webs`] finds each connected set of them, a web, by structure alone,
//! before the facts. A sink of a merge carries one of the pointers the web's sources hold: whether
//! those are handles is the facts' to decide (`Cx::web_fact`), and whether their classes and
//! candidates agree is lowering's (`lower::access::handle::plan_words`). A web one of whose
//! integers has any other use (arithmetic, a compare, a store of it, a call, a return), or one of
//! whose merges reads any other integer, is no web: the guest's bits of a handle are never
//! observed, and its `inttoptr`s stay pointers made from an integer.

use std::collections::{BTreeMap, BTreeSet};

use crate::air::ir::{
    Body, CastOp, Const, ConstExpr, ConstId, InstId, InstKind, Type, TypeId, TypeLayouts, Value,
};
use crate::air::Entry;
use crate::budget::Meter;
use crate::error::Error;
use crate::memory::union_find::UnionFind;

use super::{grow, grow_working, invariant, map_entry_bytes};

/// What an instruction of a word web is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Member {
    /// A `phi`, `select`, or `freeze` of the web's integers.
    Merge,
    /// A plain load of the integer: the handle the bytes it reads hold.
    Load,
    /// The `ptrtoint` of a pointer.
    Bits,
    /// An `inttoptr` of one of the web's integers to a pointer as wide.
    Sink,
}

/// A pointer whose bits a word web carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The address a load member reads: its integer is the handle there.
    Element(Value),
    /// The pointer a `ptrtoint` member converts, or (with `expr`) the constant pointer a
    /// `ptrtoint` constant expression a merge reads converts.
    Bits { ptr: Value, expr: Option<ConstId> },
}

impl Source {
    /// The pointer whose fact the source's has.
    pub fn ptr(self) -> Value {
        match self {
            Source::Element(p) | Source::Bits { ptr: p, .. } => p,
        }
    }
}

/// The word webs of the entry ([`webs`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WordWebs {
    /// Each member instruction, sorted, with its web and what it is.
    members: Vec<(InstId, u32, Member)>,
    /// Each web's sources, sorted by web.
    sources: Vec<(u32, Source)>,
}

impl WordWebs {
    /// The web instruction `id` is a member of, and what it is there.
    pub fn member(&self, id: InstId) -> Option<(u32, Member)> {
        let i = self
            .members
            .binary_search_by_key(&id, |(m, _, _)| *m)
            .ok()?;
        self.members.get(i).map(|(_, w, k)| (*w, *k))
    }

    /// Every member instruction, sorted, with its web and what it is.
    pub fn members(&self) -> &[(InstId, u32, Member)] {
        &self.members
    }

    /// The sources of web `w`.
    pub fn sources(&self, w: u32) -> &[(u32, Source)] {
        let lo = self.sources.partition_point(|(x, _)| *x < w);
        let hi = self.sources.partition_point(|(x, _)| *x <= w);
        self.sources.get(lo..hi).unwrap_or(&[])
    }

    /// The number of webs.
    pub fn count(&self) -> u32 {
        self.members
            .iter()
            .map(|(_, w, _)| w + 1)
            .max()
            .unwrap_or(0)
    }

    /// The bytes the tables hold.
    pub fn retained_bytes(&self) -> usize {
        self.members.capacity() * std::mem::size_of::<(InstId, u32, Member)>()
            + self.sources.capacity() * std::mem::size_of::<(u32, Source)>()
    }
}

/// The integer operands a merge reads, to `f`: a `phi`'s incoming values, a `select`'s two
/// values, a `freeze`'s operand. `false` for any other instruction.
fn merged(kind: &InstKind, f: &mut dyn FnMut(Value)) -> bool {
    match kind {
        InstKind::Phi { incoming, .. } => incoming.iter().for_each(|(v, _)| f(*v)),
        InstKind::Select { t, f: e, .. } => {
            f(*t);
            f(*e)
        }
        InstKind::Freeze(v) => f(*v),
        _ => return false,
    }
    true
}

/// The word webs of `body` ([`WordWebs`]). One pass finds the sinks of merges, a walk from each
/// merge back through its operands finds the members, and one pass reads every use. The working
/// tables are returned to the ledger once the webs are found; the webs' own stay charged.
pub(super) fn webs(
    e: &Entry,
    layouts: &TypeLayouts,
    body: &Body,
    m: &mut Meter,
) -> Result<WordWebs, Error> {
    let mut s = Search {
        e,
        layouts,
        body,
        found: BTreeMap::new(),
        consts: Vec::new(),
        bad: BTreeSet::new(),
        uf: UnionFind::default(),
        charged: 0,
    };
    let webs = s.run(m).and_then(|()| s.finish(m));
    m.release(s.charged.saturating_add(s.uf.charged()));
    webs
}

/// [`webs`]' search.
struct Search<'a> {
    e: &'a Entry,
    layouts: &'a TypeLayouts,
    body: &'a Body,
    /// Each member found, with its union-find index and what it is.
    found: BTreeMap<InstId, (u32, Member)>,
    /// The constant sources, each with the index of the merge that reads it.
    consts: Vec<(u32, Source)>,
    /// Indices whose web is no web.
    bad: BTreeSet<u32>,
    uf: UnionFind,
    /// The ledger bytes of the working tables but the union-find's.
    charged: usize,
}

impl Search<'_> {
    fn ty_of(&self, v: Value) -> Option<TypeId> {
        self.e.module.value_ty(self.e.func, v)
    }

    fn is_int(&self, t: TypeId) -> bool {
        matches!(self.e.module.types().get(t), Some(Type::Int(_)))
    }

    fn is_ptr(&self, t: TypeId) -> bool {
        matches!(self.e.module.types().get(t), Some(Type::Ptr { .. }))
    }

    /// Whether types `a` and `b` have one known store size.
    fn as_wide(&self, a: TypeId, b: TypeId) -> bool {
        let n = self.layouts.store_size(a);
        n.is_some() && n == self.layouts.store_size(b)
    }

    /// Add `id` as `kind`, in the web of index `with`: its index, and whether it is new.
    fn add(
        &mut self,
        id: InstId,
        kind: Member,
        with: Option<u32>,
        m: &mut Meter,
    ) -> Result<(u32, bool), Error> {
        let (i, new) = match self.found.get(&id) {
            Some((i, _)) => (*i, false),
            None => {
                m.charge(map_entry_bytes::<InstId, (u32, Member)>())?;
                self.charged += map_entry_bytes::<InstId, (u32, Member)>();
                let i = self.uf.push(m)?;
                self.found.insert(id, (i, kind));
                (i, true)
            }
        };
        if let Some(w) = with {
            self.uf.union(i, w, m)?;
        }
        Ok((i, new))
    }

    /// Make the web of index `i` no web.
    fn spoil(&mut self, i: u32, m: &mut Meter) -> Result<(), Error> {
        if !self.bad.contains(&i) {
            m.charge(map_entry_bytes::<u32, ()>())?;
            self.charged += map_entry_bytes::<u32, ()>();
            self.bad.insert(i);
        }
        Ok(())
    }

    fn run(&mut self, m: &mut Meter) -> Result<(), Error> {
        let body = self.body;
        let mut stack: Vec<(InstId, TypeId)> = Vec::new();
        // The sinks of merges: each `inttoptr` of a merge of integers as wide as its pointer.
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let InstKind::Cast {
                op: CastOp::IntToPtr,
                v: Value::Inst(x),
            } = &inst.kind
            else {
                continue;
            };
            let Some(merge) = body.insts.get(*x) else {
                continue;
            };
            if !merged(&merge.kind, &mut |_| {})
                || !self.is_int(merge.ty)
                || !self.as_wide(inst.ty, merge.ty)
            {
                continue;
            }
            let (s, _) = self.add(id, Member::Sink, None, m)?;
            if self.add(*x, Member::Merge, Some(s), m)?.1 {
                grow_working(&mut stack, 1, &mut self.charged, m)?;
                stack.push((*x, merge.ty));
            }
        }
        // Back from each merge through the integers it reads.
        let mut operands: Vec<Value> = Vec::new();
        while let Some((x, ty)) = stack.pop() {
            let (Some((at, _)), Some(inst)) = (self.found.get(&x).copied(), body.insts.get(x))
            else {
                return Err(invariant("a web merge out of range"));
            };
            operands.clear();
            let mut n = 0usize;
            merged(&inst.kind, &mut |_| n += 1);
            grow_working(&mut operands, n, &mut self.charged, m)?;
            merged(&inst.kind, &mut |v| operands.push(v));
            for &v in &operands {
                m.tick(1)?;
                if self.ty_of(v) != Some(ty) {
                    self.spoil(at, m)?;
                    continue;
                }
                match v {
                    Value::Inst(i) => {
                        let Some(def) = body.insts.get(i) else {
                            return Err(invariant("a web operand out of range"));
                        };
                        let kind = match &def.kind {
                            k if merged(k, &mut |_| {}) => Member::Merge,
                            InstKind::Load {
                                volatile: false,
                                atomic: None,
                                ..
                            } => Member::Load,
                            InstKind::Cast {
                                op: CastOp::PtrToInt,
                                v: p,
                            } if self
                                .ty_of(*p)
                                .is_some_and(|t| self.is_ptr(t) && self.as_wide(t, ty)) =>
                            {
                                Member::Bits
                            }
                            _ => {
                                self.spoil(at, m)?;
                                continue;
                            }
                        };
                        if self.add(i, kind, Some(at), m)?.1 && kind == Member::Merge {
                            grow_working(&mut stack, 1, &mut self.charged, m)?;
                            stack.push((i, ty));
                        }
                    }
                    Value::Const(c) => match constant_bits(self.e, self.layouts, c, ty) {
                        Some(p) => {
                            let s = Source::Bits {
                                ptr: Value::Const(p),
                                expr: Some(c),
                            };
                            grow_working(&mut self.consts, 1, &mut self.charged, m)?;
                            self.consts.push((at, s));
                        }
                        None => self.spoil(at, m)?,
                    },
                    _ => self.spoil(at, m)?,
                }
            }
        }
        if self.found.is_empty() {
            return Ok(());
        }
        // Every use: a merge's of the integers it reads, or an `inttoptr` to a pointer as wide,
        // which is a sink. Any other use of a member makes its web no web: every web the
        // instruction reads, so one that reads two (a compare of two words) spoils both.
        let mut observed: Vec<u32> = Vec::new();
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let merge = matches!(self.found.get(&id), Some((_, Member::Merge)));
            if merge && merged(&inst.kind, &mut |_| {}) {
                // Its operands were walked; a `select`'s condition is read otherwise.
                if let InstKind::Select {
                    c: Value::Inst(c), ..
                } = &inst.kind
                {
                    if let Some((i, _)) = self.found.get(c).copied() {
                        self.spoil(i, m)?;
                    }
                }
                continue;
            }
            if let InstKind::Cast {
                op: CastOp::IntToPtr,
                v: Value::Inst(x),
            } = &inst.kind
            {
                if let Some((i, _)) = self.found.get(x).copied() {
                    let wide = self
                        .ty_of(Value::Inst(*x))
                        .is_some_and(|t| self.as_wide(inst.ty, t));
                    if wide {
                        self.add(id, Member::Sink, Some(i), m)?;
                    } else {
                        self.spoil(i, m)?;
                    }
                    continue;
                }
            }
            let read = |v: Value| match v {
                Value::Inst(x) => match self.found.get(&x) {
                    Some(&(i, Member::Merge | Member::Load | Member::Bits)) => Some(i),
                    _ => None,
                },
                _ => None,
            };
            let mut n = 0usize;
            inst.kind
                .for_each_value(|v| n += usize::from(read(v).is_some()));
            observed.clear();
            grow_working(&mut observed, n, &mut self.charged, m)?;
            inst.kind.for_each_value(|v| observed.extend(read(v)));
            for &i in &observed {
                self.spoil(i, m)?;
            }
        }
        Ok(())
    }

    /// The webs that survive, numbered in the order of their first member.
    fn finish(&mut self, m: &mut Meter) -> Result<WordWebs, Error> {
        let Search {
            body,
            found,
            consts,
            bad,
            uf,
            charged,
            ..
        } = self;
        let mut spoiled: BTreeSet<u32> = BTreeSet::new();
        for &i in bad.iter() {
            m.tick(1)?;
            if spoiled.insert(uf.find(i, m)?) {
                m.charge(map_entry_bytes::<u32, ()>())?;
                *charged += map_entry_bytes::<u32, ()>();
            }
        }
        let mut number: BTreeMap<u32, u32> = BTreeMap::new();
        let mut webs = WordWebs::default();
        for (&id, &(i, kind)) in found.iter() {
            m.tick(1)?;
            let r = uf.find(i, m)?;
            if spoiled.contains(&r) {
                continue;
            }
            let next = u32::try_from(number.len()).map_err(|_| invariant("a web count"))?;
            let w = match number.get(&r) {
                Some(w) => *w,
                None => {
                    m.charge(map_entry_bytes::<u32, u32>())?;
                    *charged += map_entry_bytes::<u32, u32>();
                    number.insert(r, next);
                    next
                }
            };
            grow(&mut webs.members, 1, m)?;
            webs.members.push((id, w, kind));
            let inst = body
                .insts
                .get(id)
                .ok_or_else(|| invariant("a web member out of range"))?;
            let s = match (kind, &inst.kind) {
                (Member::Load, InstKind::Load { ptr, .. }) => Source::Element(*ptr),
                (
                    Member::Bits,
                    InstKind::Cast {
                        op: CastOp::PtrToInt,
                        v,
                    },
                ) => Source::Bits {
                    ptr: *v,
                    expr: None,
                },
                _ => continue,
            };
            grow(&mut webs.sources, 1, m)?;
            webs.sources.push((w, s));
        }
        for &(i, s) in consts.iter() {
            m.tick(1)?;
            if let Some(w) = number.get(&uf.find(i, m)?) {
                grow(&mut webs.sources, 1, m)?;
                webs.sources.push((*w, s));
            }
        }
        webs.sources.sort_unstable_by_key(|(w, _)| *w);
        Ok(webs)
    }
}

/// The constant pointer integer constant `c` of type `ty` holds the bits of: the operand of a
/// `ptrtoint` constant expression of a pointer as wide as `ty`.
fn constant_bits(e: &Entry, layouts: &TypeLayouts, c: ConstId, ty: TypeId) -> Option<ConstId> {
    let k = e.module.consts().get(c)?;
    let Const::Expr(ConstExpr::Cast {
        op: CastOp::PtrToInt,
        ops: [p],
    }) = &k.value
    else {
        return None;
    };
    let pt = e.module.consts().get(*p)?.ty;
    let n = layouts.store_size(pt);
    (matches!(e.module.types().get(pt), Some(Type::Ptr { .. }))
        && n.is_some()
        && n == layouts.store_size(ty))
    .then_some(*p)
}
