//! A body under construction, for the passes that make several bodies one
//! ([`mod@super::recursion`], [`super::merge`]).

use std::collections::BTreeMap;

use super::rewrite::{filled, hold, invariant};
use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{BinOp, BlockId, Body, Const, Constant, Idx, Inst, InstId, InstKind, ModuleParts};
use crate::ir::{Sym, Type, TypeId, Value};

/// A body under construction: the old body's instructions under their own ids, then new ones,
/// and each block's instruction ids in order.
pub(super) struct Draft {
    pub insts: Vec<Inst>,
    pub blocks: Vec<Vec<u32>>,
    pub names: Vec<Option<Sym>>,
}

impl Draft {
    pub fn block(&mut self, m: &mut Meter, held: &mut usize) -> Result<BlockId, Error> {
        let b = BlockId::from_index(self.blocks.len()).ok_or_else(|| invariant("block ids"))?;
        let bytes = std::mem::size_of::<(Vec<u32>, Option<Sym>)>();
        hold(m, held, bytes)?;
        self.blocks.push(Vec::new());
        self.names.push(None);
        Ok(b)
    }

    pub fn place(
        &mut self,
        b: BlockId,
        id: u32,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        hold(m, held, std::mem::size_of::<u32>())?;
        self.blocks
            .get_mut(b.index())
            .ok_or_else(|| invariant("draft block"))?
            .push(id);
        Ok(())
    }

    /// A new instruction placed in no block yet.
    pub fn make(
        &mut self,
        ty: TypeId,
        kind: InstKind,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<u32, Error> {
        let id = u32::try_from(self.insts.len()).map_err(|_| invariant("instruction ids"))?;
        hold(m, held, std::mem::size_of::<Inst>() + kind.heap_bytes())?;
        self.insts.push(Inst { ty, kind });
        Ok(id)
    }

    pub fn push(
        &mut self,
        b: BlockId,
        ty: TypeId,
        kind: InstKind,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Value, Error> {
        let id = self.make(ty, kind, m, held)?;
        self.place(b, id, m, held)?;
        Ok(Value::Inst(InstId::new(id)))
    }
}

/// The most ways one switch back to a call chooses among; past this many, a switch chooses among
/// switches. The bound keeps answers right: a driver that lowers a switch to a chain
/// of tests nests each case in the one before it (Mesa's `nir_opt_loop` does), and llvmpipe drops,
/// without an error, what nests past 80. The structurizer holds a loop's exits to the same.
pub(super) const WAYS: usize = 16;

impl Draft {
    /// End block `at` by going to the one of `ways` whose position `v` holds, and for a position past
    /// them to `none`, or with no such block to the last of them (`v` is then always one of their
    /// positions, and a choice of two is one test): the block that leads to each.
    pub fn choose(
        &mut self,
        parts: &mut ModuleParts,
        (at, v, none): (BlockId, Value, Option<BlockId>),
        ways: &[BlockId],
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Vec<BlockId>, Error> {
        let i32t = parts.types.intern(Type::Int(32), m)?;
        let void = parts.types.intern(Type::Void, m)?;
        hold(m, held, ways.len() * std::mem::size_of::<(BlockId, u64)>())?;
        let mut from = Vec::with_capacity(ways.len());
        // The positions each way of this switch spans.
        let (mut span, mut bits) = (1usize, 0u64);
        while ways.len().div_ceil(span) > WAYS {
            span *= WAYS;
            bits += u64::from(WAYS.ilog2());
        }
        let mut key = v;
        let mut cases = Vec::with_capacity(ways.len().div_ceil(span));
        if span == 1 {
            cases.extend((0u64..).zip(ways.iter().copied()));
            from.extend(ways.iter().map(|_| at));
        } else {
            let bits = int(parts, i32t, bits, m)?;
            let mask = int(parts, i32t, span as u64 - 1, m)?;
            key = self.push(at, i32t, InstKind::bin(BinOp::LShr, v, bits), m, held)?;
            for (n, ways) in (0u64..).zip(ways.chunks(span)) {
                let group = self.block(m, held)?;
                let low = InstKind::bin(BinOp::And, v, mask);
                let low = self.push(group, i32t, low, m, held)?;
                from.extend(self.choose(parts, (group, low, none), ways, m, held)?);
                cases.push((n, group));
            }
        }
        let last = || cases.last().map(|&(_, b)| b);
        let default = (none.or_else(last)).ok_or_else(|| invariant("a choice of no way"))?;
        if none.is_none() {
            cases.pop();
        }
        let kind = match cases.is_empty() {
            true => InstKind::Br {
                dest: default,
                hints: None,
            },
            false => InstKind::Switch {
                v: key,
                default,
                cases: cases.into_boxed_slice(),
                hints: None,
            },
        };
        self.push(at, void, kind, m, held)?;
        Ok(from)
    }

    /// The draft as a body: the placed instructions in their blocks' order, each read of an
    /// instruction `replace` names a read of what it names.
    pub fn laid_out(
        self,
        replace: &BTreeMap<u32, Value>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Body, Error> {
        // Lay out: the final id of each placed instruction.
        let mut final_id: Vec<u32> = filled(m, held, self.insts.len(), u32::MAX)?;
        let mut next = 0u32;
        for block in &self.blocks {
            for &p in block {
                if let Some(slot) = final_id.get_mut(p as usize) {
                    *slot = next;
                    next += 1;
                }
            }
        }
        let resolve = |v: Value| -> Result<Value, Error> {
            let mut v = v;
            for _ in 0..=replace.len() {
                match v {
                    Value::Inst(i) => match replace.get(&i.raw()) {
                        Some(&r) => v = r,
                        None => {
                            let f = final_id
                                .get(i.index())
                                .copied()
                                .filter(|&f| f != u32::MAX)
                                .ok_or_else(|| invariant("a use of an instruction not placed"))?;
                            return Ok(Value::Inst(InstId::new(f)));
                        }
                    },
                    _ => return Ok(v),
                }
            }
            Err(invariant("replacements form a cycle"))
        };
        let mut out = Body::default();
        for (block, name) in self.blocks.iter().zip(&self.names) {
            let start = out.next_inst()?;
            for &p in block {
                let inst = self
                    .insts
                    .get(p as usize)
                    .ok_or_else(|| invariant("draft"))?;
                let mut kind = inst.kind.clone();
                kind.try_map_values(resolve)?;
                out.push_inst(Inst { ty: inst.ty, kind }, m)?;
            }
            out.push_block(start, *name, m)?;
        }
        Ok(out)
    }
}

/// The integer constant `v` of type `ty`.
pub(super) fn int(
    parts: &mut ModuleParts,
    ty: TypeId,
    v: u64,
    m: &mut Meter,
) -> Result<Value, Error> {
    let c = parts.consts.intern(
        Constant {
            ty,
            value: Const::Int(v),
        },
        m,
    )?;
    Ok(Value::Const(c))
}
