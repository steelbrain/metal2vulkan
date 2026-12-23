//! What a value's bound gains from the tests the program passed to reach where it is read: the
//! compares on the way from a block up to a join, each block of it entered by one edge
//! ([`Guards::facts`]).
//!
//! A compare names its operands' values at its own block, and the blocks below it on that way are
//! entered through it alone, so in every run that reaches one of them the compare held for the
//! same values.

use std::collections::BTreeMap;

use crate::air::ir::{BinOp, BlockId, InstId, InstKind, IntPredicate, Value};
use crate::lower::emit::EmitCx;
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::error::BResult;

use super::{both, int_bits, literal, negated, operand_ty, positive, swapped, value, Extent};

/// The most blocks one way up is followed.
const WAY: usize = 16;

/// A compare that held: `pred` of two values.
type Fact = (IntPredicate, Value, Value);

/// The one edge a block is entered by: the block it leaves, and the condition it takes with the
/// side it is.
#[derive(Clone, Copy, Debug)]
struct Entry {
    from: BlockId,
    test: Option<(Value, bool)>,
}

/// The entries of a function's blocks.
#[derive(Debug)]
pub(crate) struct Guards {
    /// Each block by its first instruction.
    blocks: BTreeMap<InstId, BlockId>,
    /// The blocks one edge enters, with it.
    entries: BTreeMap<BlockId, Entry>,
}

impl Guards {
    fn of(cx: &EmitCx<'_>) -> Guards {
        let (mut blocks, mut entries) = (BTreeMap::new(), BTreeMap::new());
        for (b, block) in cx.body.blocks.iter() {
            blocks.insert(block.start, b);
            let Some(last) = block.last().and_then(|i| cx.body.insts.get(i)) else {
                continue;
            };
            for (side, to) in last.kind.successors().enumerate() {
                let test = match &last.kind {
                    InstKind::CondBr { c, .. } => Some((*c, side == 0)),
                    _ => None,
                };
                entries
                    .entry(to)
                    .and_modify(|e| *e = None)
                    .or_insert(Some(Entry { from: b, test }));
            }
        }
        let entries = (entries.into_iter())
            .filter_map(|(b, e)| e.map(|e| (b, e)))
            .collect();
        Guards { blocks, entries }
    }

    /// The block that holds instruction `i`.
    fn block(&self, i: InstId) -> Option<BlockId> {
        self.blocks.range(..=i).next_back().map(|(_, b)| *b)
    }

    /// The compares that held in every run that reaches `at`.
    fn facts(&self, cx: &EmitCx<'_>, at: BlockId) -> Vec<Fact> {
        let (mut facts, mut at) = (Vec::new(), at);
        for _ in 0..WAY {
            let Some(entry) = self.entries.get(&at) else {
                break;
            };
            if let Some((c, side)) = entry.test {
                held(cx, c, side, &mut facts);
            }
            at = entry.from;
        }
        facts
    }
}

/// The compares `c` being `side` says held: `c`'s own, or each of a conjunction's.
fn held(cx: &EmitCx<'_>, c: Value, side: bool, facts: &mut Vec<Fact>) {
    let mut open = vec![c];
    while let Some(c) = open.pop() {
        let Value::Inst(i) = c else { continue };
        match cx.body.insts.get(i).map(|i| &i.kind) {
            Some(InstKind::ICmp { pred, a, b }) => {
                facts.push((if side { *pred } else { negated(*pred) }, *a, *b));
            }
            Some(InstKind::BinOp { op, a, b, .. })
                if *op == if side { BinOp::And } else { BinOp::Or } && open.len() < WAY =>
            {
                open.extend([*a, *b]);
            }
            _ => {}
        }
    }
}

/// The compares that held where instruction `i` runs.
fn facts_at(cx: &mut EmitCx<'_>, i: InstId) -> Vec<Fact> {
    if cx.extents.guards.is_none() {
        let guards = Guards::of(cx);
        cx.extents.guards = Some(guards);
    }
    let Some(guards) = &cx.extents.guards else {
        return Vec::new();
    };
    match guards.block(i) {
        Some(at) => guards.facts(cx, at),
        None => Vec::new(),
    }
}

/// The bound `e` of integer `v` where instruction `i` reads it: the least of `e` and what each
/// compare that held there leaves `v`.
pub(super) fn read(
    cx: &mut EmitCx<'_>,
    mb: &mut ModuleBuilder,
    v: Value,
    e: Option<Extent>,
    i: InstId,
    depth: u32,
) -> BResult<Option<Extent>> {
    use IntPredicate as P;
    if !matches!(v, Value::Inst(_) | Value::Arg(_)) {
        return Ok(e);
    }
    let mut e = e;
    for (pred, a, b) in facts_at(cx, i) {
        let (pred, other) = match (a == v, b == v) {
            (true, false) => (pred, b),
            (false, true) => (swapped(pred), a),
            _ => continue,
        };
        let signed = matches!(pred, P::Slt | P::Sle);
        if !(signed || matches!(pred, P::Ult | P::Ule | P::Eq)) {
            continue;
        }
        let Some(limit) = value(cx, mb, other, 0, depth)? else {
            continue;
        };
        // A signed test is the unsigned one where neither value is negative.
        let ty = operand_ty(cx, v).or_else(|| operand_ty(cx, other));
        let not_negative = |e: Extent| {
            ty.and_then(|ty| int_bits(cx, ty))
                .is_some_and(|bits| positive(e, bits))
        };
        if signed && !(not_negative(limit) && e.is_some_and(not_negative)) {
            continue;
        }
        let most = match pred {
            P::Ult | P::Slt => limit.below(),
            _ => Some(limit),
        };
        e = both(mb, e, most)?;
    }
    Ok(e)
}

/// Whether `a` is at least `b`, integers read as unsigned, in every run in which
/// instruction `i` runs: a compare of the two held, or one of `a` with a constant no less than
/// the constant `b`.
pub(super) fn at_least(
    cx: &mut EmitCx<'_>,
    a: Value,
    (b, least): (Option<Value>, Option<u64>),
    i: InstId,
) -> bool {
    use IntPredicate as P;
    facts_at(cx, i).into_iter().any(|(pred, x, y)| {
        let (pred, other) = match (x == a, y == a) {
            (true, false) => (pred, y),
            (false, true) => (swapped(pred), x),
            _ => return false,
        };
        if b == Some(other) {
            return matches!(pred, P::Uge | P::Ugt | P::Eq);
        }
        match (least, literal(cx, other, 0)) {
            (Some(least), Some(k)) => match pred {
                P::Uge | P::Eq => k >= least,
                P::Ugt => k >= least.saturating_sub(1),
                P::Ne => k == 0 && least <= 1,
                _ => false,
            },
            _ => false,
        }
    })
}
