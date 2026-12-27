//! An element `k % n` whose quotient the compiler folded into another index.
//!
//! `scene.more[k % 3]` lies `8 * k - 24 * (k / 3)` bytes past `more`, and where 24 is the size of an
//! element of `items`, a member in front, Metal's compiler may write it (in a loop, at its default
//! setting) as `scene.items[4 - k / 3]` and `k` times eight bytes past that. Neither index stays inside
//! what it steps over, so the address names a member it does not lie in, or none.
//!
//! [`expand`] writes such an address as the constant bytes and the remainder it is, where a texture, a
//! sampler or an address is loaded through it: what an argument buffer's metadata says of a load is
//! found by the place it reads.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::gep::{self, Step};
use crate::ir::{BinOp, Body, CastOp, Const, Constant, FuncId, Idx, Inst, InstId, InstKind};
use crate::ir::{IntFlags, ModuleParts, Type, TypeId, TypeLayouts, Value};

use super::forward::layout_bytes;
use super::pieces::literal;
use super::rewrite::{expand as rebuild, filled, hold, invariant, push, scoped, Becomes};

/// The most `getelementptr`s one address is read through, and the most steps one index is taken apart
/// in.
const STEPS: usize = 8;

/// An address: `past` bytes from `base`, then `size` bytes for each of `k % n`, a number of type `ty`
/// extended to 64 bits as `extended` says, and as many of its own for each of the other indices.
struct Sum {
    base: Value,
    past: i64,
    size: u64,
    k: Value,
    n: Value,
    ty: TypeId,
    extended: Extended,
    others: Vec<(Value, u64)>,
}

/// How an index of 64 bits is made of a number.
#[derive(Clone, Copy)]
enum Extended {
    /// It is the number, whose remainder this operator takes.
    Not(BinOp),
    Zero,
    Sign,
}

impl Extended {
    /// Whether `o` extends a number alike.
    fn as_wide(self, o: Extended) -> bool {
        matches!(
            (self, o),
            (Extended::Not(_), Extended::Not(_))
                | (Extended::Zero, Extended::Zero)
                | (Extended::Sign, Extended::Sign)
        )
    }
}

/// `past + times * value`, `value` extended to 64 bits, modulo 2 to the 64.
#[derive(Clone, Copy)]
struct Term {
    past: i64,
    times: i64,
    value: Value,
    extended: Extended,
}

/// Write each such address in the body of entry `func` as what it is (module docs).
pub(super) fn expand(parts: &mut ModuleParts, func: FuncId, m: &mut Meter) -> Result<(), Error> {
    scoped(m, |m, held| {
        let found = remainders(parts, func, m, held)?;
        if found.is_empty() {
            return Ok(());
        }
        let index = parts.types.intern(Type::Int(64), m)?;
        let byte = parts.types.intern(Type::Int(8), m)?;
        // Each sum with its constant, and the types that step over its other multiples.
        let mut made = Vec::with_capacity(found.len());
        for (id, sum) in found {
            let past = Constant {
                ty: index,
                value: Const::Int(sum.past as u64),
            };
            let past = Value::Const(parts.consts.intern(past, m)?);
            let mut steps = Vec::with_capacity(1 + sum.others.len());
            for len in std::iter::once(sum.size).chain(sum.others.iter().map(|(_, size)| *size)) {
                steps.push(parts.types.intern(Type::Array { elem: byte, len }, m)?);
            }
            made.push((id, sum, past, steps));
        }
        let body = rebuild(
            body(parts, func)?,
            &mut (),
            |(), out, (id, inst), renamed, m| {
                let at = made.binary_search_by_key(&id, |(id, ..)| *id);
                let Some((_, sum, past, steps)) = at.ok().and_then(|at| made.get(at)) else {
                    return Ok(Becomes::Itself);
                };
                let mut put = |ty: TypeId, kind: InstKind| {
                    out.push_inst(Inst { ty, kind }, m).map(Value::Inst)
                };
                let (op, wide) = match sum.extended {
                    Extended::Sign => (BinOp::SRem, Some(CastOp::SExt)),
                    Extended::Zero => (BinOp::URem, Some(CastOp::ZExt)),
                    Extended::Not(op) => (op, None),
                };
                let k = put(sum.ty, InstKind::bin(op, renamed.value(sum.k), sum.n))?;
                let k = match wide {
                    Some(op) => put(index, InstKind::Cast { op, v: k })?,
                    None => k,
                };
                let others = sum.others.iter().map(|(v, _)| renamed.value(*v));
                let by = [*past, k].into_iter().chain(others);
                let mut base = renamed.value(sum.base);
                for (src_ty, by) in std::iter::once(&byte).chain(steps).zip(by) {
                    let kind = InstKind::Gep {
                        src_ty: *src_ty,
                        base,
                        indices: Box::new([by]),
                        inbounds: false,
                    };
                    base = put(inst.ty, kind)?;
                }
                Ok(Becomes::Value(base))
            },
            m,
        )?;
        let f = (parts.funcs.get_mut(func)).ok_or_else(|| invariant("entry out of range"))?;
        f.set_body(body, m);
        Ok(())
    })
}

/// The body of entry `func`.
fn body(parts: &ModuleParts, func: FuncId) -> Result<&Body, Error> {
    (parts.funcs.get(func))
        .and_then(|f| f.body.as_deref())
        .ok_or_else(|| invariant("the entry has no body"))
}

/// The addresses to write anew, in order.
fn remainders(
    parts: &ModuleParts,
    func: FuncId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<(InstId, Sum)>, Error> {
    let body = body(parts, func)?;
    let divides = |inst: &Inst| {
        let op = match &inst.kind {
            InstKind::BinOp { op, b, .. } => literal(parts, *b).map(|_| *op),
            _ => None,
        };
        matches!(op, Some(BinOp::UDiv | BinOp::SDiv))
    };
    m.tick(u32::try_from(body.insts.len()).unwrap_or(u32::MAX))?;
    let mut found = Vec::new();
    if !body.insts.values().any(divides) {
        return Ok(found);
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    *held += layout_bytes(parts);
    let through = through(body, parts, m, held)?;
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let gep = matches!(inst.kind, InstKind::Gep { .. });
        if !gep || through.get(id.index()) != Some(&true) {
            continue;
        }
        if let Some(sum) = remainder(body, parts, &layouts, id, m)? {
            hold(m, held, 2 * std::mem::size_of::<(InstId, Sum)>())?;
            found.push((id, sum));
        }
    }
    Ok(found)
}

/// The instructions of `body` a texture, a sampler or an address may be loaded through.
fn through(
    body: &Body,
    parts: &ModuleParts,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<bool>, Error> {
    let mut through = filled(m, held, body.insts.len(), false)?;
    let mut pending: Vec<Value> = Vec::new();
    for inst in body.insts.values() {
        m.tick(1)?;
        if let InstKind::Load { ptr, .. } = &inst.kind {
            // One may be moved as the integer of its bits.
            if matches!(
                parts.types.get(inst.ty),
                Some(Type::Ptr { .. } | Type::Int(64))
            ) {
                push(&mut pending, *ptr, m, held)?;
            }
        }
    }
    while let Some(v) = pending.pop() {
        m.tick(1)?;
        let Value::Inst(id) = v else { continue };
        match through.get_mut(id.index()) {
            Some(seen) if !*seen => *seen = true,
            _ => continue,
        }
        match body.insts.get(id).map(|inst| &inst.kind) {
            Some(
                InstKind::Gep { base: v, .. } | InstKind::Cast { v, .. } | InstKind::Freeze(v),
            ) => {
                push(&mut pending, *v, m, held)?;
            }
            Some(InstKind::Select { t, f, .. }) => {
                push(&mut pending, *t, m, held)?;
                push(&mut pending, *f, m, held)?;
            }
            Some(InstKind::Phi { incoming, .. }) => {
                for (v, _) in incoming {
                    push(&mut pending, *v, m, held)?;
                }
            }
            _ => {}
        }
    }
    Ok(through)
}

/// The address `getelementptr` `at` makes, where it holds `size * k` and, in another index, `- size * n *
/// (k / n)`: `size * (k % n)`. `None` where it holds no such pair.
fn remainder(
    body: &Body,
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    at: InstId,
    m: &mut Meter,
) -> Result<Option<Sum>, Error> {
    let (mut base, mut past) = (Value::Inst(at), 0i64);
    let mut terms: Vec<Term> = Vec::new();
    for _ in 0..STEPS {
        m.tick(1)?;
        let Value::Inst(id) = base else { break };
        let (src_ty, from, indices) = match body.insts.get(id).map(|inst| &inst.kind) {
            Some(InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            }) => (*src_ty, *base, indices),
            Some(InstKind::Cast {
                op: CastOp::Bitcast,
                v,
            }) => {
                base = *v;
                continue;
            }
            _ => break,
        };
        for step in gep::steps((&parts.types, &parts.consts), layouts, src_ty, indices) {
            let (index, konst, elem) = match step {
                Some(Step::Field(offset)) => {
                    past = past.wrapping_add(offset as i64);
                    continue;
                }
                Some(Step::Elements {
                    index, konst, elem, ..
                }) => (index, konst, elem),
                None => return Ok(None),
            };
            let Some(times) = layouts.alloc_size(elem).and_then(|n| i64::try_from(n).ok()) else {
                return Ok(None);
            };
            match konst {
                Some(k) => past = past.wrapping_add(k.wrapping_mul(times)),
                None if times == 0 => {}
                None => {
                    // `getelementptr` extends a narrower index by its sign.
                    let bits = match index {
                        Value::Inst(id) => {
                            body.insts.get(id).and_then(|i| parts.types.int_bits(i.ty))
                        }
                        _ => None,
                    };
                    terms.push(Term {
                        past: 0,
                        times,
                        value: index,
                        extended: match bits {
                            Some(64) => Extended::Not(BinOp::URem),
                            _ => Extended::Sign,
                        },
                    });
                }
            }
        }
        base = from;
    }
    for (i, term) in terms.iter().enumerate() {
        let divided = stages(body, parts, *term).find_map(|t| quotient(body, parts, t));
        let Some((of, k, n, ty)) = divided else {
            continue;
        };
        let Some(by) = parts.consts.signed_int(&parts.types, n) else {
            continue;
        };
        for (j, term) in terms.iter().enumerate().filter(|(j, _)| *j != i) {
            m.tick(1)?;
            let whole = stages(body, parts, *term).find(|t| {
                let same = t.value == k && t.extended.as_wide(of.extended);
                same && t.times > 0 && t.times.checked_mul(by) == of.times.checked_neg()
            });
            let Some(whole) = whole else { continue };
            let others = (terms.iter().enumerate()).filter(|(o, _)| *o != i && *o != j);
            return Ok(Some(Sum {
                base,
                past: past.wrapping_add(of.past).wrapping_add(whole.past),
                size: whole.times.unsigned_abs(),
                k,
                n,
                ty,
                extended: of.extended,
                others: others
                    .map(|(_, o)| (o.value, o.times.unsigned_abs()))
                    .collect(),
            }));
        }
    }
    Ok(None)
}

/// `term`, and what it is as its index is taken apart, a step at a time.
fn stages<'a>(
    body: &'a Body,
    parts: &'a ModuleParts,
    term: Term,
) -> impl Iterator<Item = Term> + 'a {
    std::iter::successors(Some(term), |term| apart(body, parts, *term)).take(STEPS)
}

/// `term` with the last operation of its value taken out of it: an extension, or a sum with a constant or
/// a product by one, which does not leave the number's own width.
fn apart(body: &Body, parts: &ModuleParts, term: Term) -> Option<Term> {
    let Value::Inst(id) = term.value else {
        return None;
    };
    let (op, a, b, flags) = match &body.insts.get(id)?.kind {
        InstKind::Cast { op, v } if matches!(term.extended, Extended::Not(_)) => {
            let extended = match op {
                CastOp::ZExt => Extended::Zero,
                CastOp::SExt => Extended::Sign,
                _ => return None,
            };
            return Some(Term {
                value: *v,
                extended,
                ..term
            });
        }
        InstKind::BinOp {
            op, a, b, flags, ..
        } => (*op, *a, *b, *flags),
        _ => return None,
    };
    let exact = match term.extended {
        Extended::Not(_) => true,
        Extended::Zero => flags.contains(IntFlags::NUW),
        Extended::Sign => flags.contains(IntFlags::NSW),
    };
    let konst = |v: Value| match term.extended {
        Extended::Zero => (parts.consts.int(&parts.types, v)).and_then(|k| i64::try_from(k).ok()),
        _ => parts.consts.signed_int(&parts.types, v),
    };
    let (value, past, times) = match (op, konst(a), konst(b)) {
        _ if !exact => return None,
        (BinOp::Add, _, Some(k)) => (a, k, 1),
        (BinOp::Sub, _, Some(k)) => (a, k.checked_neg()?, 1),
        (BinOp::Sub, Some(k), _) => (b, k, -1),
        (BinOp::Mul, _, Some(k)) => (a, 0, k),
        (BinOp::Shl, _, Some(k)) if (0..32).contains(&k) => (a, 0, 1 << k),
        _ => return None,
    };
    Some(Term {
        past: term.past.wrapping_add(term.times.wrapping_mul(past)),
        times: term.times.checked_mul(times)?,
        value,
        extended: term.extended,
    })
}

/// Of a term whose value is `k / n`: itself, `k`, `n` and their type.
fn quotient(body: &Body, parts: &ModuleParts, term: Term) -> Option<(Term, Value, Value, TypeId)> {
    let Value::Inst(id) = term.value else {
        return None;
    };
    let inst = body.insts.get(id)?;
    let InstKind::BinOp { op, a, b, .. } = &inst.kind else {
        return None;
    };
    let extended = match (op, term.extended) {
        (BinOp::UDiv, Extended::Not(_)) => Extended::Not(BinOp::URem),
        (BinOp::SDiv, Extended::Not(_)) => Extended::Not(BinOp::SRem),
        (BinOp::UDiv, Extended::Zero) | (BinOp::SDiv, Extended::Sign) => term.extended,
        _ => return None,
    };
    parts
        .consts
        .signed_int(&parts.types, *b)
        .filter(|n| *n > 0)?;
    Some((Term { extended, ..term }, *a, *b, inst.ty))
}
