//! Rebuilding a function body after a canon pass decided what survives.
//!
//! Every canon pass reads a verified body, records its decisions in a [`BodyEdit`], and has
//! [`apply`] make the body what they describe: deleted instructions have their uses replaced
//! (transitively) or have none that survives, dropped blocks disappear with the branch edges into
//! them, and every PHI keeps exactly one entry per remaining predecessor edge. Block and
//! instruction ids are dense in the old layout order again, ready for [`Module::new`] to verify.
//! The body is changed where it lies; [`rebuilt`] leaves the one it reads and answers a new one. A
//! pass that replaces an instruction by several builds its body with [`expand`], and one that makes
//! instructions of its own, PHIs among them, with [`grown`].
//!
//! [`Module::new`]: crate::ir::Module::new

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::budget::Meter;
pub(super) use crate::error::invariant;
use crate::error::Error;
use crate::ir::{
    Arena, Block, BlockId, Body, Call, Callee, ConstId, FastMath, FuncId, Idx, Inst, InstId,
    InstKind,
};
use crate::ir::{ModuleParts, Param, Type, TypeId, Value};

use super::sccp::is_pure;

/// What a pass keeps, deletes, and rewrites in one body.
#[derive(Debug)]
pub(super) struct BodyEdit {
    /// Per instruction: `Some(v)` deletes it and replaces its uses by `v`, which may itself name a
    /// deleted instruction (resolved transitively).
    pub replace: Vec<Option<Value>>,
    /// Instructions replaced by a new operation (a branch whose condition folded).
    pub rewrite: BTreeMap<InstId, InstKind>,
    /// Per block: whether it survives.
    pub keep: Vec<bool>,
    /// Per instruction: deleted with no replacement, because nothing that survives uses it (a
    /// surviving use is an invariant failure).
    pub delete: Vec<bool>,
    /// Instructions moved to another block, each placed after that block's PHIs in the old layout
    /// order. The pass guarantees that every operand still dominates the new place and that the
    /// new place dominates every use.
    pub moved: BTreeMap<InstId, BlockId>,
    /// Instructions whose rewritten operation (`rewrite`) has another type than the old one.
    pub retype: BTreeMap<InstId, TypeId>,
}

impl BodyEdit {
    /// An edit of `body` that keeps everything, with its tables charged to `held`.
    pub fn keep_all(body: &Body, m: &mut Meter, held: &mut usize) -> Result<BodyEdit, Error> {
        Ok(BodyEdit {
            replace: filled(m, held, body.insts.len(), None)?,
            rewrite: BTreeMap::new(),
            keep: filled(m, held, body.blocks.len(), true)?,
            delete: filled(m, held, body.insts.len(), false)?,
            moved: BTreeMap::new(),
            retype: BTreeMap::new(),
        })
    }

    /// Whether the edit changes nothing: the body it describes is the one it read.
    pub fn keeps_all(&self) -> bool {
        self.rewrite.is_empty()
            && self.moved.is_empty()
            && self.retype.is_empty()
            && !self.keep.contains(&false)
            && !self.delete.contains(&true)
            && self.replace.iter().all(Option::is_none)
    }

    /// Whether block `b` survives.
    fn keeps(&self, b: BlockId) -> bool {
        self.keep.get(b.index()).copied().unwrap_or(false)
    }

    /// Whether an edge may go: the edges are the old ones where no block goes and no terminator or
    /// PHI changes.
    fn changes_edges(&self) -> bool {
        let edges = |kind: &InstKind| kind.is_terminator() || matches!(kind, InstKind::Phi { .. });
        self.keep.contains(&false) || self.rewrite.values().any(edges)
    }

    /// Delete `i`, replacing its uses by `v`.
    pub fn replace(&mut self, i: InstId, v: Value) {
        if let Some(slot) = self.replace.get_mut(i.index()) {
            *slot = Some(v);
        }
    }

    /// Delete `i`, which nothing that survives uses.
    pub fn delete(&mut self, i: InstId) {
        if let Some(slot) = self.delete.get_mut(i.index()) {
            *slot = true;
        }
    }
}

/// The parameter types of the entry `func`.
pub(super) fn entry_params(parts: &ModuleParts, func: FuncId) -> Result<&[TypeId], Error> {
    parts
        .params(func)
        .ok_or_else(|| invariant("the entry's type is not a function"))
}

/// Append parameters of types `tys` to entry `func`, returning the first one's index: its function
/// type gains them after its own, and its parameter list as many plain parameters. A pass that
/// adds a built-in the entry reads (`matmul2d`'s lanes; a global built-in) states their bindings in
/// the entry point.
pub(super) fn append_params(
    parts: &mut ModuleParts,
    func: FuncId,
    tys: &[TypeId],
    m: &mut Meter,
) -> Result<u32, Error> {
    let f = parts
        .funcs
        .get(func)
        .ok_or_else(|| invariant("entry out of range"))?;
    let Some(Type::Function {
        ret,
        params,
        vararg,
    }) = parts.types.get(f.ty)
    else {
        return Err(invariant("the entry's type is not a function"));
    };
    let (ret, vararg) = (*ret, *vararg);
    let mut ps = params.to_vec();
    let n = u32::try_from(ps.len()).map_err(|_| invariant("entry parameters"))?;
    ps.extend_from_slice(tys);
    let ty = parts.types.intern(
        Type::Function {
            ret,
            params: ps.into(),
            vararg,
        },
        m,
    )?;
    let f = parts
        .funcs
        .get_mut(func)
        .ok_or_else(|| invariant("entry out of range"))?;
    f.ty = ty;
    let mut params = f.params.to_vec();
    m.charge(tys.len() * std::mem::size_of::<Param>())?;
    params.extend(tys.iter().map(|_| Param::default()));
    f.params = params.into_boxed_slice();
    Ok(n)
}

/// Charge `bytes` to the ledger, recorded in `held` so the pass can return them ([`scoped`]).
pub(super) fn hold(m: &mut Meter, held: &mut usize, bytes: usize) -> Result<(), Error> {
    m.charge(bytes)?;
    *held = held.saturating_add(bytes);
    Ok(())
}

/// A vector of `n` copies of `v`, charged to the ledger and recorded in `held` so the pass can
/// return it when the vector is dropped.
pub(super) fn filled<T: Clone>(
    m: &mut Meter,
    held: &mut usize,
    n: usize,
    v: T,
) -> Result<Vec<T>, Error> {
    let mut out = Vec::new();
    m.reserve_exact(&mut out, n)?;
    *held = held.saturating_add(n.saturating_mul(std::mem::size_of::<T>()));
    out.resize(n, v);
    Ok(out)
}

/// Push `x` onto `v`, its growth charged to `m` and counted in `held` (`Meter::grow`).
pub(super) fn push<T>(v: &mut Vec<T>, x: T, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
    let added = if v.len() < v.capacity() {
        0
    } else {
        (v.len() + 1).max(v.capacity() * 2).max(4) - v.capacity()
    };
    m.grow(v, 1)?;
    *held += added * std::mem::size_of::<T>();
    v.push(x);
    Ok(())
}

/// Run `f` with a counter of temporary ledger bytes, and return them to the ledger afterwards,
/// whether `f` succeeded or not.
pub(super) fn scoped<R>(
    m: &mut Meter,
    f: impl FnOnce(&mut Meter, &mut usize) -> Result<R, Error>,
) -> Result<R, Error> {
    let mut held = 0usize;
    let r = f(m, &mut held);
    m.release(held);
    r
}

/// Unmark, among the instructions of `body` that `gone` marks, every one that an instruction that
/// stays reads, directly or through others, so no use that stays names one that goes. `reads` hands
/// on the values an instruction that stays reads.
pub(super) fn keep_read(
    body: &Body,
    gone: &mut [bool],
    reads: impl Fn(InstId, &InstKind, &mut dyn FnMut(Value)),
    m: &mut Meter,
) -> Result<(), Error> {
    scoped(m, |m, held| {
        m.hold::<InstId>(held, body.insts.len())?;
        let goes = |gone: &[bool], i: InstId| gone.get(i.index()).copied().unwrap_or(false);
        let mut work: Vec<InstId> = body.insts.ids().filter(|&i| !goes(gone, i)).collect();
        while let Some(id) = work.pop() {
            m.tick(1)?;
            let Some(inst) = body.insts.get(id) else {
                continue;
            };
            reads(id, &inst.kind, &mut |v| {
                let Value::Inst(j) = v else { return };
                if let Some(g) = gone.get_mut(j.index()).filter(|g| **g) {
                    *g = false;
                    work.push(j);
                }
            });
        }
        Ok(())
    })
}

/// The instructions of `body` that compute a value ([`is_pure`]) no instruction with an effect
/// reads, directly or through others: a counter or an address whose uses were folded, which the
/// deletion of unobserved code removes later.
pub(super) fn unread_values(
    body: &Body,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<bool>, Error> {
    let mut unread = filled(m, held, body.insts.len(), false)?;
    for (slot, inst) in unread.iter_mut().zip(body.insts.values()) {
        *slot = is_pure(&inst.kind);
    }
    keep_read(
        body,
        &mut unread,
        |_, kind, read| kind.for_each_value(read),
        m,
    )?;
    Ok(unread)
}

/// Make `body` the one `edit` describes. `cmap` renames constant operands (identity for most
/// passes). The instructions that stay are changed where they lie, so no second body is held or
/// freed: the arenas keep their capacity, and the ledger follows what the body holds.
pub(super) fn apply(
    body: &mut Body,
    edit: &BodyEdit,
    cmap: &dyn Fn(ConstId) -> ConstId,
    m: &mut Meter,
) -> Result<(), Error> {
    scoped(m, |m, held| apply_in(body, edit, cmap, m, held))
}

/// The body [`apply`] makes of `body`, which stays: another holds it, or the pass reads it again.
/// Only what the edit keeps is copied.
pub(super) fn rebuilt(
    body: &Body,
    edit: &BodyEdit,
    cmap: &dyn Fn(ConstId) -> ConstId,
    m: &mut Meter,
) -> Result<Body, Error> {
    scoped(m, |m, held| {
        let places = Places::of(body, edit, m, held)?;
        let mut out = Body::with_capacity(places.kept, places.runs.len(), m)?;
        for (b, block) in body.blocks.iter().filter(|&(b, _)| edit.keeps(b)) {
            let start = out.next_inst()?;
            for i in placed(body, block, b, edit).filter(|&i| places.stays(i)) {
                m.tick(1)?;
                let inst = (body.insts.get(i)).ok_or_else(|| invariant("instruction ids"))?;
                let mut inst = Inst {
                    ty: inst.ty,
                    kind: edit.rewrite.get(&i).unwrap_or(&inst.kind).clone(),
                };
                places.rename(i, &mut inst, cmap)?;
                out.push_inst(inst, m)?;
            }
            out.push_block(start, block.name, m)?;
        }
        if edit.changes_edges() {
            let before = out.footprint();
            fix_phis(&mut out, m, held)?;
            m.release(before.saturating_sub(out.footprint()));
        }
        Ok(out)
    })
}

/// A copy of `body`, charged to the ledger before it is made: its arenas hold exactly its
/// instructions and blocks, as a clone's do, and each instruction its payload.
pub(super) fn copied(body: &Body, m: &mut Meter) -> Result<Body, Error> {
    let slots = (body.insts.len())
        .saturating_mul(std::mem::size_of::<Inst>())
        .saturating_add((body.blocks.len()).saturating_mul(std::mem::size_of::<Block>()));
    let payload = body
        .insts
        .values()
        .fold(0usize, |sum, i| sum.saturating_add(i.kind.heap_bytes()));
    m.tick(u32::try_from(body.insts.len()).unwrap_or(u32::MAX))?;
    m.charge(slots.saturating_add(payload))?;
    Ok(body.clone())
}

/// Where an edit puts what it keeps of a body: the new ids, dense in the old layout order.
struct Places<'e> {
    edit: &'e BodyEdit,
    blocks: Vec<Option<BlockId>>,
    insts: Vec<Option<InstId>>,
    /// Each kept block's instructions, by their new ids.
    runs: Vec<(InstId, InstId)>,
    /// How many instructions stay.
    kept: usize,
}

impl<'e> Places<'e> {
    fn of(
        body: &Body,
        edit: &'e BodyEdit,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Places<'e>, Error> {
        if edit.replace.len() != body.insts.len()
            || edit.delete.len() != body.insts.len()
            || edit.keep.len() != body.blocks.len()
        {
            return Err(invariant("body edit does not match its body"));
        }
        let mut blocks: Vec<Option<BlockId>> = filled(m, held, body.blocks.len(), None)?;
        let mut insts: Vec<Option<InstId>> = filled(m, held, body.insts.len(), None)?;
        m.hold::<(InstId, InstId)>(held, body.blocks.len())?;
        let mut runs: Vec<(InstId, InstId)> = Vec::with_capacity(body.blocks.len());
        let mut ni = 0u32;
        for (b, block) in body.blocks.iter() {
            m.tick(1)?;
            if !edit.keeps(b) {
                continue;
            }
            if let Some(slot) = blocks.get_mut(b.index()) {
                *slot = BlockId::from_index(runs.len());
            }
            let start = InstId::new(ni);
            for i in placed(body, block, b, edit) {
                let deleted = edit.delete.get(i.index()).copied().unwrap_or(true);
                if !deleted && edit.replace.get(i.index()).is_some_and(Option::is_none) {
                    if let Some(slot) = insts.get_mut(i.index()) {
                        *slot = Some(InstId::new(ni));
                        ni += 1;
                    }
                }
            }
            runs.push((start, InstId::new(ni)));
        }
        if blocks.first().copied().flatten() != Some(BlockId::new(0)) {
            return Err(invariant("a body edit dropped the entry block"));
        }
        Ok(Places {
            edit,
            blocks,
            insts,
            runs,
            kept: ni as usize,
        })
    }

    fn stays(&self, i: InstId) -> bool {
        self.inst(i).is_some()
    }

    fn inst(&self, i: InstId) -> Option<InstId> {
        self.insts.get(i.index()).copied().flatten()
    }

    fn block(&self, b: BlockId) -> Option<BlockId> {
        self.blocks.get(b.index()).copied().flatten()
    }

    /// What names `v` in the new body.
    fn value(&self, v: Value, cmap: &dyn Fn(ConstId) -> ConstId) -> Result<Value, Error> {
        let mut v = v;
        for _ in 0..=self.insts.len() {
            match v {
                Value::Inst(i) => match self.edit.replace.get(i.index()).copied().flatten() {
                    Some(next) => v = next,
                    None => {
                        let id = self
                            .inst(i)
                            .ok_or_else(|| invariant("a use of a deleted instruction survives"))?;
                        return Ok(Value::Inst(id));
                    }
                },
                Value::Const(c) => return Ok(Value::Const(cmap(c))),
                Value::Arg(_) => return Ok(v),
            }
        }
        Err(invariant("instruction replacements form a cycle"))
    }

    /// Make `inst`, what old instruction `i` is now, one of the new body.
    fn rename(
        &self,
        i: InstId,
        inst: &mut Inst,
        cmap: &dyn Fn(ConstId) -> ConstId,
    ) -> Result<(), Error> {
        if let Some(&ty) = self.edit.retype.get(&i) {
            inst.ty = ty;
        }
        // Blocks first: a PHI entry from a dropped block goes with its block, and its value
        // (which may be defined only in that block) is never mapped.
        map_targets(&mut inst.kind, &|b| self.block(b))?;
        inst.kind.try_map_values(|v| self.value(v, cmap))
    }
}

fn apply_in(
    body: &mut Body,
    edit: &BodyEdit,
    cmap: &dyn Fn(ConstId) -> ConstId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    let before = body.footprint();
    let places = Places::of(body, edit, m, held)?;
    for (i, inst) in (0..).map(InstId::new).zip(body.insts.values_mut()) {
        m.tick(1)?;
        if !places.stays(i) {
            continue;
        }
        if let Some(kind) = edit.rewrite.get(&i) {
            inst.kind = kind.clone();
        }
        places.rename(i, inst, cmap)?;
    }
    body.insts.retain(|i| places.stays(i));
    if !edit.moved.is_empty() {
        m.hold::<usize>(held, body.insts.len())?;
        let mut to: Vec<usize> = places.insts.iter().flatten().map(|i| i.index()).collect();
        put(&mut body.insts, &mut to);
    }
    body.blocks.retain(|b| places.block(b).is_some());
    for (block, &(start, end)) in body.blocks.values_mut().zip(&places.runs) {
        (block.start, block.end) = (start, end);
    }
    if edit.changes_edges() {
        fix_phis(body, m, held)?;
    }
    let after = body.footprint();
    m.release(before.saturating_sub(after));
    m.charge(after.saturating_sub(before))
}

/// Put each of `insts` at its place in `to`, a permutation, which this leaves in order.
fn put(insts: &mut Arena<InstId, Inst>, to: &mut [usize]) {
    for at in 0..to.len() {
        while let Some(&place) = to.get(at).filter(|&&place| place != at) {
            insts.swap(at, place);
            to.swap(at, place);
        }
    }
}

/// What an instruction of a body became in the body [`expand`] builds from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Becomes {
    /// Itself, with its operands renamed.
    Itself,
    /// This value: an instruction built in its place, or a constant. An operand of its own that is
    /// not built yet is refused at a use of the instruction.
    Value(Value),
    /// What was built in its place, if anything, has no value, and nothing that stays uses it.
    Nothing,
}

/// The bit that marks an old id in the new body: what it names was not built yet when the
/// instruction that names it was. No body is long enough for an id of its own to have it.
pub(super) const UNBUILT: u32 = 1 << 31;

/// Point each direct or indirect call in the body of function `f` for which `to` names a function
/// at that function.
pub(super) fn retarget(
    parts: &mut ModuleParts,
    f: FuncId,
    to: impl Fn(&ModuleParts, &Call) -> Option<FuncId>,
    m: &mut Meter,
) -> Result<(), Error> {
    let Some(body) = parts.funcs.get(f).and_then(|f| f.body.as_ref()) else {
        return Ok(());
    };
    let mut calls = Vec::new();
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        if let InstKind::Call(call) = &inst.kind {
            calls.extend(to(parts, call).map(|target| (i, target)));
        }
    }
    if calls.is_empty() {
        return Ok(());
    }
    let body = (parts.funcs.get_mut(f))
        .and_then(|f| f.body.as_mut())
        .map(Arc::make_mut)
        .ok_or_else(|| invariant("a function without its body"))?;
    for (i, target) in calls {
        if let Some(InstKind::Call(call)) = body.insts.get_mut(i).map(|i| &mut i.kind) {
            call.callee = Callee::Direct(target);
        }
    }
    Ok(())
}

/// The value each instruction of the old body has in the new one, `None` of one that is not built
/// yet or became nothing.
pub(super) struct Renamed(Vec<Option<Value>>);

impl Renamed {
    /// Of `body`, before any instruction is built. Its table is charged to `held`.
    pub fn new(body: &Body, m: &mut Meter, held: &mut usize) -> Result<Renamed, Error> {
        Ok(Renamed(filled(m, held, body.insts.len(), None)?))
    }

    /// Old instruction `i` is built, with value `v`.
    pub fn set(&mut self, i: InstId, v: Value) {
        if let Some(slot) = self.0.get_mut(i.index()) {
            *slot = Some(v);
        }
    }

    /// Old operand `v` in the new body. One that is not built yet (a PHI's entry, or the operand
    /// of a block laid before the one that defines it) is named by its old id, marked, which
    /// [`Renamed::fill`] replaces.
    pub fn value(&self, v: Value) -> Value {
        match v {
            Value::Inst(i) => (self.0.get(i.index()).copied().flatten())
                .unwrap_or(Value::Inst(InstId::new(i.raw() | UNBUILT))),
            other => other,
        }
    }

    /// A copy of `kind` with its operands renamed.
    pub fn kind(&self, kind: &InstKind) -> InstKind {
        let mut kind = kind.clone();
        kind.for_each_value_mut(|v| *v = self.value(*v));
        kind
    }

    /// Replace each marked operand of the finished body `out` by the value the old instruction got,
    /// and each instruction's marked blocks by `blocks`.
    pub fn fill(
        &self,
        out: &mut Body,
        blocks: impl Fn(&mut InstKind) -> Result<(), Error>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        if self.0.len().max(out.insts.len()) > UNBUILT as usize {
            return Err(invariant("instruction ids"));
        }
        for inst in out.insts.values_mut() {
            m.tick(1)?;
            blocks(&mut inst.kind)?;
            inst.kind.try_map_values(|v| match v {
                Value::Inst(i) if i.raw() & UNBUILT != 0 => {
                    let old = InstId::new(i.raw() ^ UNBUILT);
                    (self.0.get(old.index()).copied().flatten())
                        .filter(|v| !matches!(v, Value::Inst(i) if i.raw() & UNBUILT != 0))
                        .ok_or_else(|| invariant("a use of an instruction that has no value"))
                }
                other => Ok(other),
            })?;
        }
        Ok(())
    }
}

/// `body` with instructions replaced, each in its place, by several others, a constant or nothing.
///
/// `emit` builds the replacement of the instruction it is given from its renamed operands and says
/// what the instruction became, having built nothing for one that stays itself. `cx` is what it
/// changes beside the new body.
pub(super) fn expand<C: ?Sized>(
    body: &Body,
    cx: &mut C,
    emit: impl Fn(&mut C, &mut Body, (InstId, &Inst), &Renamed, &mut Meter) -> Result<Becomes, Error>,
    m: &mut Meter,
) -> Result<Body, Error> {
    scoped(m, |m, held| {
        let mut renamed = Renamed::new(body, m, held)?;
        let mut out = Body::default();
        for (_, block) in body.blocks.iter() {
            m.tick(1)?;
            let start = out.next_inst()?;
            for i in block.inst_ids() {
                m.tick(1)?;
                let inst = body
                    .insts
                    .get(i)
                    .ok_or_else(|| invariant("instruction out of range"))?;
                match emit(cx, &mut out, (i, inst), &renamed, m)? {
                    Becomes::Itself => {
                        let (ty, kind) = (inst.ty, renamed.kind(&inst.kind));
                        let same = out.push_inst(Inst { ty, kind }, m)?;
                        renamed.set(i, Value::Inst(same));
                    }
                    Becomes::Value(v) => renamed.set(i, v),
                    Becomes::Nothing => {}
                }
            }
            out.push_block(start, block.name, m)?;
        }
        renamed.fill(&mut out, |_| Ok(()), m)?;
        Ok(out)
    })
}

/// A change of a body that makes instructions beside replacing some ([`grown`]).
///
/// A new instruction is named as if it followed the body's own: the `n`-th made is instruction
/// `body.insts.len() + n`. So an operand, a replacement and another new instruction name old and
/// new ones alike.
pub(super) struct Growth {
    /// How many instructions the body has.
    own: usize,
    /// Per instruction, the body's own and then the new: `Some(v)` has its uses read `v`, which may
    /// itself name a replaced one, and leaves it out.
    replace: Vec<Option<Value>>,
    /// Per instruction of the body: it goes, and nothing that stays uses it.
    gone: Vec<bool>,
    /// The new instructions, each with its block, where the PHIs come first, before the block's
    /// own, and the others follow the block's PHIs, in the order they were made.
    made: Vec<(BlockId, Inst)>,
}

impl Growth {
    /// A change of `body` that keeps everything, with its tables charged to `held`.
    pub fn of(body: &Body, m: &mut Meter, held: &mut usize) -> Result<Growth, Error> {
        Ok(Growth {
            own: body.insts.len(),
            replace: filled(m, held, body.insts.len(), None)?,
            gone: filled(m, held, body.insts.len(), false)?,
            made: Vec::new(),
        })
    }

    /// Make `inst` in block `b`.
    pub fn make(
        &mut self,
        b: BlockId,
        inst: Inst,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<InstId, Error> {
        let id = InstId::from_index(self.replace.len());
        let id = id.ok_or_else(|| invariant("instruction ids"))?;
        m.hold::<u8>(held, inst.kind.heap_bytes())?;
        push(&mut self.replace, None, m, held)?;
        push(&mut self.made, (b, inst), m, held)?;
        Ok(id)
    }

    /// Take back the new instructions from number `from` on, which nothing names.
    pub fn unmake(&mut self, from: usize) {
        self.replace.truncate(from.max(self.own));
        self.made.truncate(from.saturating_sub(self.own));
    }

    /// New instruction `i`.
    pub fn made(&self, i: InstId) -> Option<&(BlockId, Inst)> {
        self.made.get(i.index().checked_sub(self.own)?)
    }

    /// The type of new instruction `v`.
    pub fn made_ty(&self, v: Value) -> Option<TypeId> {
        match v {
            Value::Inst(i) => self.made(i).map(|(_, inst)| inst.ty),
            _ => None,
        }
    }

    /// The new instructions made so far, the first of them first.
    pub fn all_made(&self) -> std::ops::Range<usize> {
        self.own..self.replace.len()
    }

    /// Give new PHI `i` its entries.
    pub fn enter(
        &mut self,
        i: InstId,
        entries: Vec<(Value, BlockId)>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let n = i.index().checked_sub(self.own);
        let phi = n.and_then(|n| self.made.get_mut(n));
        let Some((_, inst)) = phi else {
            return Err(invariant("a new PHI that was not made"));
        };
        inst.kind = InstKind::Phi {
            incoming: entries.into(),
            fmf: FastMath::default(),
        };
        m.hold::<u8>(held, inst.kind.heap_bytes())
    }

    /// Read every use of `i` as `v`, and leave `i` out.
    pub fn replace(&mut self, i: InstId, v: Value) {
        if let Some(slot) = self.replace.get_mut(i.index()) {
            *slot = Some(v);
        }
    }

    /// Leave out `i`, an instruction of the body that nothing that stays uses.
    pub fn delete(&mut self, i: InstId) {
        if let Some(slot) = self.gone.get_mut(i.index()) {
            *slot = true;
        }
    }

    /// What a use of `v` reads.
    pub fn follow(&self, v: Value, m: &mut Meter) -> Result<Value, Error> {
        let mut v = v;
        while let Value::Inst(i) = v {
            m.tick(1)?;
            match self.replace.get(i.index()).copied().flatten() {
                Some(next) => v = next,
                None => break,
            }
        }
        Ok(v)
    }

    /// Whether `i` stays.
    pub fn stays(&self, i: InstId) -> bool {
        self.replace.get(i.index()).is_some_and(Option::is_none)
            && !self.gone.get(i.index()).copied().unwrap_or(false)
    }
}

/// The body `edit` makes of `body`: in each block its new PHIs, its own, its other new
/// instructions, and the rest of its own.
pub(super) fn grown(body: &Body, edit: &Growth, m: &mut Meter) -> Result<Body, Error> {
    let phi = |i: &Inst| matches!(i.kind, InstKind::Phi { .. });
    scoped(m, |m, held| {
        // The new instructions that stay by block, the PHIs of each first.
        let mut order: Vec<(BlockId, bool, InstId)> = Vec::new();
        for (n, (b, inst)) in edit.all_made().zip(&edit.made) {
            m.tick(1)?;
            let i = InstId::from_index(n).ok_or_else(|| invariant("instruction ids"))?;
            if edit.stays(i) {
                push(&mut order, (*b, !phi(inst), i), m, held)?;
            }
        }
        order.sort_unstable();
        m.hold::<InstId>(held, body.insts.len().saturating_add(order.len()))?;
        let mut all: Vec<InstId> = Vec::with_capacity(body.insts.len() + order.len());
        let mut ends: Vec<usize> = filled(m, held, body.blocks.len(), 0)?;
        let mut new = order.iter().peekable();
        for ((b, block), end) in body.blocks.iter().zip(&mut ends) {
            let own = |i: &InstId| body.insts.get(*i).is_some_and(phi);
            while let Some((_, _, i)) = new.next_if(|&&(at, other, _)| at == b && !other) {
                all.push(*i);
            }
            all.extend(block.inst_ids().filter(own).filter(|&i| edit.stays(i)));
            while let Some((_, _, i)) = new.next_if(|&&(at, _, _)| at == b) {
                all.push(*i);
            }
            let rest = block.inst_ids().filter(|i| !own(i));
            all.extend(rest.filter(|&i| edit.stays(i)));
            *end = all.len();
        }
        let mut names: Vec<Option<InstId>> = filled(m, held, edit.replace.len(), None)?;
        for (n, i) in all.iter().enumerate() {
            m.tick(1)?;
            if let Some(slot) = names.get_mut(i.index()) {
                *slot = InstId::from_index(n);
            }
        }
        let mut out = Body::with_capacity(all.len(), body.blocks.len(), m)?;
        let mut next = all.iter();
        for ((_, block), &end) in body.blocks.iter().zip(&ends) {
            let start = out.next_inst()?;
            for &i in next.by_ref().take(end.saturating_sub(start.index())) {
                m.tick(1)?;
                let inst = (body.insts.get(i)).or_else(|| edit.made(i).map(|(_, inst)| inst));
                let mut inst = inst.ok_or_else(|| invariant("instruction ids"))?.clone();
                inst.kind.try_map_values(|v| match edit.follow(v, m)? {
                    Value::Inst(i) => (names.get(i.index()).copied().flatten())
                        .map(Value::Inst)
                        .ok_or_else(|| invariant("a use of an instruction that goes")),
                    v => Ok(v),
                })?;
                out.push_inst(inst, m)?;
            }
            out.push_block(start, block.name, m)?;
        }
        Ok(out)
    })
}

/// The instructions block `b` (`block`) holds after `edit`'s moves, in order: its PHIs, the
/// instructions moved to it, then the rest of its own that stay.
fn placed<'a>(
    body: &'a Body,
    block: &'a Block,
    b: BlockId,
    edit: &'a BodyEdit,
) -> impl Iterator<Item = InstId> + 'a {
    let is_phi = move |i: &InstId| {
        body.insts
            .get(*i)
            .is_some_and(|n| matches!(n.kind, InstKind::Phi { .. }))
    };
    let stays = move |i: &InstId| !edit.moved.contains_key(i);
    let phis = block.inst_ids().filter(is_phi).filter(stays);
    let arrivals = edit
        .moved
        .iter()
        .filter(move |(_, &to)| to == b)
        .map(|(&i, _)| i);
    let rest = block.inst_ids().filter(move |i| !is_phi(i)).filter(stays);
    phis.chain(arrivals).chain(rest)
}

/// Rename the block operands of a terminator or PHI. PHI entries from dropped blocks are removed
/// here; a branch to a dropped block is an invariant failure (the pass must have rewritten it).
fn map_targets(
    kind: &mut InstKind,
    map_block: &dyn Fn(BlockId) -> Option<BlockId>,
) -> Result<(), Error> {
    if let InstKind::Phi { incoming, .. } = kind {
        if incoming.iter().any(|&(_, b)| map_block(b).is_none()) {
            let kept = incoming.iter().filter(|(_, b)| map_block(*b).is_some());
            *incoming = kept.copied().collect();
        }
        for (_, b) in incoming.iter_mut() {
            *b = map_block(*b).ok_or_else(|| invariant("a PHI entry of a dropped block"))?;
        }
    }
    kind.try_map_successors(|b| {
        map_block(b).ok_or_else(|| invariant("a branch to a dropped block"))
    })
}

/// Keep, for each PHI, one entry per remaining predecessor edge: an edge that a folded branch
/// removed takes its entry with it, and parallel edges keep as many entries as remain.
fn fix_phis(body: &mut Body, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
    let blocks = body.blocks.len();
    // The edges by the block they enter: the entries `from` of block `b` start at `start[b]`.
    let mut start = filled(m, held, blocks + 1, 0u32)?;
    let mut edges = 0usize;
    for b in body.blocks.ids() {
        for to in body.successors(b) {
            m.tick(1)?;
            edges += 1;
            if let Some(n) = start.get_mut(to.index()) {
                *n += 1;
            }
        }
    }
    let mut end = 0u32;
    for n in &mut start {
        end += *n;
        *n = end;
    }
    let mut from = filled(m, held, edges, BlockId::new(0))?;
    for b in body.blocks.ids() {
        for to in body.successors(b) {
            if let Some(n) = start.get_mut(to.index()) {
                *n -= 1;
                if let Some(slot) = from.get_mut(*n as usize) {
                    *slot = b;
                }
            }
        }
    }
    // Per block: how many edges from it enter the block at hand and have no entry yet in the PHI
    // at hand.
    let mut left = filled(m, held, blocks, 0u32)?;
    let count = |left: &mut [u32], p: BlockId, by: i32| {
        if let Some(n) = left.get_mut(p.index()) {
            *n = n.saturating_add_signed(by);
        }
    };
    let Body { blocks, insts } = body;
    for (b, block) in blocks.iter() {
        let at = |b: usize| start.get(b).copied().unwrap_or(end) as usize;
        let preds = from.get(at(b.index())..at(b.index() + 1)).unwrap_or(&[]);
        let mut counted = false;
        for i in block.inst_ids() {
            let Some(InstKind::Phi { incoming, .. }) = insts.get_mut(i).map(|i| &mut i.kind) else {
                break;
            };
            m.tick(1)?;
            if !counted {
                preds.iter().for_each(|&p| count(&mut left, p, 1));
                counted = true;
            }
            // Most PHIs keep every entry, and their list with it. An entry takes an edge that is
            // left, and gives it back once the PHI is read.
            let mut taken = 0usize;
            for &(_, p) in incoming.iter() {
                if left.get(p.index()).is_none_or(|&n| n == 0) {
                    break;
                }
                count(&mut left, p, -1);
                taken += 1;
            }
            let whole = taken == incoming.len();
            (incoming.iter().take(taken)).for_each(|&(_, p)| count(&mut left, p, 1));
            if whole {
                continue;
            }
            let mut stay = Vec::with_capacity(incoming.len());
            for &(v, p) in incoming.iter() {
                if left.get(p.index()).is_some_and(|&n| n > 0) {
                    count(&mut left, p, -1);
                    stay.push((v, p));
                }
            }
            stay.iter().for_each(|&(_, p)| count(&mut left, p, 1));
            *incoming = stay.into();
        }
        if counted {
            preds.iter().for_each(|&p| count(&mut left, p, -1));
        }
    }
    Ok(())
}
