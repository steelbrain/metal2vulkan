//! A texture or sampler read through a choice of addresses, as a choice of what they hold.
//!
//! `texture.sample(c ? linear : samplers[1], ..)` names two objects, a program-scope `constexpr`
//! sampler and an element of a sampler table, so Metal's compiler chooses between their addresses and
//! loads the handle from the one chosen. The two lie in no one memory, so nothing follows the
//! address; each object alone is read well.
//!
//! [`apart`] reads each side and chooses between the handles. A load is read apart where it is plain
//! and of a pointer or an integer as wide, and a copy into thread memory (an unoptimized program's)
//! where it is of whole handles, at most [`HANDLES`]. The address read is a constant distance past a
//! `select` or `phi` of thread pointers, or a load's any whole number of handles past one
//! (`(near ? layers : copy)[i]`), and the sides, each a constant distance past one, lie in at
//! least two of: the texture and sampler table arguments, the program-scope constants that hold a
//! sampler's address, and the stack allocations that hold pointers, two of which an unoptimized
//! `a.t.get_width() > b.t.get_width() ? a : b` chooses between. Reading a side that is not chosen
//! reads nothing the program can see: a table's element and a constant are there whatever the choice,
//! and what is read of a stack allocation lies inside it, or is an element only the run names, which
//! lowering keeps inside the function's own thread memory.
//!
//! - Through a `select`, the read is two reads and a `select` of what they give, in its place.
//! - A `phi`'s sides may be known only on their ways, so each way reads its side into a stack slot,
//!   which the read then loads: the forwarding of stack memory ([`super::promote`]) makes that the
//!   `phi` of the handles. No way may lead to the read but through the `phi`, and a side in a stack
//!   allocation must still hold what it held on its way, so no way from the `phi` to the read may
//!   write what the sides lie in.
//! - Where a `phi` is not read so, and each side is a constant distance into a table, a constant or a
//!   stack allocation of the entry block, each way stores its number, and the read is a read of each
//!   side and a choice between them by that number.
//!
//! What is chosen may be a choice itself, at most [`DEEP`] deep: [`apart`] runs again until none is
//! left.

use std::collections::btree_map::{BTreeMap, Entry};
use std::collections::BTreeSet;

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::LlvmIntrinsic;
use crate::ir::{
    AddrSpace, Align, BlockId, Body, Callee, CastOp, Const, ConstTable, Constant, FastMath,
};
use crate::ir::{
    GlobalId, Idx, Inst, InstId, InstKind, IntPredicate, ModuleParts, Type, TypeId, TypeLayouts,
    Value,
};

use super::const_tables::member;
use super::forward::layout_bytes;
use super::handle_words::{addressed, whole_handles_from, Arguments, HANDLE_BYTES};
use super::pieces::{int, offset_from, Bytes, STEPS};
use super::rewrite::{expand, filled, invariant, push, scoped, Becomes};
use super::sccp::is_pure;

/// The most choices of choices read apart.
const DEEP: usize = 4;

/// The most handles of one copy read apart.
const HANDLES: u64 = 8;

/// What one side of a choice is an address in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Object {
    Table(u32),
    Constant(GlobalId),
    Stack(InstId),
    /// Another choice, whose own sides are such objects.
    Choice(InstId),
}

/// Handles in memory: from how many bytes past an address, and how many of them.
#[derive(Clone, Copy, Debug)]
struct Run {
    at: u64,
    n: u64,
}

impl Run {
    /// Each handle's distance from the first.
    fn steps(self) -> impl Iterator<Item = (u32, u64)> {
        (0u32..).zip((0..self.n).map(|k| k * HANDLE_BYTES))
    }
}

/// A load or copy to read apart: the handles `run` past what a choice names.
#[derive(Clone, Debug)]
struct Apart {
    from: Choice,
    run: Run,
    /// The address steps from the choice to the read, in order, where only the run knows how far
    /// they go: the read is of the one handle there.
    steps: Vec<InstId>,
    /// The type each is read as, and where a copy's go.
    types: Vec<TypeId>,
    to: Option<Value>,
}

/// Which side is read.
#[derive(Clone, Debug)]
enum Choice {
    /// The first where the condition holds, else the second.
    Select { c: Value, sides: [Value; 2] },
    /// The one whose way led to the `phi`: its handles are in the slots from this number on.
    Slots(u32),
    /// The one whose number the slot holds, each so far past what it lies in.
    Way { slot: u32, sides: Vec<(Value, u64)> },
}

/// What a way of a `phi` read apart stores, and the slot.
type Kept = (Stored, u32);

#[derive(Clone, Copy, Debug)]
enum Stored {
    /// The handle so far past its side's address.
    Handle(Value, u64),
    /// The way's number.
    Number(u32),
}

/// Where handles past an address lie, as far as the address alone tells.
enum Place {
    /// In this object, where they begin at most so many bytes past the address.
    In(Object, u64),
    /// So far past this choice.
    Past(InstId, u64),
}

/// What a pointer past an address is, as far as the address alone tells.
enum Points {
    To(TypeId),
    /// What lies so far past each side of this choice.
    Past(InstId, u64),
}

/// The addresses choice `kind` chooses between.
fn sides_of(kind: &InstKind) -> Option<impl Iterator<Item = Value> + '_> {
    let (pair, ways): ([Option<Value>; 2], &[(Value, BlockId)]) = match kind {
        InstKind::Select { t, f, .. } => ([Some(*t), Some(*f)], &[]),
        InstKind::Phi { incoming, .. } => ([None; 2], incoming),
        _ => return None,
    };
    Some(pair.into_iter().flatten().chain(ways.iter().map(|x| x.0)))
}

/// What was worked out of the choices of one body.
#[derive(Default)]
struct Met {
    /// Per choice, number of handles and how deep its own choices were followed, how far past it
    /// the handles may begin ([`Cx::room`]).
    rooms: BTreeMap<(InstId, u64, usize), Option<u64>>,
    /// Per choice and distance past it, the type of the pointer there.
    pointers: BTreeMap<(InstId, u64), Option<TypeId>>,
}

struct Cx<'a> {
    body: &'a Body,
    parts: &'a ModuleParts,
    layouts: &'a TypeLayouts,
    params: &'a [TypeId],
    arguments: &'a Arguments,
    tables: &'a BTreeSet<GlobalId>,
}

impl Cx<'_> {
    /// The value a `phi` of one, which a branch the constants decide leaves, gives, or `v`.
    fn one(&self, mut v: Value) -> Value {
        for _ in 0..STEPS {
            let Value::Inst(i) = v else { break };
            let Some(InstKind::Phi { incoming, .. }) = self.body.insts.get(i).map(|i| &i.kind)
            else {
                break;
            };
            match incoming.first() {
                Some(&(one, _)) if one != v && incoming.iter().all(|x| x.0 == one) => v = one,
                _ => break,
            }
        }
        v
    }

    /// The base `v` addresses and how far past it, as [`offset_from`] says, a `phi` of one value
    /// being that value.
    fn base(&self, v: Value) -> Option<(Value, u64)> {
        let (mut base, mut past) = offset_from(self.body, self.parts, self.layouts, self.one(v))?;
        for _ in 0..STEPS {
            let one = self.one(base);
            if one == base {
                break;
            }
            let (next, more) = offset_from(self.body, self.parts, self.layouts, one)?;
            (base, past) = (next, past.checked_add(more)?);
        }
        Some((base, past))
    }

    /// What the handles `run` past `v` lie in, `None` where they may not be read whatever is chosen.
    /// Choices are followed `deep` deep.
    fn object(
        &self,
        met: &mut Met,
        (v, run): (Value, Run),
        deep: usize,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<Object>, Error> {
        let room = self.room(met, (v, run.n), deep, m, held)?;
        Ok(room.and_then(|(object, most)| (run.at <= most).then_some(object)))
    }

    /// What `n` handles past `v` lie in, and the most bytes past it they may begin, `None` where
    /// they may not be read there whatever is chosen. Choices are followed `deep` deep, each worked
    /// out once.
    fn room(
        &self,
        met: &mut Met,
        (v, n): (Value, u64),
        deep: usize,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<(Object, u64)>, Error> {
        m.tick(1)?;
        let (i, past) = match self.place(v, n) {
            None => return Ok(None),
            Some(Place::In(object, most)) => return Ok(Some((object, most))),
            Some(Place::Past(i, past)) => (i, past),
        };
        let most = match met.rooms.get(&(i, n, deep)) {
            Some(&most) => most,
            None => {
                let most = self.sides_room(met, (i, n), deep, m, held)?;
                m.hold::<((InstId, u64, usize), Option<u64>)>(held, 2)?;
                met.rooms.insert((i, n, deep), most);
                most
            }
        };
        let most = most.and_then(|most| most.checked_sub(past));
        Ok(most.map(|most| (Object::Choice(i), most)))
    }

    /// The least of the rooms ([`Cx::room`]) of the sides of `i`, where it is a choice and each has
    /// one.
    fn sides_room(
        &self,
        met: &mut Met,
        (i, n): (InstId, u64),
        deep: usize,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<u64>, Error> {
        let Some(deep) = deep.checked_sub(1) else {
            return Ok(None);
        };
        let kind = self.body.insts.get(i).map(|i| &i.kind);
        let Some(sides) = kind.and_then(sides_of) else {
            return Ok(None);
        };
        let mut least = u64::MAX;
        for side in sides {
            let Some((_, most)) = self.room(met, (side, n), deep, m, held)? else {
                return Ok(None);
            };
            least = least.min(most);
        }
        Ok(Some(least))
    }

    /// Where `n` handles past `v` lie, as far as `v` alone tells.
    fn place(&self, v: Value, n: u64) -> Option<Place> {
        let (body, parts, layouts) = (self.body, self.parts, self.layouts);
        let v = self.one(v);
        let Some((base, past)) = self.base(v) else {
            // An element only the run names, which lowering keeps inside its table or the function's
            // thread memory.
            let object = match whole_handles_from(body, parts, layouts, v).filter(|_| n == 1)? {
                Value::Arg(a) => self
                    .arguments
                    .space(a, true)
                    .map(|_| Object::Table(a.raw())),
                Value::Inst(i) => self.held(i).map(|_| Object::Stack(i)),
                Value::Const(_) => None,
            };
            return object.map(|object| Place::In(object, u64::MAX));
        };
        let anywhere = |object| Place::In(object, u64::MAX - past);
        let i = match base {
            Value::Arg(a) => {
                self.arguments.space(a, true)?;
                return Some(anywhere(Object::Table(a.raw())));
            }
            Value::Const(c) => {
                let g = addressed(&self.parts.consts, c)?;
                let table = self.tables.contains(&g);
                return table.then_some(anywhere(Object::Constant(g)));
            }
            Value::Inst(i) => i,
        };
        match &self.body.insts.get(i)?.kind {
            InstKind::Alloca { .. } => {
                let handles = past.checked_add(n.checked_mul(HANDLE_BYTES)?)?;
                let most = self.held(i)?.checked_sub(handles)?;
                Some(Place::In(Object::Stack(i), most))
            }
            kind => sides_of(kind).map(|_| Place::Past(i, past)),
        }
    }

    /// The bytes of stack allocation `i`, where it is of one object that holds a pointer.
    fn held(&self, i: InstId) -> Option<u64> {
        let InstKind::Alloca { ty, count, .. } = &self.body.insts.get(i)?.kind else {
            return None;
        };
        let types = &self.parts.types;
        let one = self.parts.consts.int(types, *count) == Some(1);
        let size = self.layouts.alloc_size(*ty);
        size.filter(|_| one && types.holds_pointer(*ty))
    }

    /// The objects the handles `run` past each of `sides` lie in, two at least. Not two tables that
    /// are `loaded` from, of which lowering reads the one slot chosen.
    fn two(
        &self,
        met: &mut Met,
        sides: &[Value],
        (run, loaded): (Run, bool),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<BTreeSet<Object>>, Error> {
        let mut objects = BTreeSet::new();
        for &v in sides {
            let Some(object) = self.object(met, (v, run), DEEP, m, held)? else {
                return Ok(None);
            };
            objects.insert(object);
        }
        let table = |o: &Object| matches!(o, Object::Table(_));
        let slots = loaded && objects.iter().all(table);
        Ok((objects.len() > 1 && !slots).then_some(objects))
    }

    /// What `v` lies in and how far past its start, where that is known everywhere in the function.
    fn fixed(&self, v: Value) -> Option<(Value, u64)> {
        let (base, past) = self.base(v)?;
        let Value::Inst(i) = base else {
            return Some((base, past));
        };
        let alloca = matches!(self.body.insts.get(i)?.kind, InstKind::Alloca { .. });
        let entry = self.body.block_of(i)?.index() == 0;
        (alloca && entry).then_some((base, past))
    }

    /// The choice `v` is an address some whole number of handles past, and the steps from it.
    fn stepped(&self, mut v: Value) -> Option<(InstId, Vec<InstId>)> {
        let Value::Inst(at) = whole_handles_from(self.body, self.parts, self.layouts, v)? else {
            return None;
        };
        let mut steps = Vec::new();
        while v != Value::Inst(at) {
            let Value::Inst(i) = v else { return None };
            steps.push(i);
            v = match self.body.insts.get(i)?.kind {
                InstKind::Gep { base, .. } => base,
                InstKind::Cast { v, .. } => v,
                _ => return None,
            };
        }
        steps.reverse();
        Some((at, steps))
    }

    /// The type of the pointer `at` bytes past `v`, an address [`Cx::object`] names. Each place
    /// past a choice is worked out once; one met again while it is has none.
    fn pointer(
        &self,
        met: &mut Met,
        (v, at): (Value, u64),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<TypeId>, Error> {
        m.tick(1)?;
        let (i, at) = match self.points(v, at) {
            None => return Ok(None),
            Some(Points::To(ty)) => return Ok(Some(ty)),
            Some(Points::Past(i, at)) => (i, at),
        };
        if let Some(&ty) = met.pointers.get(&(i, at)) {
            return Ok(ty);
        }
        m.hold::<((InstId, u64), Option<TypeId>)>(held, 2)?;
        met.pointers.insert((i, at), None);
        let kind = self.body.insts.get(i).map(|i| &i.kind);
        let ty = match kind.and_then(sides_of) {
            Some(sides) => self.one_type(met, (sides, at), m, held)?,
            None => None,
        };
        met.pointers.insert((i, at), ty);
        Ok(ty)
    }

    /// The type of the pointers `at` bytes past each of `sides`, where they are all of one.
    fn one_type(
        &self,
        met: &mut Met,
        (sides, at): (impl Iterator<Item = Value>, u64),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<TypeId>, Error> {
        let mut one = None;
        for v in sides {
            let Some(ty) = self.pointer(met, (v, at), m, held)? else {
                return Ok(None);
            };
            if one.replace(ty).is_some_and(|one| one != ty) {
                return Ok(None);
            }
        }
        Ok(one)
    }

    /// The type of the pointer `at` bytes past `v`, as far as `v` alone tells.
    fn points(&self, v: Value, at: u64) -> Option<Points> {
        let (body, parts, layouts) = (self.body, self.parts, self.layouts);
        let v = self.one(v);
        let handle = |space| {
            let ty = parts.types.lookup(&Type::Ptr { space });
            ty.map(Points::To)
        };
        let known = self.base(v);
        let table = || Some((whole_handles_from(body, parts, layouts, v)?, 0));
        let (base, past) = known.or_else(table)?;
        let i = match base {
            Value::Arg(a) => return handle(self.arguments.space(a, true)?),
            Value::Const(_) => return handle(AddrSpace::Constant),
            // What an element only the run names holds is not known.
            Value::Inst(_) if known.is_none() => return None,
            Value::Inst(i) => i,
        };
        let mut at = at.checked_add(past)?;
        match &body.insts.get(i)?.kind {
            InstKind::Alloca { ty, .. } => {
                let mut ty = *ty;
                while !matches!(parts.types.get(ty)?, Type::Ptr { .. }) {
                    let (_, next, from) = member(&parts.types, layouts, ty, at)?;
                    (ty, at) = (next, at - from);
                }
                (at == 0).then_some(Points::To(ty))
            }
            kind => sides_of(kind).map(|_| Points::Past(i, at)),
        }
    }

    /// The types a copy of the handles `run` past each of `sides` moves them as: a pointer's where
    /// every side holds one of that type there, else an integer's (`word`).
    fn types(
        &self,
        met: &mut Met,
        (sides, run, word): (&[Value], Run, TypeId),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Vec<TypeId>, Error> {
        let mut types = Vec::new();
        for (_, past) in run.steps() {
            let sides = sides.iter().copied();
            let one = self.one_type(met, (sides, run.at + past), m, held)?;
            push(&mut types, one.unwrap_or(word), m, held)?;
        }
        Ok(types)
    }

    /// The stack allocation `v` is an address in, at whatever offset.
    fn allocation(&self, mut v: Value) -> Option<InstId> {
        for _ in 0..STEPS {
            let Value::Inst(i) = v else { return None };
            v = match &self.body.insts.get(i)?.kind {
                InstKind::Alloca { .. } => return Some(i),
                InstKind::Gep { base, .. } => *base,
                InstKind::Cast {
                    op: CastOp::Bitcast,
                    v,
                } => *v,
                _ => return None,
            };
        }
        None
    }

    /// Whether `inst` may write some of what `objects` name: it does not where it computes a value,
    /// writes other memory or another stack allocation, or is an intrinsic given no address in thread
    /// memory but such an allocation's: none by itself, and none in a vector or an aggregate. No
    /// intrinsic writes at an address it is given as an integer.
    fn writes(&self, objects: &BTreeSet<Object>, inst: &Inst) -> bool {
        let own = |v: Value| {
            let to = self.allocation(v).map(Object::Stack);
            let choice = |o: &Object| matches!(o, Object::Choice(_));
            to.is_none_or(|to| objects.contains(&to)) || objects.iter().any(choice)
        };
        let thread = |v: Value| match self.body.value_ty(&self.parts.consts, self.params, v) {
            Some(ty) => match self.parts.types.ptr_space(ty) {
                Some(space) => matches!(space, AddrSpace::Thread | AddrSpace::Generic),
                None => self.parts.types.holds_pointer(ty),
            },
            None => true,
        };
        let written = |v: Value| thread(v) && own(v);
        match &inst.kind {
            InstKind::Store { ptr, .. } => written(*ptr),
            InstKind::Call(call) => match call.callee {
                Callee::Llvm {
                    op: LlvmIntrinsic::Memcpy { .. } | LlvmIntrinsic::Memset { .. },
                    ..
                } => call.args.first().is_none_or(|&v| written(v)),
                Callee::Air { .. } | Callee::Llvm { .. } => call.args.iter().any(|&v| written(v)),
                _ => true,
            },
            kind => !kind.is_terminator() && !is_pure(kind),
        }
    }

    /// The ends of the `ways` to a `phi` of block `home`, for a read in block `read`: `None` where some
    /// way leads elsewhere too, and from there to the read not through `home`.
    fn ends(
        &self,
        ways: &[(Value, BlockId)],
        (home, read): (BlockId, BlockId),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<Vec<InstId>>, Error> {
        let mut ends = Vec::new();
        for &(_, b) in ways {
            let Some((end, inst)) = self.body.block_insts(b).last() else {
                return Ok(None);
            };
            let one = matches!(inst.kind, InstKind::Br { .. });
            if !one && self.leads(b, (home, read), m, held)? {
                return Ok(None);
            }
            push(&mut ends, end, m, held)?;
        }
        Ok(Some(ends))
    }

    /// Whether some way from the end of block `from` leads to `to` not through `home`.
    fn leads(
        &self,
        from: BlockId,
        (home, to): (BlockId, BlockId),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<bool, Error> {
        let mut met = filled(m, held, self.body.blocks.len(), false)?;
        let mut work = vec![from];
        while let Some(b) = work.pop() {
            for next in self.body.successors(b) {
                m.tick(1)?;
                if next == home {
                    continue;
                }
                if next == to {
                    return Ok(true);
                }
                if let Some(met) = met.get_mut(next.index()).filter(|met| !**met) {
                    *met = true;
                    push(&mut work, next, m, held)?;
                }
            }
        }
        Ok(false)
    }

    /// The instructions that find what `objects` name as `phi` found it, its tables charged to `held`.
    fn after(
        &self,
        phi: InstId,
        objects: &BTreeSet<Object>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Unwritten, Error> {
        let blocks = &self.body.blocks;
        let mut reach = filled(m, held, blocks.len(), Reach::Not)?;
        let mut ends = filled(m, held, blocks.len(), InstId::new(0))?;
        let home = (self.body.block_of(phi)).ok_or_else(|| invariant("a choice in no block"))?;
        // Where the first write of each block reached is, or where the block ends.
        let mut work = vec![(home, Reach::Unwritten)];
        while let Some((b, how)) = work.pop() {
            let block = blocks
                .get(b)
                .ok_or_else(|| invariant("a block out of range"))?;
            let (Some(reach), Some(end)) = (reach.get_mut(b.index()), ends.get_mut(b.index()))
            else {
                return Err(invariant("a block out of range"));
            };
            if *reach >= how {
                continue;
            }
            if *reach == Reach::Not {
                *end = block.end;
                for (i, inst) in self.body.block_insts(b) {
                    m.tick(1)?;
                    if (b != home || i > phi) && self.writes(objects, inst) {
                        *end = i;
                        break;
                    }
                }
            }
            *reach = how;
            let on = match *end < block.end {
                true => Reach::Written,
                false => how,
            };
            for next in self.body.successors(b) {
                m.tick(1)?;
                if next != home {
                    m.hold::<(BlockId, Reach)>(held, 1)?;
                    work.push((next, on));
                }
            }
        }
        Ok(Unwritten { reach, ends })
    }
}

/// How a block is reached from a `phi`, not through the `phi`'s own block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Reach {
    Not,
    /// No way there writes what the `phi`'s sides lie in.
    Unwritten,
    Written,
}

/// Where the memory a `phi`'s sides lie in is as the `phi` found it.
struct Unwritten {
    reach: Vec<Reach>,
    /// In each block reached, where the first write is, or the block's end.
    ends: Vec<InstId>,
}

impl Unwritten {
    /// Whether instruction `at` of block `b` finds it so: the first write may be the copy that reads
    /// it.
    fn holds(&self, b: BlockId, at: InstId) -> bool {
        let reach = self.reach.get(b.index());
        reach == Some(&Reach::Unwritten) && self.ends.get(b.index()).is_some_and(|&end| at <= end)
    }
}

/// What instruction `inst` reads through a thread address, where it is such a load or copy: the
/// address, how many handles, a load's type (`word` an integer's), and where a copy's go.
fn read_of(
    parts: &ModuleParts,
    inst: &Inst,
    word: TypeId,
) -> Option<(Value, u64, Option<TypeId>, Option<Value>)> {
    match &inst.kind {
        InstKind::Load {
            ptr,
            volatile: false,
            atomic: None,
            ..
        } => {
            let handle = inst.ty == word || parts.types.ptr_space(inst.ty).is_some();
            handle.then_some((*ptr, 1, Some(inst.ty), None))
        }
        InstKind::Call(call) => {
            let Callee::Llvm {
                op:
                    LlvmIntrinsic::Memcpy {
                        dst: AddrSpace::Thread,
                        src: AddrSpace::Thread,
                        ..
                    },
                ..
            } = call.callee
            else {
                return None;
            };
            let [to, from, len, volatile] = call.args[..] else {
                return None;
            };
            let len = int(parts, len).filter(|_| int(parts, volatile) == Some(0))?;
            let n = len / HANDLE_BYTES;
            let whole = len % HANDLE_BYTES == 0 && (1..=HANDLES).contains(&n);
            whole.then_some((from, n, None, Some(to)))
        }
        _ => None,
    }
}

/// `body` with each read of a handle through a choice of addresses read apart (module docs), and
/// whether there was one. `params` type the entry's arguments, `arguments` say which of them are
/// handles and tables, and `tables` are the constants that hold a sampler's address.
pub(super) fn apart(
    body: Body,
    parts: &mut ModuleParts,
    (params, arguments): (&[TypeId], &Arguments),
    tables: &BTreeSet<GlobalId>,
    m: &mut Meter,
) -> Result<(Body, bool), Error> {
    let space = AddrSpace::Thread;
    let thread = parts.types.intern(Type::Ptr { space }, m)?;
    let word = parts.types.intern(Type::Int(64), m)?;
    let number = parts.types.intern(Type::Int(32), m)?;
    let bit = parts.types.intern(Type::Int(1), m)?;
    let choice = |i: &Inst| {
        i.ty == thread && matches!(i.kind, InstKind::Select { .. } | InstKind::Phi { .. })
    };
    if !body.insts.values().any(choice) {
        return Ok((body, false));
    }
    let new = scoped(m, |m, held| {
        let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
        *held += layout_bytes(parts);
        let cx = Cx {
            body: &body,
            parts,
            layouts: &layouts,
            params,
            arguments,
            tables,
        };
        let mut reads: Vec<(InstId, Apart)> = Vec::new();
        let mut ways: BTreeMap<InstId, Vec<Kept>> = BTreeMap::new();
        // Where what each choice of such objects names is as the choice found it.
        let mut kept: BTreeMap<(InstId, BTreeSet<Object>), Unwritten> = BTreeMap::new();
        // The slot that holds the number of the way taken to each `phi`.
        let mut numbers: BTreeMap<InstId, u32> = BTreeMap::new();
        // The slots, by the type each holds.
        let mut slots: Vec<TypeId> = Vec::new();
        let mut met = Met::default();
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let Some((ptr, n, ty, to)) = read_of(parts, inst, word) else {
                continue;
            };
            let (at, past, steps) = match cx.base(ptr) {
                Some((Value::Inst(at), past)) => (at, past, Vec::new()),
                None if n == 1 && to.is_none() => match cx.stepped(ptr) {
                    Some((at, steps)) => match cx.base(Value::Inst(at)) {
                        Some((Value::Inst(at), past)) => (at, past, steps),
                        _ => continue,
                    },
                    None => continue,
                },
                _ => continue,
            };
            m.hold::<InstId>(held, steps.len())?;
            let run = Run { at: past, n };
            let types = |met: &mut Met, sides: &[Value], m: &mut Meter, held: &mut usize| match ty {
                Some(ty) => Ok(vec![ty]),
                None => cx.types(met, (sides, run, word), m, held),
            };
            let (from, types) = match body.insts.get(at).filter(|i| i.ty == thread) {
                Some(Inst {
                    kind: InstKind::Select { c, t, f, .. },
                    ..
                }) => {
                    let sides = [cx.one(*t), cx.one(*f)];
                    let two = cx.two(&mut met, &sides, (run, to.is_none()), m, held)?;
                    if two.is_none() {
                        continue;
                    }
                    let types = types(&mut met, &sides, m, held)?;
                    (Choice::Select { c: *c, sides }, types)
                }
                Some(Inst {
                    kind: InstKind::Phi { incoming, .. },
                    ..
                }) => {
                    let sides: Vec<Value> = incoming.iter().map(|x| cx.one(x.0)).collect();
                    let objects = cx.two(&mut met, &sides, (run, to.is_none()), m, held)?;
                    let (Some(objects), Some(home), Some(read)) =
                        (objects, body.block_of(at), body.block_of(id))
                    else {
                        continue;
                    };
                    let Some(ends) = cx.ends(incoming, (home, read), m, held)? else {
                        continue;
                    };
                    let as_found = steps.is_empty() && {
                        let after = match kept.entry((at, objects)) {
                            Entry::Occupied(of) => of.into_mut(),
                            Entry::Vacant(to) => {
                                m.hold::<(InstId, BTreeSet<Object>, Unwritten)>(held, 2)?;
                                m.hold::<Object>(held, sides.len())?;
                                let after = cx.after(at, &to.key().1, m, held)?;
                                to.insert(after)
                            }
                        };
                        body.block_of(id).is_some_and(|b| after.holds(b, id))
                    };
                    let first = u32::try_from(slots.len()).map_err(|_| invariant("slots"))?;
                    let types = types(&mut met, &sides, m, held)?;
                    let mut keep = |end: InstId, what: Kept, m: &mut Meter| {
                        m.hold::<(InstId, Vec<Kept>, Kept)>(held, 2)?;
                        ways.entry(end).or_default().push(what);
                        Ok::<(), Error>(())
                    };
                    if as_found {
                        for ((k, past), &ty) in run.steps().zip(&types) {
                            slots.push(ty);
                            for (&side, &end) in sides.iter().zip(&ends) {
                                keep(end, (Stored::Handle(side, run.at + past), first + k), m)?;
                            }
                        }
                        (Choice::Slots(first), types)
                    } else {
                        let fixed = sides.iter().map(|&v| cx.fixed(v));
                        let Some(sides) = fixed.collect::<Option<Vec<_>>>() else {
                            continue;
                        };
                        let slot = *numbers.entry(at).or_insert(first);
                        if slot == first {
                            slots.push(number);
                            for (k, &end) in (0u32..).zip(&ends) {
                                keep(end, (Stored::Number(k), first), m)?;
                            }
                        }
                        m.hold::<(Value, u64)>(held, sides.len())?;
                        (Choice::Way { slot, sides }, types)
                    }
                }
                _ => continue,
            };
            // The slots, one a handle or one a `phi`, are no more than the handles.
            m.hold::<TypeId>(held, 2 * types.len())?;
            let apart = Apart {
                from,
                run,
                steps,
                types,
                to,
            };
            push(&mut reads, (id, apart), m, held)?;
        }
        if reads.is_empty() {
            return Ok(None);
        }
        let bytes = Bytes::new(&mut parts.types, m)?;
        let void = parts.types.intern(Type::Void, m)?;
        let numbered = |consts: &mut ConstTable, k: u32, m: &mut Meter| {
            let value = Const::Int(u64::from(k));
            consts
                .intern(Constant { ty: number, value }, m)
                .map(Value::Const)
        };
        let count = numbered(&mut parts.consts, 1, m)?;
        let align = Align::from_bytes(HANDLE_BYTES);
        // The slots are the new body's first instructions, so slot `k` is instruction `k`.
        let slot = |k: u32| Value::Inst(InstId::new(k));
        let first = body.insts.ids().next();
        let read = |consts: &mut ConstTable,
                    out: &mut Body,
                    (ty, v, at): (TypeId, Value, u64),
                    m: &mut Meter| {
            let from = bytes.past(out, consts, (thread, v), at, m)?;
            let kind = InstKind::load(from, align);
            out.push_inst(Inst { ty, kind }, m).map(Value::Inst)
        };
        expand(
            &body,
            &mut parts.consts,
            |consts, out, (i, inst), renamed, m| {
                if Some(i) == first {
                    for &ty in &slots {
                        let kind = InstKind::Alloca { ty, count, align };
                        out.push_inst(Inst { ty: thread, kind }, m)?;
                    }
                }
                for &(what, k) in ways.get(&i).map(Vec::as_slice).unwrap_or_default() {
                    let ty = *(slots.get(k as usize)).ok_or_else(|| invariant("slots"))?;
                    let kept = match what {
                        Stored::Handle(v, at) => read(consts, out, (ty, renamed.value(v), at), m)?,
                        Stored::Number(k) => numbered(consts, k, m)?,
                    };
                    let kind = InstKind::store(kept, slot(k), align);
                    out.push_inst(Inst { ty: void, kind }, m)?;
                }
                let found = reads.binary_search_by_key(&i, |x| x.0).ok();
                let Some((_, apart)) = found.and_then(|k| reads.get(k)) else {
                    if Some(i) != first && !ways.contains_key(&i) {
                        return Ok(Becomes::Itself);
                    }
                    let (ty, kind) = (inst.ty, renamed.kind(&inst.kind));
                    let same = out.push_inst(Inst { ty, kind }, m)?;
                    return Ok(Becomes::Value(Value::Inst(same)));
                };
                // The handle of type `ty` so far past a side, or the steps from the choice past it.
                let side = |consts: &mut ConstTable,
                            out: &mut Body,
                            (ty, v, at): (TypeId, Value, u64),
                            m: &mut Meter| {
                    let v = renamed.value(v);
                    if apart.steps.is_empty() {
                        return read(consts, out, (ty, v, at), m);
                    }
                    let mut from = bytes.past(out, consts, (thread, v), at, m)?;
                    for step in &apart.steps {
                        let step = body.insts.get(*step);
                        let step = step.ok_or_else(|| invariant("a step out of range"))?;
                        let mut kind = renamed.kind(&step.kind);
                        match &mut kind {
                            InstKind::Gep { base: v, .. } | InstKind::Cast { v, .. } => *v = from,
                            _ => return Err(invariant("a step that is none")),
                        }
                        let ty = step.ty;
                        from = Value::Inst(out.push_inst(Inst { ty, kind }, m)?);
                    }
                    read(consts, out, (ty, from, 0), m)
                };
                let mut whole = Becomes::Nothing;
                for ((k, past), &ty) in apart.run.steps().zip(&apart.types) {
                    let at = apart.run.at + past;
                    let handle = match &apart.from {
                        Choice::Slots(from) => read(consts, out, (ty, slot(from + k), 0), m)?,
                        Choice::Select { c, sides: [t, f] } => {
                            let kind = InstKind::Select {
                                c: renamed.value(*c),
                                t: side(consts, out, (ty, *t, at), m)?,
                                f: side(consts, out, (ty, *f, at), m)?,
                                fmf: FastMath::NONE,
                            };
                            Value::Inst(out.push_inst(Inst { ty, kind }, m)?)
                        }
                        Choice::Way { slot: way, sides } => {
                            let kind = InstKind::load(slot(*way), align);
                            let way = Value::Inst(out.push_inst(Inst { ty: number, kind }, m)?);
                            let mut chosen = None;
                            for (k, &(v, past)) in (0u32..).zip(sides) {
                                let here = side(consts, out, (ty, v, past + at), m)?;
                                let Some(other) = chosen else {
                                    chosen = Some(here);
                                    continue;
                                };
                                let kind = InstKind::ICmp {
                                    pred: IntPredicate::Eq,
                                    a: way,
                                    b: numbered(consts, k, m)?,
                                };
                                let c = Value::Inst(out.push_inst(Inst { ty: bit, kind }, m)?);
                                let kind = InstKind::Select {
                                    c,
                                    t: here,
                                    f: other,
                                    fmf: FastMath::NONE,
                                };
                                chosen = Some(Value::Inst(out.push_inst(Inst { ty, kind }, m)?));
                            }
                            chosen.ok_or_else(|| invariant("a choice of nothing"))?
                        }
                    };
                    let Some(to) = apart.to else {
                        whole = Becomes::Value(handle);
                        continue;
                    };
                    let to = bytes.past(out, consts, (thread, renamed.value(to)), past, m)?;
                    let kind = InstKind::store(handle, to, align);
                    out.push_inst(Inst { ty: void, kind }, m)?;
                }
                Ok(whole)
            },
            m,
        )
        .map(Some)
    })?;
    Ok(match new {
        Some(new) => {
            body.release(m);
            (new, true)
        }
        None => (body, false),
    })
}
