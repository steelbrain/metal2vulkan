//! Texture and sampler handles copied as 64-bit integers, as the pointers they are.
//!
//! Metal's compiler moves a handle as the integer of its bits: `copy[k] = c ? a[k] : b[k]` loads
//! two elements of texture tables as `i64`, chooses one with a `phi` or `select` and stores it, and
//! a choice between two samplers is one between their addresses' `ptrtoint`s. Lowering follows a
//! handle through its loads, choices and stores, where the integer would have to be bits a program
//! can read.
//!
//! [`expand`] finds each **web**: the 64-bit integers joined by `phi`s, `select`s and `freeze`s, each
//! a plain aligned load, the `ptrtoint` of a pointer, or one of those choices, every use of which is
//! another choice of the web, an `inttoptr`, or a plain aligned store of it. Where every pointer a
//! web converts from or to has one address space, and one of its integers is a handle's for certain
//! (an element of a texture or sampler table, an argument's or a `constexpr` sampler's, or one a
//! texture or sampler operation takes), the web is
//! made one of pointers: each load loads the pointer, each choice chooses between pointers, and each
//! conversion is the pointer itself. The bits are the same, so every store writes what it did. A web
//! with any other use (arithmetic, a compare) observes a handle's bits, and stays as it was. A body of
//! no texture or sampler argument, no `constexpr` sampler and no `inttoptr` has no such web.

use std::collections::BTreeSet;

use crate::abi::{ParamBinding, ParamRole};
use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{HandleKind, Operand};
use crate::ir::gep::{self, Step};
use crate::ir::{AddrSpace, ArgIdx, Body, Callee, CastOp, Const, ConstExpr, ConstId, ConstTable};
use crate::ir::{
    Constant, FuncId, GlobalId, Idx, Inst, InstId, InstKind, ModuleParts, Type, TypeId,
};
use crate::ir::{TypeLayouts, Value};

use super::forward::layout_bytes;
use super::pieces::STEPS;
pub(super) use super::pointer_words::{aligned, POINTER_BYTES as HANDLE_BYTES};
use super::rewrite::{entry_params, filled, invariant, push, rebuilt, scoped, BodyEdit};

/// The most addresses one is followed to through choices of addresses.
const SIDES: usize = 16;

/// The entry's texture and sampler arguments: each argument's index, its handles' address space, and
/// whether it is a table of them.
pub(super) struct Arguments(Vec<(ArgIdx, AddrSpace, bool)>);

impl Arguments {
    /// Those of `params`, whose types are `types`.
    pub(super) fn of<'a>(
        parts: &ModuleParts,
        types: &[TypeId],
        params: impl Iterator<Item = &'a ParamBinding>,
        m: &mut Meter,
    ) -> Result<Arguments, Error> {
        let mut found = Vec::new();
        for b in params {
            m.tick(1)?;
            let space = match &b.role {
                ParamRole::Texture(_) => AddrSpace::Device,
                ParamRole::Sampler { .. } => AddrSpace::Constant,
                _ => continue,
            };
            let ty = types.get(b.param as usize);
            let table = ty.and_then(|&t| parts.types.ptr_space(t)) == Some(AddrSpace::Thread);
            m.grow(&mut found, 1)?;
            found.push((ArgIdx::new(b.param), space, table));
        }
        Ok(Arguments(found))
    }

    /// The ledger bytes it holds.
    pub(super) fn bytes(&self) -> usize {
        self.0.capacity() * std::mem::size_of::<(ArgIdx, AddrSpace, bool)>()
    }

    /// The address space of argument `a`'s handles, a table (`table`) or a handle itself.
    pub(super) fn space(&self, a: ArgIdx, table: bool) -> Option<AddrSpace> {
        let argument = self.0.iter().find(|(b, _, t)| *b == a && *t == table);
        argument.map(|(_, space, _)| *space)
    }

    /// The address space of the handle at address `v`, an element of one table or of several of one
    /// space that choices of addresses name.
    pub(super) fn element(
        &self,
        body: &Body,
        parts: &ModuleParts,
        layouts: &TypeLayouts,
        v: Value,
    ) -> Option<AddrSpace> {
        let (mut left, mut seen, mut space) = (vec![v], BTreeSet::new(), None);
        while let Some(v) = left.pop() {
            let v = whole_handles_from(body, parts, layouts, v)?;
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > SIDES {
                return None;
            }
            match v {
                Value::Arg(a) => {
                    let of = self.space(a, true)?;
                    if space.replace(of).is_some_and(|other| other != of) {
                        return None;
                    }
                }
                Value::Inst(i) => match &body.insts.get(i)?.kind {
                    InstKind::Select { t, f, .. } => left.extend([*t, *f]),
                    InstKind::Phi { incoming, .. } => left.extend(incoming.iter().map(|x| x.0)),
                    InstKind::Freeze(v) => left.push(*v),
                    _ => return None,
                },
                Value::Const(_) => return None,
            }
        }
        space
    }
}

/// What `v` is an address in, some whole number of handles from its start: through
/// `getelementptr`s and bitcasts, at most [`STEPS`] of them.
pub(super) fn whole_handles_from(
    body: &Body,
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    mut v: Value,
) -> Option<Value> {
    let handles = |step: Option<Step>| match step {
        Some(Step::Field(at)) => at % HANDLE_BYTES == 0,
        Some(Step::Elements { konst, elem, .. }) => {
            let each = layouts.alloc_size(elem);
            each.is_some_and(|size| {
                size.wrapping_mul(konst.unwrap_or(1) as u64) % HANDLE_BYTES == 0
            })
        }
        None => false,
    };
    for _ in 0..STEPS {
        let Value::Inst(i) = v else { return Some(v) };
        v = match &body.insts.get(i)?.kind {
            InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            } => {
                let names = (&parts.types, &parts.consts);
                let whole = gep::steps(names, layouts, *src_ty, indices).all(handles);
                whole.then_some(*base)?
            }
            InstKind::Cast {
                op: CastOp::Bitcast,
                v,
            } => *v,
            _ => return Some(v),
        };
    }
    None
}

/// The global constant `c` is an address in.
pub(super) fn addressed(consts: &ConstTable, mut c: ConstId) -> Option<GlobalId> {
    loop {
        c = match &consts.get(c)?.value {
            Const::GlobalAddr(g) => return Some(*g),
            Const::Expr(ConstExpr::Cast {
                op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                ops: [v],
            }) => *v,
            Const::Expr(ConstExpr::Gep { ops, .. }) => *ops.first()?,
            _ => return None,
        };
    }
}

/// What is known of a web of integers.
#[derive(Clone, Copy, Debug, Default)]
struct Web {
    /// The type of the pointers it converts from and to.
    pointer: Option<TypeId>,
    /// One of its integers is a handle's for certain.
    handle: bool,
    /// Something else observes one of its integers, or its pointers are of two types.
    observed: bool,
}

/// The search for the webs of `body`.
struct Search<'a> {
    body: &'a Body,
    parts: &'a ModuleParts,
    /// The types of the entry's parameters.
    types: &'a [TypeId],
    layouts: &'a TypeLayouts,
    arguments: &'a Arguments,
    samplers: &'a BTreeSet<GlobalId>,
    /// The values some texture or sampler operation takes as one.
    taken: BTreeSet<InstId>,
    /// The type of a 64-bit integer.
    word: TypeId,
    /// Per instruction, one of the same web nearer to the one that stands for it, itself for that one.
    above: Vec<InstId>,
    /// Per instruction that stands for its web, the web.
    webs: Vec<Web>,
}

impl Search<'_> {
    /// The instruction that stands for the web of `i`, the path to it halved.
    fn top(&mut self, mut i: InstId, m: &mut Meter) -> Result<InstId, Error> {
        loop {
            m.tick(1)?;
            let up = self.above.get(i.index()).copied().unwrap_or(i);
            if up == i {
                return Ok(i);
            }
            let next = self.above.get(up.index()).copied().unwrap_or(up);
            if let Some(slot) = self.above.get_mut(i.index()) {
                *slot = next;
            }
            i = next;
        }
    }

    /// Note `what` of the web of `i`, an instruction the search follows; nothing of any other.
    fn note(&mut self, i: InstId, what: Web, m: &mut Meter) -> Result<(), Error> {
        let top = self.top(i, m)?;
        if let Some(web) = self.webs.get_mut(top.index()) {
            *web = web.with(what);
        }
        Ok(())
    }

    /// Join the webs of `a` and `b`.
    fn join(&mut self, a: InstId, b: InstId, m: &mut Meter) -> Result<(), Error> {
        let (a, b) = (self.top(a, m)?, self.top(b, m)?);
        let (up, down) = (a.min(b), a.max(b));
        if up == down {
            return Ok(());
        }
        let under = self.webs.get(down.index()).copied().unwrap_or_default();
        if let Some(slot) = self.above.get_mut(down.index()) {
            *slot = up;
        }
        self.note(up, under, m)
    }

    fn ty_of(&self, v: Value) -> Option<TypeId> {
        self.body.value_ty(&self.parts.consts, self.types, v)
    }

    /// Whether pointer `v` is a handle for certain.
    fn is_handle(&self, v: Value) -> bool {
        match v {
            Value::Arg(a) => self.arguments.space(a, false).is_some(),
            Value::Const(c) => {
                addressed(&self.parts.consts, c).is_some_and(|g| self.samplers.contains(&g))
            }
            Value::Inst(i) => match self.body.insts.get(i).map(|i| &i.kind) {
                Some(InstKind::Load { ptr, .. }) => self.element(*ptr).is_some(),
                _ => false,
            },
        }
    }

    fn element(&self, v: Value) -> Option<TypeId> {
        let space = self
            .arguments
            .element(self.body, self.parts, self.layouts, v)?;
        self.parts.types.lookup(&Type::Ptr { space })
    }

    /// What integer `v`, an operand of a choice, says of the choice's web, where it is no
    /// instruction.
    fn constant(&self, v: Value) -> Web {
        let bits = match v {
            Value::Const(c) => pointer_of(&self.parts.consts, c),
            _ => None,
        };
        match bits {
            Some(Bits::Of(c)) => Web {
                pointer: self.parts.consts.ty(c),
                handle: self.is_handle(Value::Const(c)),
                observed: false,
            },
            Some(Bits::None(_)) => Web::default(),
            None => Web::OBSERVED,
        }
    }

    /// Find the webs of the body and what each is.
    fn run(&mut self, m: &mut Meter) -> Result<(), Error> {
        let body = self.body;
        let mut operands: Vec<InstId> = Vec::new();
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let mut read: [(Option<Value>, Web); 2] = [(None, Web::OBSERVED); 2];
            match &inst.kind {
                InstKind::Phi { incoming, .. } if inst.ty == self.word => {
                    for &(v, _) in incoming.iter() {
                        self.chosen(id, v, m)?;
                    }
                    continue;
                }
                InstKind::Select { c, t, f, .. } if inst.ty == self.word => {
                    self.chosen(id, *t, m)?;
                    self.chosen(id, *f, m)?;
                    read[0].0 = Some(*c);
                }
                InstKind::Freeze(v) if inst.ty == self.word => {
                    self.chosen(id, *v, m)?;
                    continue;
                }
                InstKind::Load {
                    ptr,
                    align,
                    volatile,
                    atomic,
                    ..
                } if inst.ty == self.word => {
                    let plain = !*volatile && atomic.is_none() && aligned(*align);
                    let element = plain.then(|| self.element(*ptr)).flatten();
                    let web = Web {
                        pointer: element,
                        handle: element.is_some(),
                        observed: !plain,
                    };
                    self.note(id, web, m)?;
                    read[0].0 = Some(*ptr);
                }
                InstKind::Cast {
                    op: CastOp::PtrToInt,
                    v,
                } if inst.ty == self.word => {
                    let web = Web {
                        pointer: self.ty_of(*v),
                        handle: self.is_handle(*v),
                        observed: false,
                    };
                    self.note(id, web, m)?;
                    continue;
                }
                InstKind::Cast {
                    op: CastOp::IntToPtr,
                    v,
                } => {
                    let web = Web {
                        pointer: Some(inst.ty),
                        handle: self.taken.contains(&id),
                        observed: false,
                    };
                    read[0] = (Some(*v), web);
                }
                InstKind::Store {
                    val,
                    ptr,
                    align,
                    volatile: false,
                    atomic: None,
                } if aligned(*align) => {
                    read = [(Some(*val), Web::default()), (Some(*ptr), Web::OBSERVED)]
                }
                kind => {
                    // Any other integer is none of a web's, and any other use observes one.
                    if inst.ty == self.word {
                        self.note(id, Web::OBSERVED, m)?;
                    }
                    kind.for_each_value(|v| {
                        if let Value::Inst(i) = v {
                            operands.push(i);
                        }
                    });
                    for i in operands.drain(..) {
                        self.note(i, Web::OBSERVED, m)?;
                    }
                }
            }
            for (v, web) in read {
                if let Some(Value::Inst(i)) = v {
                    self.note(i, web, m)?;
                }
            }
        }
        Ok(())
    }

    /// Note that choice `id` may be `v`.
    fn chosen(&mut self, id: InstId, v: Value, m: &mut Meter) -> Result<(), Error> {
        match v {
            Value::Inst(i) => self.join(id, i, m),
            _ => self.note(id, self.constant(v), m),
        }
    }

    /// The pointer type of the web of handles `i` belongs to.
    fn pointer(&mut self, i: InstId, m: &mut Meter) -> Result<Option<TypeId>, Error> {
        let top = self.top(i, m)?;
        let web = self.webs.get(top.index()).copied().unwrap_or_default();
        Ok(web.pointer.filter(|_| web.handle && !web.observed))
    }
}

impl Web {
    const OBSERVED: Web = Web {
        pointer: None,
        handle: false,
        observed: true,
    };

    /// This web with `other` in it too.
    fn with(self, other: Web) -> Web {
        let two = matches!((self.pointer, other.pointer), (Some(a), Some(b)) if a != b);
        Web {
            pointer: self.pointer.or(other.pointer),
            handle: self.handle || other.handle,
            observed: self.observed || other.observed || two,
        }
    }
}

/// The pointer whose bits an integer constant is.
enum Bits {
    /// This one's.
    Of(ConstId),
    /// None's: null, or a value of no meaning.
    None(Const),
}

/// The pointer whose bits integer constant `c` is, `None` of any other number.
fn pointer_of(consts: &ConstTable, c: ConstId) -> Option<Bits> {
    match &consts.get(c)?.value {
        Const::Expr(ConstExpr::Cast {
            op: CastOp::PtrToInt,
            ops: [p],
        }) => Some(Bits::Of(*p)),
        Const::Int(0) | Const::Null => Some(Bits::None(Const::Null)),
        Const::Undef => Some(Bits::None(Const::Undef)),
        Const::Poison => Some(Bits::None(Const::Poison)),
        _ => None,
    }
}

/// Make each web of handles in the body of entry `func` one of pointers (module docs). `arguments`
/// are the entry's, those the function constants removed included, and `samplers` its `constexpr`
/// samplers' states.
pub(super) fn expand(
    parts: &mut ModuleParts,
    func: FuncId,
    arguments: &Arguments,
    samplers: &BTreeSet<GlobalId>,
    m: &mut Meter,
) -> Result<(), Error> {
    let made = |i: &Inst| {
        let op = CastOp::IntToPtr;
        matches!(i.kind, InstKind::Cast { op: of, .. } if of == op)
    };
    let entry = parts.funcs.get(func).and_then(|f| f.body.as_deref());
    if arguments.0.is_empty()
        && samplers.is_empty()
        && !entry.is_some_and(|b| b.insts.values().any(made))
    {
        return Ok(());
    }
    scoped(m, |m, held| {
        let word = parts.types.intern(Type::Int(64), m)?;
        for space in [AddrSpace::Device, AddrSpace::Constant] {
            parts.types.intern(Type::Ptr { space }, m)?;
        }
        let types = entry_params(parts, func)?.to_vec();
        let body = (parts.funcs.get(func))
            .and_then(|f| f.body.as_deref())
            .ok_or_else(|| invariant("the entry has no body"))?;
        let conversion = |i: &Inst| matches!(i.kind, InstKind::Cast { .. }) || i.ty == word;
        if !body.insts.values().any(conversion) && samplers.is_empty() {
            return Ok(());
        }
        let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
        *held += layout_bytes(parts);
        let mut taken = BTreeSet::new();
        for (_, inst) in body.insts.iter() {
            m.tick(1)?;
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            let Callee::Air { op, .. } = &call.callee else {
                continue;
            };
            for (operand, &v) in op.signature().params().iter().zip(&call.args) {
                let handle = matches!(
                    operand,
                    Operand::Handle(HandleKind::Texture(_) | HandleKind::Sampler)
                );
                if let (true, Value::Inst(i)) = (handle, v) {
                    m.hold::<(InstId, InstId)>(held, 1)?;
                    taken.insert(i);
                }
            }
        }
        // What a taken choice of handles chooses between is a handle too.
        let mut left: Vec<InstId> = Vec::new();
        m.hold::<InstId>(held, taken.len())?;
        left.extend(&taken);
        while let Some(i) = left.pop() {
            m.tick(1)?;
            let mut sides: Vec<Value> = Vec::new();
            match body.insts.get(i).map(|i| &i.kind) {
                Some(InstKind::Phi { incoming, .. }) => sides.extend(incoming.iter().map(|x| x.0)),
                Some(InstKind::Select { t, f, .. }) => sides.extend([*t, *f]),
                Some(InstKind::Freeze(v)) => sides.push(*v),
                _ => {}
            }
            for v in sides {
                if let Value::Inst(i) = v {
                    m.hold::<(InstId, InstId, InstId)>(held, 1)?;
                    if taken.insert(i) {
                        left.push(i);
                    }
                }
            }
        }
        let mut above: Vec<InstId> = Vec::new();
        m.hold::<InstId>(held, body.insts.len())?;
        above.extend(body.insts.ids());
        let mut search = Search {
            body,
            parts,
            types: &types,
            layouts: &layouts,
            arguments,
            samplers,
            taken,
            word,
            above,
            webs: filled(m, held, body.insts.len(), Web::default())?,
        };
        search.run(m)?;
        // Each instruction to make one of pointers, and their type.
        let mut found: Vec<(InstId, TypeId)> = Vec::new();
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let ty = match &inst.kind {
                InstKind::Store {
                    val: Value::Const(c),
                    ..
                } => match pointer_of(&parts.consts, *c) {
                    Some(Bits::Of(p)) if search.is_handle(Value::Const(p)) => parts.consts.ty(p),
                    _ => None,
                },
                InstKind::Cast {
                    op: CastOp::IntToPtr,
                    v: Value::Inst(i),
                } => search.pointer(*i, m)?,
                _ if inst.ty == word => search.pointer(id, m)?,
                _ => None,
            };
            if let Some(ty) = ty {
                push(&mut found, (id, ty), m, held)?;
            }
        }
        if found.is_empty() {
            return Ok(());
        }
        let mut edit = BodyEdit::keep_all(body, m, held)?;
        for (id, ty) in found {
            m.tick(1)?;
            let inst = (body.insts.get(id)).ok_or_else(|| invariant("instruction ids"))?;
            if let InstKind::Cast { v, .. } = inst.kind {
                // A conversion either way is the pointer.
                edit.replace(id, v);
                continue;
            }
            let mut kind = inst.kind.clone();
            let mut pointers = Ok(());
            let mut pointer = |v: &mut Value| {
                let Value::Const(c) = *v else { return };
                let value = match pointer_of(&parts.consts, c) {
                    Some(Bits::Of(p)) => {
                        *v = Value::Const(p);
                        return;
                    }
                    Some(Bits::None(value)) => value,
                    None => return,
                };
                match parts.consts.intern(Constant { ty, value }, m) {
                    Ok(p) => *v = Value::Const(p),
                    Err(e) => pointers = Err(e),
                }
            };
            match &mut kind {
                InstKind::Phi { incoming, .. } => {
                    incoming.iter_mut().for_each(|x| pointer(&mut x.0))
                }
                InstKind::Select { t, f, .. } => {
                    pointer(t);
                    pointer(f);
                }
                InstKind::Freeze(v) | InstKind::Store { val: v, .. } => pointer(v),
                _ => {}
            }
            pointers?;
            if !matches!(kind, InstKind::Store { .. }) {
                edit.retype.insert(id, ty);
            }
            edit.rewrite.insert(id, kind);
        }
        let new = rebuilt(body, &edit, &|c| c, m)?;
        let f = (parts.funcs.get_mut(func)).ok_or_else(|| invariant("entry out of range"))?;
        f.set_body(new, m);
        Ok(())
    })
}
