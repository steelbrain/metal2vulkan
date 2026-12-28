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
//! (an element of a texture or sampler table, an argument's, an argument buffer's member's or a
//! `constexpr` sampler's, one a texture or sampler operation takes, or one that choices or a place of
//! thread memory hold beside such a one), the web is made one of pointers: each load loads the
//! pointer, each choice chooses between pointers, and each conversion is the pointer itself. The bits
//! are the same, so every store writes what it did. A web with any other use (arithmetic, a compare)
//! observes a handle's bits, and stays as it was. A body of no texture or sampler argument, no
//! argument buffer, no `constexpr` sampler and no `inttoptr` has no such web.

use std::collections::btree_map::{BTreeMap, Entry};
use std::collections::BTreeSet;

use crate::abi::{ParamBinding, ParamRole};
use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{HandleKind, Operand};
use crate::ir::gep::{self, Step};
use crate::ir::{
    AddrSpace, Align, ArgIdx, Body, Callee, CastOp, Const, ConstExpr, ConstId, ConstTable,
};
use crate::ir::{
    Constant, FuncId, GlobalId, Idx, Inst, InstId, InstKind, ModuleParts, Type, TypeId,
};
use crate::ir::{TypeLayouts, Value};

use super::forward::layout_bytes;
use super::handle_fields::Fields;
use super::pieces::{offset_from, STEPS};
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
    /// Something else observes one of its integers, or its pointers are of two types.
    observed: bool,
}

/// Disjoint sets of a body's instructions: per instruction, one of the same set nearer to the one that
/// stands for it, itself for that one.
struct Sets(Vec<InstId>);

impl Sets {
    /// Each of `body`'s instructions alone.
    fn of(body: &Body, m: &mut Meter, held: &mut usize) -> Result<Sets, Error> {
        let mut above = Vec::new();
        m.hold::<InstId>(held, body.insts.len())?;
        above.extend(body.insts.ids());
        Ok(Sets(above))
    }

    /// The instruction that stands for the set of `i`, the path to it halved.
    fn top(&mut self, mut i: InstId, m: &mut Meter) -> Result<InstId, Error> {
        loop {
            m.tick(1)?;
            let up = self.0.get(i.index()).copied().unwrap_or(i);
            if up == i {
                return Ok(i);
            }
            let next = self.0.get(up.index()).copied().unwrap_or(up);
            if let Some(slot) = self.0.get_mut(i.index()) {
                *slot = next;
            }
            i = next;
        }
    }

    /// Join the sets of `a` and `b`: the instruction that stands for both, and the one that did for
    /// the other, where they were two.
    fn join(
        &mut self,
        a: InstId,
        b: InstId,
        m: &mut Meter,
    ) -> Result<Option<(InstId, InstId)>, Error> {
        let (a, b) = (self.top(a, m)?, self.top(b, m)?);
        let (up, down) = (a.min(b), a.max(b));
        if up == down {
            return Ok(None);
        }
        if let Some(slot) = self.0.get_mut(down.index()) {
            *slot = up;
        }
        Ok(Some((up, down)))
    }
}

/// The search for the webs of `body`.
struct Search<'a> {
    body: &'a Body,
    parts: &'a ModuleParts,
    /// The types of the entry's parameters.
    types: &'a [TypeId],
    layouts: &'a TypeLayouts,
    arguments: &'a Arguments,
    fields: &'a Fields<'a>,
    /// Per load and store, whether it is one of a handle in an argument buffer
    /// ([`Fields::handles`]).
    in_fields: Vec<bool>,
    samplers: &'a BTreeSet<GlobalId>,
    /// The type of a 64-bit integer.
    word: TypeId,
    /// The integers of one web, and per instruction that stands for its web, the web.
    joined: Sets,
    webs: Vec<Web>,
    /// The pointers and integers that are handles all if one is, and per instruction that stands for
    /// such, whether one is for certain.
    kinds: Sets,
    handles: Vec<bool>,
}

impl Search<'_> {
    /// Note `what` of the web of `i`, an instruction the search follows; nothing of any other.
    fn note(&mut self, i: InstId, what: Web, m: &mut Meter) -> Result<(), Error> {
        let top = self.joined.top(i, m)?;
        if let Some(web) = self.webs.get_mut(top.index()) {
            *web = web.with(what);
        }
        Ok(())
    }

    /// Join the webs of `a` and `b`.
    fn join(&mut self, a: InstId, b: InstId, m: &mut Meter) -> Result<(), Error> {
        if let Some((up, down)) = self.joined.join(a, b, m)? {
            let under = self.webs.get(down.index()).copied().unwrap_or_default();
            self.note(up, under, m)?;
        }
        Ok(())
    }

    fn ty_of(&self, v: Value) -> Option<TypeId> {
        self.body.value_ty(&self.parts.consts, self.types, v)
    }

    /// Whether `v` is a handle by what it is alone.
    fn is_handle(&self, v: Value) -> bool {
        match v {
            Value::Arg(a) => self.arguments.space(a, false).is_some(),
            Value::Const(c) => {
                addressed(&self.parts.consts, c).is_some_and(|g| self.samplers.contains(&g))
            }
            Value::Inst(i) => match self.body.insts.get(i).map(|i| &i.kind) {
                Some(InstKind::Load { ptr, .. }) => {
                    self.element(*ptr).is_some() || self.is_in_fields(i)
                }
                _ => false,
            },
        }
    }

    fn is_in_fields(&self, i: InstId) -> bool {
        self.in_fields.get(i.index()) == Some(&true)
    }

    fn element(&self, v: Value) -> Option<TypeId> {
        let space = self
            .arguments
            .element(self.body, self.parts, self.layouts, v)?;
        self.parts.types.lookup(&Type::Ptr { space })
    }

    /// Whether access `i`, at address `v`, that states `align` is aligned as a pointer's own: by
    /// what it states, or as some whole number of handles into a table, an argument buffer or a
    /// stack allocation that holds pointers. The compiler states 4 bytes where it turns a copy of a
    /// struct so aligned into the accesses of its members.
    fn aligned(&self, i: InstId, v: Value, align: Option<Align>) -> bool {
        let (body, parts, layouts) = (self.body, self.parts, self.layouts);
        if aligned(align) || self.element(v).is_some() || self.is_in_fields(i) {
            return true;
        }
        match whole_handles_from(body, parts, layouts, v) {
            Some(Value::Arg(a)) => self.fields.contains(a),
            Some(Value::Inst(i)) => match body.insts.get(i).map(|i| &i.kind) {
                Some(InstKind::Alloca { ty, align, .. }) => {
                    aligned(*align) || parts.types.holds_pointer(*ty)
                }
                _ => false,
            },
            _ => false,
        }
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
                observed: false,
            },
            Some(Bits::None(_)) => Web::default(),
            None => Web::OBSERVED,
        }
    }

    /// Find which pointers and integers are handles for certain. Those that choices join, those a
    /// conversion makes of each other and those one place in memory holds are of one kind: one of
    /// them that is read out of a table or an argument buffer's member, or that a texture or sampler
    /// operation takes, tells of all.
    fn certain(&mut self, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        let (body, parts, layouts) = (self.body, self.parts, self.layouts);
        // The first one met at each place, by what its address is made from and how far past it.
        let mut places: BTreeMap<(Value, u64), InstId> = BTreeMap::new();
        for (id, inst) in body.insts.iter() {
            m.tick(1)?;
            let mut place = None;
            match &inst.kind {
                InstKind::Store {
                    val: Value::Inst(i),
                    ptr,
                    ..
                } if self.holds(body.insts.get(*i).map(|i| i.ty)) => place = Some((*ptr, *i)),
                InstKind::Call(call) => {
                    let Callee::Air { op, .. } = &call.callee else {
                        continue;
                    };
                    for (operand, &v) in op.signature().params().iter().zip(&call.args) {
                        let handle = matches!(
                            operand,
                            Operand::Handle(HandleKind::Texture(_) | HandleKind::Sampler)
                        );
                        if let (true, Value::Inst(i)) = (handle, v) {
                            self.tell(i, m)?;
                        }
                    }
                }
                _ if !self.holds(Some(inst.ty)) => {}
                InstKind::Phi { incoming, .. } => {
                    for (v, _) in incoming.iter() {
                        self.alike(id, *v, m)?;
                    }
                }
                InstKind::Select { t, f, .. } => {
                    self.alike(id, *t, m)?;
                    self.alike(id, *f, m)?;
                }
                InstKind::Freeze(v)
                | InstKind::Cast {
                    op: CastOp::PtrToInt | CastOp::IntToPtr,
                    v,
                } => self.alike(id, *v, m)?,
                InstKind::Load { ptr, .. } => {
                    if self.is_handle(Value::Inst(id)) {
                        self.tell(id, m)?;
                    }
                    place = Some((*ptr, id));
                }
                _ => {}
            }
            let at = place.and_then(|(ptr, i)| Some((offset_from(body, parts, layouts, ptr)?, i)));
            if let Some((at, i)) = at {
                match places.entry(at) {
                    Entry::Occupied(first) => self.alike(*first.get(), Value::Inst(i), m)?,
                    Entry::Vacant(to) => {
                        m.hold::<((Value, u64), InstId)>(held, 2)?;
                        to.insert(i);
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether a value of type `ty` may hold a handle: a pointer, or an integer as wide.
    fn holds(&self, ty: Option<TypeId>) -> bool {
        ty.is_some_and(|ty| ty == self.word || self.parts.types.ptr_space(ty).is_some())
    }

    /// Note that `i` is a handle.
    fn tell(&mut self, i: InstId, m: &mut Meter) -> Result<(), Error> {
        let top = self.kinds.top(i, m)?;
        if let Some(handle) = self.handles.get_mut(top.index()) {
            *handle = true;
        }
        Ok(())
    }

    /// Note that `v` is a handle if `id` is.
    fn alike(&mut self, id: InstId, v: Value, m: &mut Meter) -> Result<(), Error> {
        let v = match v {
            Value::Const(c) => match pointer_of(&self.parts.consts, c) {
                Some(Bits::Of(p)) => Value::Const(p),
                _ => v,
            },
            v => v,
        };
        let Value::Inst(i) = v else {
            return match self.is_handle(v) {
                true => self.tell(id, m),
                false => Ok(()),
            };
        };
        if let Some((up, down)) = self.kinds.join(id, i, m)? {
            if self.handles.get(down.index()) == Some(&true) {
                self.tell(up, m)?;
            }
        }
        Ok(())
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
                    let plain = !*volatile && atomic.is_none() && self.aligned(id, *ptr, *align);
                    let element = plain.then(|| self.element(*ptr)).flatten();
                    let web = Web {
                        pointer: element,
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
                } if self.aligned(id, *ptr, *align) => {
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
        let top = self.joined.top(i, m)?;
        let web = self.webs.get(top.index()).copied().unwrap_or_default();
        let kind = self.kinds.top(i, m)?;
        let handle = self.handles.get(kind.index()) == Some(&true);
        Ok(web.pointer.filter(|_| handle && !web.observed))
    }
}

impl Web {
    const OBSERVED: Web = Web {
        pointer: None,
        observed: true,
    };

    /// This web with `other` in it too.
    fn with(self, other: Web) -> Web {
        let two = matches!((self.pointer, other.pointer), (Some(a), Some(b)) if a != b);
        Web {
            pointer: self.pointer.or(other.pointer),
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
/// and `fields` are the entry's, those the function constants removed included, and `samplers` its
/// `constexpr` samplers' states.
pub(super) fn expand(
    parts: &mut ModuleParts,
    func: FuncId,
    (arguments, fields): (&Arguments, &Fields<'_>),
    samplers: &BTreeSet<GlobalId>,
    m: &mut Meter,
) -> Result<(), Error> {
    let made = |i: &Inst| {
        let op = CastOp::IntToPtr;
        matches!(i.kind, InstKind::Cast { op: of, .. } if of == op)
    };
    let entry = parts.funcs.get(func).and_then(|f| f.body.as_deref());
    if arguments.0.is_empty()
        && fields.is_empty()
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
        let mut search = Search {
            body,
            parts,
            types: &types,
            layouts: &layouts,
            arguments,
            fields,
            in_fields: fields.handles(body, parts, &layouts, m, held)?,
            samplers,
            word,
            joined: Sets::of(body, m, held)?,
            webs: filled(m, held, body.insts.len(), Web::default())?,
            kinds: Sets::of(body, m, held)?,
            handles: filled(m, held, body.insts.len(), false)?,
        };
        search.certain(m, held)?;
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
                // Stated less aligned than the pointer it stores.
                InstKind::Store {
                    val: Value::Inst(i),
                    align,
                    ..
                } if !aligned(*align) && body.insts.get(*i).is_some_and(|i| i.ty == word) => {
                    search.pointer(*i, m)?
                }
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
            if let InstKind::Load { align, .. } | InstKind::Store { align, .. } = &mut kind {
                if !aligned(*align) {
                    *align = Align::from_bytes(HANDLE_BYTES);
                }
            }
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
