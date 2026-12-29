//! Constants and the constant interner.
//!
//! Constants are module-level and interned: equal constants have equal [`ConstId`]s. As with
//! types, a constant may refer only to constants that already exist, so the constant graph is
//! acyclic and child ids precede parents. Globals and functions appear as operands only through
//! [`Const::GlobalAddr`] / [`Const::FuncAddr`], so every non-local operand is one `ConstId`.

use super::id::{Arena, ConstId, FuncId, GlobalId, TypeId};
use super::inst::{BinOp, CastOp, IntFlags, IntPredicate, Value};
use super::intern::{tag, Index};
use super::types::{Type, TypeTable};
use crate::budget::Meter;
use crate::error::{ConstantRecord, Error};
use crate::error::{InputError, InputErrorKind, Location, VerifyError};

/// A typed constant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Constant {
    /// The constant's type.
    pub ty: TypeId,
    /// The constant's value.
    pub value: Const,
}

/// The value of a [`Constant`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Const {
    /// An integer of at most 64 bits, zero-extended to them.
    Int(u64),
    /// An integer of a type of more than 64 bits ([`Type::Wide`]) that is not zero, which is
    /// `Null`: its 64-bit words up to the last that is not zero, the low one first.
    Wide(Box<[u64]>),
    /// A floating-point value's bit pattern, zero-extended to 64 bits.
    Float(u64),
    /// The null pointer or the all-zero value of any sized type (`zeroinitializer`).
    Null,
    /// `undef`: an unspecified value of the type, which may differ at each use.
    Undef,
    /// `poison`: the result of an operation whose preconditions failed.
    Poison,
    /// A struct, array, or vector; `DATA`/`STRING` records expand here.
    Aggregate(Box<[ConstId]>),
    /// The address of a global (typed `Ptr` in the global's space).
    GlobalAddr(GlobalId),
    /// The address of a function (typed `Ptr` in the thread space).
    FuncAddr(FuncId),
    /// A constant expression.
    Expr(ConstExpr),
    /// An inline assembly expression (`asm`), typed `ptr`: only ever the callee of a call, at the
    /// call's function type. The IR keeps its strings and flags as written and gives it no
    /// meaning. Decode drops a call of the empty `asm sideeffect "", ""` (`bitcode::function`);
    /// canonicalization refuses a call of any other that an entry reaches.
    InlineAsm(Box<InlineAsm>),
    /// A constant the bitcode spells with a record this model has no form for, numbered apart from
    /// every other. Specialization refuses an entry that reads it (`Feature::Constant`).
    Unmodeled(ConstantRecord, u32),
}

/// The text and flags of an inline assembly expression ([`Const::InlineAsm`]), as LLVM's
/// `CST_CODE_INLINEASM` records spell them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InlineAsm {
    /// The assembly template.
    pub template: Box<[u8]>,
    /// The constraint string: the operands, results and clobbers.
    pub constraints: Box<[u8]>,
    /// `sideeffect`: the expression has effects its constraints do not list.
    pub side_effects: bool,
    /// `alignstack`: the stack is aligned for it.
    pub align_stack: bool,
    /// `inteldialect`: the template is in Intel syntax rather than AT&T.
    pub intel_dialect: bool,
    /// `unwind`: it may throw.
    pub can_throw: bool,
}

impl InlineAsm {
    /// The bytes it holds outside its box.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.template.len().saturating_add(self.constraints.len())
    }

    /// Its LLVM spelling: `asm`, the flags, then the quoted template and constraints, with LLVM's
    /// `\XX` escapes (`asm sideeffect "", ""`).
    pub fn spelling(&self) -> String {
        let mut out = String::from("asm");
        for (on, word) in [
            (self.side_effects, " sideeffect"),
            (self.align_stack, " alignstack"),
            (self.intel_dialect, " inteldialect"),
            (self.can_throw, " unwind"),
        ] {
            if on {
                out.push_str(word);
            }
        }
        for (i, text) in [&self.template, &self.constraints].into_iter().enumerate() {
            out.push_str(if i == 0 { " \"" } else { ", \"" });
            for &b in text.iter() {
                if (b.is_ascii_graphic() || b == b' ') && b != b'"' && b != b'\\' {
                    out.push(char::from(b));
                } else {
                    out.push_str(&format!("\\{b:02X}"));
                }
            }
            out.push('"');
        }
        out
    }
}

/// Whether `words`, the low one first, are an integer of `bits` bits, more than 64, as
/// [`Const::Wide`] holds one: not zero, with no word above the last that is not.
pub(super) fn fits_wide(words: &[u64], bits: u32) -> bool {
    let below = u32::try_from(words.len())
        .ok()
        .and_then(|n| n.checked_sub(1)?.checked_mul(64));
    match (words.last(), below.and_then(|b| bits.checked_sub(b))) {
        (Some(&last), Some(left @ 1..)) => last != 0 && (left >= 64 || last >> left == 0),
        _ => false,
    }
}

impl Const {
    /// The integer of `bits` bits, more than 64, whose 64-bit words are `words`, the low one first:
    /// `Null` where all are zero. `None` where it has more bits.
    pub(crate) fn wide(mut words: Vec<u64>, bits: u32) -> Option<Const> {
        while words.last() == Some(&0) {
            words.pop();
        }
        if words.is_empty() {
            return Some(Const::Null);
        }
        fits_wide(&words, bits).then(|| Const::Wide(words.into_boxed_slice()))
    }

    /// The constants this constant refers to directly.
    pub fn children(&self) -> &[ConstId] {
        match self {
            Const::Aggregate(elems) => elems,
            Const::Expr(e) => e.operands(),
            Const::Int(_)
            | Const::Wide(_)
            | Const::Float(_)
            | Const::Null
            | Const::Undef
            | Const::Poison
            | Const::GlobalAddr(_)
            | Const::FuncAddr(_)
            | Const::InlineAsm(_)
            | Const::Unmodeled(..) => &[],
        }
    }

    /// The bytes it holds outside its slot: its children's ids, or an inline assembly
    /// expression's box and strings, or a wide integer's words.
    pub(crate) fn heap_bytes(&self) -> usize {
        match self {
            Const::InlineAsm(a) => std::mem::size_of::<InlineAsm>().saturating_add(a.heap_bytes()),
            Const::Wide(words) => std::mem::size_of::<u64>().saturating_mul(words.len()),
            other => std::mem::size_of::<ConstId>().saturating_mul(other.children().len()),
        }
    }
}

/// A constant expression (`CE_CAST`, `CE_BINOP`, `CE_GEP`, `CE_CMP`, `CE_SELECT`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConstExpr {
    /// A cast of `ops[0]` to the constant's type.
    Cast {
        /// The cast operator.
        op: CastOp,
        /// The constant cast.
        ops: [ConstId; 1],
    },
    /// An integer binary operation over `ops[0]` and `ops[1]`.
    BinOp {
        /// The operator.
        op: BinOp,
        /// The integer wrap/exactness flags.
        flags: IntFlags,
        /// The left and right operands.
        ops: [ConstId; 2],
    },
    /// `getelementptr` over `src_ty`; `ops[0]` is the base, the rest are indices.
    Gep {
        /// The source element type: the first index steps over it, the rest index into it.
        src_ty: TypeId,
        /// `inbounds`: the address stays within the object the base points into.
        inbounds: bool,
        /// The base pointer, then the indices.
        ops: Box<[ConstId]>,
    },
    /// `icmp` of `ops[0]` and `ops[1]`, integers or addresses whose order the module does not know.
    Compare {
        /// The predicate.
        pred: IntPredicate,
        /// The left and right operands.
        ops: [ConstId; 2],
    },
    /// `select` on the `i1` `ops[0]`, a comparison's: `ops[1]` where it holds, else `ops[2]`.
    Select {
        /// The condition, then what it picks.
        ops: [ConstId; 3],
    },
}

impl ConstExpr {
    /// Every operand constant, in order.
    pub fn operands(&self) -> &[ConstId] {
        match self {
            ConstExpr::Cast { ops, .. } => ops,
            ConstExpr::BinOp { ops, .. } => ops,
            ConstExpr::Gep { ops, .. } => ops,
            ConstExpr::Compare { ops, .. } => ops,
            ConstExpr::Select { ops } => ops,
        }
    }
}

/// A malformed-constant error at module scope.
pub(crate) fn malformed_constant() -> Error {
    Error::InvalidInput(InputError::new(
        InputErrorKind::Verify(VerifyError::MalformedConstant),
        Location::module(),
    ))
}

/// The module's constant interner.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConstTable {
    consts: Arena<ConstId, Constant>,
    index: Index<ConstId>,
}

impl ConstTable {
    /// An empty table.
    pub fn new() -> ConstTable {
        ConstTable::default()
    }

    /// Intern `c`. Every constant it refers to must already exist; typing is checked by
    /// [`super::Module::new`], which also sees the types, globals, and functions.
    pub fn intern(&mut self, c: Constant, meter: &mut Meter) -> Result<ConstId, Error> {
        let tag = tag(&c);
        if let Some(id) = self.index.find(tag, |id| self.consts.get(id) == Some(&c)) {
            return Ok(id);
        }
        if !c.value.children().iter().all(|&e| self.consts.contains(e)) {
            return Err(malformed_constant());
        }
        meter.charge(c.value.heap_bytes())?;
        let id = self.consts.push(c, meter)?;
        self.index.insert(tag, id, meter)?;
        Ok(id)
    }

    /// Makes the constant at `id` `value`, of its type and naming no constant: whatever names `id`
    /// then names `value`, and `value` interned again is `id`.
    pub(crate) fn redefine(
        &mut self,
        id: ConstId,
        value: Const,
        meter: &mut Meter,
    ) -> Result<(), Error> {
        debug_assert!(value.children().is_empty(), "a constant of no other");
        let Some(ty) = self.ty(id) else {
            return Ok(());
        };
        let consts = &self.consts;
        let mut forget = |c: &Constant| {
            self.index
                .remove(tag(c), |other| consts.get(other) == Some(c));
        };
        if let Some(old) = consts.get(id) {
            forget(old);
        }
        let new = Constant { ty, value };
        forget(&new);
        self.index.insert(tag(&new), id, meter)?;
        if let Some(c) = self.consts.get_mut(id) {
            *c = new;
        }
        Ok(())
    }

    /// The id of `c` if it is interned.
    #[cfg(test)]
    pub fn lookup(&self, c: &Constant) -> Option<ConstId> {
        self.index.find(tag(c), |id| self.consts.get(id) == Some(c))
    }

    /// The constant at `id`.
    pub fn get(&self, id: ConstId) -> Option<&Constant> {
        self.consts.get(id)
    }

    /// The record of a constant the model has no form for, where the table holds one, or of a
    /// comparison or a choice, which only an instruction works out.
    pub(crate) fn unmodeled(&self) -> Option<ConstantRecord> {
        self.consts.values().find_map(|c| match c.value {
            Const::Unmodeled(record, _) => Some(record),
            Const::Expr(ConstExpr::Compare { .. }) => Some(ConstantRecord::Compare),
            Const::Expr(ConstExpr::Select { .. }) => Some(ConstantRecord::Select),
            _ => None,
        })
    }

    /// The inline assembly expression `v` is, if it is one.
    pub(crate) fn inline_asm(&self, v: Value) -> Option<&InlineAsm> {
        match v {
            Value::Const(c) => match &self.get(c)?.value {
                Const::InlineAsm(asm) => Some(asm),
                _ => None,
            },
            Value::Arg(_) | Value::Inst(_) => None,
        }
    }

    /// The value of integer constant `v`, zero-extended from its width; a null of an integer type
    /// is 0. `None` for anything else.
    pub(crate) fn int(&self, types: &TypeTable, v: Value) -> Option<u64> {
        let Value::Const(c) = v else { return None };
        let c = self.get(c)?;
        match (&c.value, types.get(c.ty)?) {
            (Const::Int(x), _) => Some(*x),
            (Const::Null, Type::Int(_)) => Some(0),
            _ => None,
        }
    }

    /// [`ConstTable::int`], sign-extended from the constant's width.
    pub(crate) fn signed_int(&self, types: &TypeTable, v: Value) -> Option<i64> {
        let x = self.int(types, v)?;
        let Value::Const(c) = v else { return None };
        let shift = 64 - u32::from(types.int_bits(self.ty(c)?)?);
        Some(((x << shift) as i64) >> shift)
    }

    /// The type of the constant at `id`.
    pub fn ty(&self, id: ConstId) -> Option<TypeId> {
        self.get(id).map(|c| c.ty)
    }

    /// Whether `id` is in range.
    pub fn contains(&self, id: ConstId) -> bool {
        self.consts.contains(id)
    }

    /// The number of constants.
    pub fn len(&self) -> usize {
        self.consts.len()
    }

    /// Whether there is no constant.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every `(id, constant)` in id order; children precede parents.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (ConstId, &Constant)> + '_ {
        self.consts.iter()
    }
}
