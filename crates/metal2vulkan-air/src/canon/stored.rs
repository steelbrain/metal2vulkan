//! Which globals a static initializer stores to, read from its instructions alone: what
//! [`super::static_init`] leaves unknown where it cannot follow the initializer.

use std::collections::BTreeSet;

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, LlvmIntrinsic};
use crate::ir::{AddrSpace, Arena, Body, Call, Callee, CastOp, Const, ConstExpr, ConstId};
use crate::ir::{ConstTable, FuncId, Function, GlobalId, Idx, InstKind, Type, TypeId};
use crate::ir::{TypeTable, Value};

use super::sccp::is_pure;

/// A module's functions and what their operands name.
#[derive(Clone, Copy)]
pub(super) struct Code<'a> {
    pub types: &'a TypeTable,
    pub consts: &'a ConstTable,
    pub funcs: &'a Arena<FuncId, Function>,
}

impl<'a> Code<'a> {
    fn body(&self, f: FuncId) -> Option<&'a Body> {
        self.funcs.get(f)?.body.as_deref()
    }

    /// The global constant `c` is an address in.
    fn root(&self, mut c: ConstId) -> Option<GlobalId> {
        loop {
            c = match &self.consts.get(c)?.value {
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

    /// The global address `v` of `body` points into, through `getelementptr`s and pointer casts.
    fn place(&self, body: &Body, mut v: Value) -> Option<GlobalId> {
        loop {
            let i = match v {
                Value::Const(c) => return self.root(c),
                Value::Inst(i) => i,
                Value::Arg(_) => return None,
            };
            v = match body.insts.get(i)?.kind {
                InstKind::Gep { base, .. } => base,
                InstKind::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    v,
                } => v,
                _ => return None,
            };
        }
    }

    /// The type of `v`, a value of function `f`.
    fn ty(&self, f: FuncId, v: Value) -> Option<TypeId> {
        match v {
            Value::Const(c) => self.consts.ty(c),
            Value::Inst(i) => Some(self.body(f)?.insts.get(i)?.ty),
            Value::Arg(a) => match self.types.get(self.funcs.get(f)?.ty)? {
                Type::Function { params, .. } => params.get(a.index()).copied(),
                _ => None,
            },
        }
    }

    /// Whether a call of function `f` is arithmetic: its value is its arguments' alone, no address
    /// among them.
    pub fn arithmetic(&self, f: FuncId, call: &Call) -> bool {
        let op = matches!(
            call.callee,
            Callee::Air {
                op: AirIntrinsic::Math(_)
                    | AirIntrinsic::Convert(_)
                    | AirIntrinsic::Pack(_)
                    | AirIntrinsic::Interleave(_)
                    | AirIntrinsic::BoolReduce(_),
                ..
            } | Callee::Llvm {
                op: LlvmIntrinsic::Float { .. }
                    | LlvmIntrinsic::Int { .. }
                    | LlvmIntrinsic::NarrowInt { .. }
                    | LlvmIntrinsic::Overflowing { .. }
                    | LlvmIntrinsic::Abs { .. }
                    | LlvmIntrinsic::Cttz { .. }
                    | LlvmIntrinsic::Ctlz { .. },
                ..
            }
        );
        let value = |v| {
            let ty = self.ty(f, v);
            ty.is_some_and(|t| self.types.ptr_space(t).is_none())
        };
        op && call.args.iter().all(|&a| value(a))
    }

    /// The address an instruction writes, if it is a plain store or a copy or fill of memory.
    fn written(kind: &InstKind) -> Option<Value> {
        match kind {
            InstKind::Store {
                ptr,
                volatile: false,
                atomic: None,
                ..
            } => Some(*ptr),
            InstKind::Call(call) => match call.callee {
                Callee::Llvm {
                    op:
                        LlvmIntrinsic::Memcpy {
                            volatile: false, ..
                        }
                        | LlvmIntrinsic::Memset {
                            volatile: false, ..
                        },
                    ..
                } => call.args.first().copied(),
                _ => None,
            },
            _ => None,
        }
    }

    /// The globals initializer `f` stores to, itself or through the functions it calls. `None`
    /// where the initializer does anything but arithmetic, loads, writes to globals whose addresses
    /// its instructions state and writes to thread memory.
    pub fn stored(&self, f: FuncId, m: &mut Meter) -> Result<Option<BTreeSet<GlobalId>>, Error> {
        let mut stored = BTreeSet::new();
        let mut seen = BTreeSet::from([f]);
        let mut work = vec![f];
        while let Some(f) = work.pop() {
            let Some(body) = self.body(f) else {
                return Ok(None);
            };
            for inst in body.insts.values() {
                m.tick(1)?;
                if let Some(to) = Code::written(&inst.kind) {
                    match self.place(body, to) {
                        Some(g) => {
                            stored.insert(g);
                        }
                        None if self.thread(f, to) => {}
                        None => return Ok(None),
                    }
                    continue;
                }
                match &inst.kind {
                    InstKind::Call(call) => match call.callee {
                        Callee::Direct(callee) => {
                            if seen.insert(callee) {
                                work.push(callee);
                            }
                        }
                        Callee::Air {
                            op: AirIntrinsic::FunctionConstant(_),
                            ..
                        } => {}
                        _ if self.arithmetic(f, call) => {}
                        _ => return Ok(None),
                    },
                    InstKind::Alloca { .. } => {}
                    kind if is_pure(kind) || kind.is_terminator() => {}
                    _ => return Ok(None),
                }
            }
        }
        Ok(Some(stored))
    }

    /// Whether `v`, a value of function `f`, is an address of thread memory.
    fn thread(&self, f: FuncId, v: Value) -> bool {
        let space = self.ty(f, v).and_then(|t| self.types.ptr_space(t));
        space == Some(AddrSpace::Thread)
    }
}
