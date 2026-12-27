//! Typed instruction constructors, one file per family.
//!
//! Every constructor checks the opcode's typing rules against its operands' types, derives the
//! result type (interning it when new), and only then appends the instruction, so a rejected call
//! leaves the function unchanged apart from possibly-interned helper types and constants. Errors
//! are [`BuildError::Operand`] naming the opcode and the violated [`OperandRule`]; operand
//! positions in the rule are the constructor's argument positions (0-based).
//!
//! Families: [`arith`] (unary, binary, select, bit fields), [`convert`], [`composite`],
//! [`memory`] (access chains, array length, copies, calls), [`atomic`] (atomics, texel pointers,
//! barriers), [`image`] (sampling, fetch, gather, read/write, queries, derivatives), [`group`]
//! (subgroup operations), [`glsl`] (`GLSL.std.450`), [`misc`] (undef, helper invocation,
//! interlock), [`mesh`] (a mesh pipeline's output counts and launch), and [`ray`] (ray queries).

pub mod arith;
pub mod atomic;
pub mod composite;
pub mod convert;
pub mod glsl;
pub mod group;
pub mod image;
pub mod memory;
pub mod mesh;
pub mod misc;
pub mod ray;

#[cfg(test)]
mod tests;

use crate::spirv::builder::function::FunctionBuilder;
use crate::spirv::builder::module::BlockDraft;
use crate::spirv::error::{BResult, BuildError, EntryRule, OperandRule};
use crate::spirv::ids::{ConstId, TypeId, Value};
use crate::spirv::ir::{
    ConstKind, Constant, ConvOp, EntryPoint, ExecModel, Inst, ModelNeed, Terminator, Type,
    ValueOrigin,
};

/// The component class of a scalar or vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Bool,
    Int { signed: bool },
    Float,
}

/// The numeric shape of a scalar or vector type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Num {
    pub kind: Kind,
    /// Component width in bits (1 for `bool`).
    pub width: u8,
    /// Component count (1 for a scalar).
    pub n: u8,
    /// The component type.
    pub elem: TypeId,
    /// The whole type.
    pub ty: TypeId,
}

impl Num {
    pub fn is_int(&self) -> bool {
        matches!(self.kind, Kind::Int { .. })
    }
    pub fn is_uint(&self) -> bool {
        self.kind == Kind::Int { signed: false }
    }
    pub fn is_sint(&self) -> bool {
        self.kind == Kind::Int { signed: true }
    }
    pub fn is_float(&self) -> bool {
        self.kind == Kind::Float
    }
    pub fn is_bool(&self) -> bool {
        self.kind == Kind::Bool
    }
    pub fn is_scalar(&self) -> bool {
        self.n == 1
    }
    pub fn is_vector(&self) -> bool {
        self.n > 1
    }
    /// Same class (ignoring integer signedness), width, and component count.
    pub fn same_shape(&self, o: &Num) -> bool {
        self.class() == o.class() && self.width == o.width && self.n == o.n
    }
    fn class(&self) -> u8 {
        match self.kind {
            Kind::Bool => 0,
            Kind::Int { .. } => 1,
            Kind::Float => 2,
        }
    }
}

pub(crate) fn err(op: crate::spv::Op, rule: OperandRule) -> BuildError {
    BuildError::Operand { op, rule }
}

/// An operand position, saturated into the rule's `u8`.
pub(crate) fn index(i: usize) -> u8 {
    u8::try_from(i).unwrap_or(u8::MAX)
}

impl FunctionBuilder<'_> {
    /// The numeric shape of type `ty`, if it is a scalar or vector.
    pub(crate) fn num_of(&self, ty: TypeId) -> BResult<Option<Num>> {
        let types = self.mb().types();
        let (elem, n) = match types.get(ty)? {
            Type::Vector { elem, len } => (*elem, *len),
            _ => (ty, 1),
        };
        let (kind, width) = match types.get(elem)? {
            Type::Bool => (Kind::Bool, 1),
            Type::Int { width, signed } => (Kind::Int { signed: *signed }, *width),
            Type::Float { width } => (Kind::Float, *width),
            _ => return Ok(None),
        };
        Ok(Some(Num {
            kind,
            width,
            n,
            elem,
            ty,
        }))
    }

    /// The numeric shape of value `v`, if it is a scalar or vector.
    pub(crate) fn num(&self, v: Value) -> BResult<Option<Num>> {
        self.num_of(self.value_ty(v)?)
    }

    /// Operand `i` (`v`) must be a scalar or vector satisfying `pred`, else `Category(i)`.
    pub(crate) fn want(
        &self,
        op: crate::spv::Op,
        i: u8,
        v: Value,
        pred: impl Fn(&Num) -> bool,
    ) -> BResult<Num> {
        match self.num(v)? {
            Some(n) if pred(&n) => Ok(n),
            _ => Err(err(op, OperandRule::Category(i))),
        }
    }

    /// Intern `bool` (`n == 1`) or a `bool` vector.
    pub(crate) fn bool_ty(&mut self, n: u8) -> BResult<TypeId> {
        let b = self.module().ty(Type::Bool)?;
        self.vec_of(b, n)
    }

    /// [`ModuleBuilder::vec_of`](crate::spirv::builder::ModuleBuilder::vec_of).
    pub(crate) fn vec_of(&mut self, elem: TypeId, n: u8) -> BResult<TypeId> {
        self.module().vec_of(elem, n)
    }

    /// [`ModuleBuilder::uint_ty`](crate::spirv::builder::ModuleBuilder::uint_ty).
    pub(crate) fn uint_ty(&mut self, width: u8) -> BResult<TypeId> {
        self.module().uint_ty(width)
    }

    /// [`ModuleBuilder::f32_ty`](crate::spirv::builder::ModuleBuilder::f32_ty).
    pub(crate) fn f32_ty(&mut self) -> BResult<TypeId> {
        self.module().f32_ty()
    }

    /// [`ModuleBuilder::u32_const`](crate::spirv::builder::ModuleBuilder::u32_const).
    pub(crate) fn u32_const(&mut self, v: u32) -> BResult<ConstId> {
        self.module().u32_const(v)
    }

    /// [`ModuleBuilder::scalar_value`](crate::spirv::builder::ModuleBuilder::scalar_value).
    pub(crate) fn scalar_value(&mut self, ty: TypeId, bits: u64) -> BResult<Value> {
        self.module().scalar_value(ty, bits)
    }

    /// [`ModuleBuilder::u32_value`](crate::spirv::builder::ModuleBuilder::u32_value).
    pub(crate) fn u32_value(&mut self, v: u32) -> BResult<Value> {
        self.module().u32_value(v)
    }

    /// The value of the unsigned 64-bit constant `v`.
    pub(crate) fn u64_value(&mut self, v: u64) -> BResult<Value> {
        let ty = self.uint_ty(64)?;
        self.scalar_value(ty, v)
    }

    /// The value of the 32-bit float constant `v`.
    pub(crate) fn f32_value(&mut self, v: f32) -> BResult<Value> {
        let ty = self.f32_ty()?;
        self.scalar_value(ty, u64::from(v.to_bits()))
    }

    /// The bits of `v` when it is a plain (non-specialization) scalar constant.
    pub(crate) fn const_scalar(&self, v: Value) -> BResult<Option<u64>> {
        match self.origin(v)? {
            ValueOrigin::Const(c) => Ok(self.mb().consts().scalar_bits(c).map(|b| b.0)),
            _ => Ok(None),
        }
    }

    /// Whether `v` is a plain (non-specialization) constant of any shape.
    pub(crate) fn is_plain_const(&self, v: Value) -> BResult<bool> {
        match self.origin(v)? {
            ValueOrigin::Const(c) => Ok(matches!(
                self.mb().consts().get(c)?.kind,
                ConstKind::Plain(_)
            )),
            _ => Ok(false),
        }
    }

    /// Whether `v` is a constant, a specialization constant included.
    pub(crate) fn is_const(&self, v: Value) -> BResult<bool> {
        Ok(matches!(self.origin(v)?, ValueOrigin::Const(_)))
    }

    /// The bits of lane `lane` of `v` (0 of a scalar) where that lane is a plain constant: `v` is
    /// one, or the lowering noted the inserts that put the vector together.
    pub(crate) fn literal_lane(&self, mut v: Value, lane: u32) -> BResult<Option<u64>> {
        while let Some((vector, element, at)) = self.insert_of(v) {
            v = vector;
            if at == lane {
                v = element;
                break;
            }
        }
        let ValueOrigin::Const(c) = self.origin(v)? else {
            return Ok(None);
        };
        let consts = self.mb().consts();
        Ok(match &consts.get(c)?.kind {
            ConstKind::Plain(Constant::Scalar { bits, .. }) => Some(bits.0),
            ConstKind::Plain(Constant::Null { .. }) => Some(0),
            ConstKind::Plain(Constant::Composite { parts, .. }) => parts
                .get(lane as usize)
                .and_then(|&part| consts.scalar_bits(part))
                .map(|bits| bits.0),
            _ => None,
        })
    }

    /// Where `v` comes from.
    pub(crate) fn origin(&self, v: Value) -> BResult<ValueOrigin> {
        self.mb()
            .values
            .get(v.index())
            .map(|d| d.origin)
            .ok_or(BuildError::Dangling(crate::spirv::error::Dangling::Value(
                v,
            )))
    }

    /// The instruction whose result `v` is; `None` of a constant, a parameter, a variable and a phi. A
    /// block's results rise in the order they were appended, so this is a binary search.
    fn inst_of(&self, v: Value) -> BResult<Option<&Inst>> {
        let ValueOrigin::Inst(block) = self.origin(v)? else {
            return Ok(None);
        };
        let mut insts = self
            .mb()
            .blocks
            .get(block.index())
            .map_or(&[][..], |b| &b.insts);
        loop {
            let (low, high) = insts.split_at(insts.len() / 2);
            // The first instruction from the middle on that has a result.
            let first = (high.iter().enumerate()).find_map(|(k, n)| Some((k, n.result?, &n.inst)));
            match first {
                Some((_, of, inst)) if of == v => return Ok(Some(inst)),
                Some((k, of, _)) if of < v => insts = high.get(k + 1..).unwrap_or_default(),
                _ if low.is_empty() => return Ok(None),
                _ => insts = low,
            }
        }
    }

    /// The 32-bit integer, or vector of them, that 64-bit `v` widens, and whether by its sign.
    pub(crate) fn widened_word(&self, v: Value) -> BResult<Option<(Value, bool)>> {
        let (a, signed) = match self.inst_of(v)? {
            Some(&Inst::Convert {
                op: ConvOp::UConvert,
                a,
                ..
            }) => (a, false),
            Some(&Inst::Convert {
                op: ConvOp::SConvert,
                a,
                ..
            }) => (a, true),
            _ => return Ok(None),
        };
        let (from, to) = (self.num(a)?, self.num(v)?);
        let words = from.is_some_and(|n| n.width == 32) && to.is_some_and(|n| n.width == 64);
        Ok(words.then_some((a, signed)))
    }

    /// Append `inst` with a result of type `ty`.
    pub(crate) fn emit(&mut self, inst: Inst, ty: TypeId) -> BResult<Value> {
        self.append(inst, Some(ty))?
            .ok_or(BuildError::IdSpaceExhausted)
    }

    /// Append `inst`, which has no result.
    pub(crate) fn emit_void(&mut self, inst: Inst) -> BResult<()> {
        self.append(inst, None).map(|_| ())
    }
}

/// Check every instruction's [`ModelNeed`] against the entry point (called by `finalize`, when the
/// entry point and every function are known). Modules are compiled per entry, so every block
/// belongs to the entry's call tree or is dead code that must be valid for it anyway. `is_subpass`
/// says whether an image value is a `SubpassData` image, whose reads are fragment-only
/// (VUID-StandaloneSpirv-SubpassData-04660).
pub(super) fn check_entry_model(
    blocks: &[BlockDraft],
    entry: &EntryPoint,
    is_subpass: impl Fn(Value) -> BResult<bool>,
) -> BResult<()> {
    let frag = entry.model == ExecModel::Fragment;
    let interlock = frag && entry.modes.iter().any(|m| m.is_interlock());
    for b in blocks {
        // A task entry launches its mesh workgroups from the entry function itself.
        let launch = matches!(b.term, Some(Terminator::EmitMeshTasks { .. }));
        if launch && (entry.model != ExecModel::TaskEXT || b.func != entry.func) {
            return Err(BuildError::Entry(EntryRule::InstructionForModel(
                crate::spv::Op::EmitMeshTasksEXT,
            )));
        }
        for node in &b.insts {
            let need = match &node.inst {
                Inst::ImageRead { image, .. } if is_subpass(*image)? => Some(ModelNeed::Fragment),
                inst => inst.model_need(),
            };
            let Some(need) = need else {
                continue;
            };
            let ok = match need {
                ModelNeed::Fragment => frag,
                ModelNeed::Interlock => interlock,
                ModelNeed::WorkgroupScope => matches!(
                    entry.model,
                    ExecModel::GLCompute | ExecModel::TaskEXT | ExecModel::MeshEXT
                ),
                ModelNeed::Mesh => entry.model == ExecModel::MeshEXT,
            };
            if !ok {
                let op = node.inst.opcode();
                return Err(BuildError::Entry(EntryRule::InstructionForModel(op)));
            }
        }
    }
    Ok(())
}
