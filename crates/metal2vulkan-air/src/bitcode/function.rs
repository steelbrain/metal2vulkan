//! `FUNCTION` blocks: one function body per block.
//!
//! # Value numbering
//!
//! A function continues the module's value numbering: its arguments, then the constants of its
//! local `CONSTANTS` block, then one value per non-void instruction in record order. Void
//! instructions (stores, fences, terminators, void calls) take no value number, but every
//! instruction takes the next [`InstId`], so an [`InstId`] is its record index less the dropped
//! markers before it (see *Calls*). Module versions 1 and 2
//! encode most operands relative to the next value number (32-bit wrapping, as LLVM's reader
//! does), PHI operands as signed relative values, and switch case values and alloca sizes as
//! absolute ids.
//!
//! # Forward references
//!
//! An operand may name an instruction value later in the function (PHIs in loops, and any use in
//! a block laid out before its definition). Operands whose type the record does not fix carry an
//! explicit type then. A forward reference is decoded to a placeholder
//! `Value::Inst(InstId(u32::MAX - k))` for its entry `k` in a side table of `(value id, type)`;
//! placeholders lie above every real instruction id and are replaced once the function's last
//! record is read. A reference that is never defined, or whose definition has a different type,
//! is `BadValueRef`. No placeholder survives into the returned body.
//!
//! # Records
//!
//! Every record of the closed instruction set is decoded exactly as LLVM's reader lays it out.
//! Codes LLVM defines outside the set are `Unsupported(Instruction { .. })`, as are spellings
//! the IR cannot represent: vector GEPs, `inalloca`/`swifterror` allocas, label or metadata call
//! arguments, and calling conventions other than C and fast. `DEBUG_LOC`, `DEBUG_LOC_AGAIN`,
//! `BLOCKADDR_USERS`, and the debug records are skipped. Poison-generating flags the IR does not
//! keep (`nneg`, `trunc nuw/nsw`, `icmp samesign`, `getelementptr nusw/nuw`) and fast-math flags
//! on casts are dropped, which only removes poison and so refines the program; an unknown flag
//! bit is malformed. A call's calling convention is checked (C or fast) and not stored: the
//! callee's is.
//!
//! The typed-pointer spellings without an explicit type (pre-3.7 writers) of `load`, `load atomic`,
//! `call` and `getelementptr` (`GEP_OLD`, `INBOUNDS_GEP_OLD`), and the value's type of `STORE_OLD`,
//! `STOREATOMIC_OLD`, `ATOMICRMW_OLD` and `CMPXCHG_OLD`, take the type from their pointer operand,
//! as LLVM's reader does: every value carries LLVM's type id (`types::TypeIds`), its arguments'
//! from the function type, a constant's from its `SETTYPE`, a global's or function's a pointer
//! to the object it addresses, an instruction's as the reader's `ResTypeID` gives it
//! (`llvm/lib/Bitcode/Reader/BitcodeReader.cpp` at `llvmorg-23.1.2`), and the record's type is
//! that id's contained type. An `alloca` without the explicit-type bit names the pointer type it
//! yields, whose pointee it allocates. A `CMPXCHG_OLD` that does not state whether it is weak
//! (pre-3.5 writers) yields the loaded value alone, where the IR's yields it with the success bit,
//! and stays refused.
//!
//! # Calls
//!
//! A call to a declaration named `air.*`/`llvm.*` is decoded by `air::intrinsics`: each such
//! declaration is classified once when its module record is read, and each call binds its immediate
//! operands. A declaration whose own type is not the intrinsic's signature binds no call:
//! [`IntrinsicError::DeclaredSignatureMismatch`] names that declaration, at the function whose
//! body calls it, so the report says which spelling of the operation was read and where. Calls
//! to the markers `llvm.lifetime.*`, `llvm.assume`, `llvm.experimental.noalias.scope.decl`, and
//! the debug markers `llvm.dbg.value` and `llvm.dbg.declare` are dropped: their operands are read
//! and checked (each `metadata` operand must name module or function metadata), they take a
//! record number, which attachments refer to, but no instruction. So is a call of the one inline
//! assembly MSL accepts, `asm sideeffect "", ""` of type `void ()`, which assembles to nothing
//! (`executes_nothing`); a call of any other inline assembly stays an indirect call through its
//! constant. Metadata operands of any other call are refused.
//!
//! # Metadata
//!
//! A function's own `METADATA` block is decoded with the module-half decoder into a scratch
//! arena whose ids continue after the module's. A `METADATA_VALUE` there may name one of the
//! function's arguments or instructions (`LocalAsMetadata`, a debug marker's location), kept as
//! [`Md::Local`] with its type checked; LLVM writes the block before the instructions, so an
//! instruction it names is checked once the body is read, as a forward reference is: a value no
//! instruction of that type defines is `BadValueRef`. Attachments keep only `!llvm.loop` (as
//! [`LoopHints`], on terminators) and `!range` (as [`RangeMd`], on loads and calls); every other
//! kind is dropped. `USELIST` blocks are skipped: use-list order is an optimizer hint with no
//! semantics (a deviation, which lists no `USELIST` disposition; `llvm-as` writes them by default).

use std::collections::HashMap;

use super::attrs::AttrList;
use super::codes::*;
use super::constants::{self, binop, cast_op, int_flags, ConstCx};
use super::enum_attrs::SiteEnums;
use super::metadata::{self, MdCx, MdIds, MdKinds, MdValue, OperandType};
use super::module::align;
use super::stream::{signed_vbr, Item, Stream};
use super::types::{BitcodeTypes, TypeIds, NO_TYPE_ID};
use super::ModuleValue;
use crate::budget::Meter;
use crate::error::{BitcodeError, DiagName, InputError, InputErrorKind, IntrinsicError, Location};
use crate::error::{Error, Feature, InstructionForm, Limit};
use crate::intrinsics::{self, Bound, DeclClass, LegacyAlignmentError};
use crate::ir::{
    AddrSpace, Arena, Atomic, AtomicRmwOp, Block, BlockId, Body, Call, CallAttrs, Callee, CastOp,
    Const, ConstId, ConstTable, FastMath, FloatPredicate, FuncId, Function, Inst, InstId, InstKind,
    IntFlags, IntPredicate, LoopHints, Md, MdId, Ordering, ParamAttrs, RangeMd, Sym, Symbols,
    SyncScope, TailKind, Type, TypeId, TypeTable, Unroll, Value,
};
use crate::ir::{Global, GlobalId};

const B: u32 = FUNCTION_BLOCK;

/// `CALL` `CCInfo` bits (`CallMarkersFlags`).
const CALL_TAIL: u64 = 1 << 0;
const CALL_CCONV_SHIFT: u32 = 1;
const CALL_CCONV_MASK: u64 = 0x3FF << CALL_CCONV_SHIFT;
const CALL_MUSTTAIL: u64 = 1 << 14;
const CALL_EXPLICIT_TYPE: u64 = 1 << 15;
const CALL_NOTAIL: u64 = 1 << 16;
const CALL_FMF: u64 = 1 << 17;
const CALL_KNOWN: u64 =
    CALL_TAIL | CALL_CCONV_MASK | CALL_MUSTTAIL | CALL_EXPLICIT_TYPE | CALL_NOTAIL | CALL_FMF;
/// `CallingConv::C` and `CallingConv::Fast`.
const CC_C: u64 = 0;
const CC_FAST: u64 = 8;
/// The marker of the pre-3.x switch record with case ranges.
const SWITCH_INST_MAGIC: u64 = 0x4B5;
/// Alloca alignment record fields (`AllocaPackedValues`).
const ALLOCA_ALIGN_LOWER: u64 = 0x1F;
const ALLOCA_INALLOCA: u64 = 1 << 5;
const ALLOCA_EXPLICIT_TYPE: u64 = 1 << 6;
const ALLOCA_SWIFTERROR: u64 = 1 << 7;
const ALLOCA_ALIGN_UPPER_SHIFT: u32 = 8;
const ALLOCA_ALIGN_UPPER: u64 = 0x7;

/// Read-only module state a function body is decoded against, plus the module tables it may
/// extend (types, constants, symbols).
pub(crate) struct FnCx<'c> {
    pub bc_types: &'c BitcodeTypes,
    /// The type ids made past the table (`TypeIds`), kept for the whole module as LLVM keeps
    /// them.
    pub type_ids: &'c mut TypeIds,
    /// The type id of each module value, by value id.
    pub value_type_ids: &'c [u32],
    /// The type id of the function type this block defines (its parameters' ids are contained
    /// ids 1 on).
    pub fn_type_id: u32,
    pub types: &'c mut TypeTable,
    pub consts: &'c mut ConstTable,
    pub symbols: &'c mut Symbols,
    pub module_md: &'c Arena<MdId, Md>,
    pub funcs: &'c Arena<FuncId, Function>,
    pub globals: &'c Arena<GlobalId, Global>,
    pub values: &'c [ModuleValue],
    pub attr_lists: &'c [AttrList],
    pub md_kinds: MdKinds,
    /// LLVM's metadata ids to the module arena's.
    pub md_ids: MdIds,
    pub sync_scopes: &'c [Option<SyncScope>],
    /// Every `air.*`/`llvm.*` declaration with its class, sorted by function.
    pub intrinsics: &'c [(FuncId, DeclClass)],
    pub alloca_space: u32,
    /// Instructions decoded so far in the module, for `Limit::InstructionCount`.
    pub inst_total: &'c mut u64,
    /// Collect each call's uninterpreted enum attributes ([`DecodedBody::call_enums`]).
    pub keep_enums: bool,
}

/// A decoded body and the argument names from the function's symbol table.
#[derive(Debug)]
pub(crate) struct DecodedBody {
    pub body: Body,
    pub param_names: Vec<Option<Sym>>,
    /// With [`FnCx::keep_enums`], each call with uninterpreted enum attributes and those
    /// attributes by position.
    pub call_enums: Vec<(InstId, SiteEnums)>,
}

/// Decode the `FUNCTION` block just entered, for function `func`.
pub(crate) fn decode(
    s: &mut Stream<'_>,
    cx: &mut FnCx<'_>,
    func: FuncId,
    m: &mut Meter,
) -> Result<DecodedBody, Error> {
    let f = cx
        .funcs
        .get(func)
        .ok_or_else(|| s.err(BitcodeError::BadValueRef))?;
    let (ret, params) = match cx.types.get(f.ty) {
        Some(Type::Function { ret, params, .. }) => (*ret, params.clone()),
        _ => return Err(s.err(BitcodeError::BadType)),
    };
    let module_count =
        u32::try_from(cx.values.len()).map_err(|_| s.err(BitcodeError::BadValueRef))?;
    let mut d = FnDecoder {
        module_count,
        next: module_count,
        local: Vec::new(),
        local_type_ids: Vec::new(),
        insts: Vec::new(),
        blocks: Vec::new(),
        declared: None,
        block_start: 0,
        forward: Vec::new(),
        md_ahead: Vec::new(),
        local_md: Arena::new(),
        bb_names: Vec::new(),
        param_names: Vec::new(),
        consts_seen: false,
        records: 0,
        dropped: Vec::new(),
        call_enums: Vec::new(),
        ret,
        func,
    };
    m.reserve(&mut d.local, params.len())?;
    m.reserve(&mut d.local_type_ids, params.len())?;
    for (i, &ty) in params.iter().enumerate() {
        let i = u32::try_from(i).map_err(|_| s.err(BitcodeError::BadType))?;
        d.local.push((Value::Arg(crate::ir::ArgIdx::new(i)), ty));
        // `ArgTyID = getContainedTypeID(FTyID, ArgNo + 1)`.
        let tid = cx
            .type_ids
            .contained(cx.bc_types, cx.fn_type_id, i.saturating_add(1));
        d.local_type_ids.push(tid);
    }
    d.next = d
        .next
        .checked_add(u32::try_from(params.len()).map_err(|_| s.err(BitcodeError::BadType))?)
        .ok_or(Error::LimitExceeded(Limit::InstructionCount))?;
    m.reserve(&mut d.param_names, params.len())?;
    d.param_names.resize(params.len(), None);
    loop {
        match s.next(m)? {
            Item::EndBlock => break,
            Item::End => return Err(s.malformed(B, 0)),
            Item::SubBlock(block) => d.sub_block(s, cx, block, m)?,
            Item::Record { code, .. } => d.record(s, cx, code, m)?,
        }
    }
    d.finish(s, m)
}

struct FnDecoder {
    module_count: u32,
    /// The next value number.
    next: u32,
    /// Function-local values (arguments, constants, instruction results) from `module_count`.
    local: Vec<(Value, TypeId)>,
    /// The type id of each entry of `local` (`TypeIds`).
    local_type_ids: Vec<u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    declared: Option<u32>,
    block_start: u32,
    /// Forward references: `(value id, expected type)`, by placeholder index.
    forward: Vec<(u32, TypeId)>,
    /// The values the function's metadata named before the body defined them, `(value id,
    /// expected type)`: each must be an instruction of that type ([`MdValue::Ahead`]).
    md_ahead: Vec<(u32, TypeId)>,
    /// The function's own metadata, ids from the module's metadata count.
    local_md: Arena<MdId, Md>,
    bb_names: Vec<(u32, Sym)>,
    param_names: Vec<Option<Sym>>,
    consts_seen: bool,
    /// Instruction records read, dropped markers included (the numbering attachments use).
    records: u32,
    /// The record numbers of the dropped markers, ascending.
    dropped: Vec<u32>,
    /// Calls with uninterpreted enum attributes, when the context keeps them.
    call_enums: Vec<(InstId, SiteEnums)>,
    ret: TypeId,
    /// The function this block defines, to name it where a declaration mismatch is reported.
    func: FuncId,
}

/// A cursor over the operands of one record.
struct Ops<'r> {
    ops: &'r [u64],
    i: usize,
    code: u32,
}

impl Ops<'_> {
    fn next(&mut self, s: &Stream<'_>) -> Result<u64, Error> {
        let v = self
            .ops
            .get(self.i)
            .copied()
            .ok_or_else(|| s.malformed(B, self.code))?;
        self.i += 1;
        Ok(v)
    }

    fn next32(&mut self, s: &Stream<'_>) -> Result<u32, Error> {
        u32::try_from(self.next(s)?).map_err(|_| s.malformed(B, self.code))
    }

    /// The next operand, if any is left.
    fn opt(&mut self) -> Option<u64> {
        let v = self.ops.get(self.i).copied();
        if v.is_some() {
            self.i += 1;
        }
        v
    }

    fn left(&self) -> usize {
        self.ops.len().saturating_sub(self.i)
    }

    /// Require every operand to be consumed.
    fn end(&self, s: &Stream<'_>) -> Result<(), Error> {
        if self.left() == 0 {
            Ok(())
        } else {
            Err(s.malformed(B, self.code))
        }
    }
}

impl FnDecoder {
    fn sub_block(
        &mut self,
        s: &mut Stream<'_>,
        cx: &mut FnCx<'_>,
        block: u32,
        m: &mut Meter,
    ) -> Result<(), Error> {
        match block {
            CONSTANTS_BLOCK => self.constants(s, cx, m),
            METADATA_BLOCK => self.metadata(s, cx, m),
            METADATA_ATTACHMENT_BLOCK => self.attachments(s, cx, m),
            VALUE_SYMTAB_BLOCK => self.symtab(s, cx, m),
            USELIST_BLOCK => s.skip_block(m),
            _ => Err(s.err(BitcodeError::UnknownBlock { block })),
        }
    }

    /// The function-local constants, numbered after the arguments. LLVM writes one block before
    /// the first instruction; any other placement would break the numbering.
    fn constants(
        &mut self,
        s: &mut Stream<'_>,
        cx: &mut FnCx<'_>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        if self.consts_seen || !self.insts.is_empty() {
            return Err(s.malformed(CONSTANTS_BLOCK, 0));
        }
        self.consts_seen = true;
        let values = cx.values;
        let prior = |id: u64| -> Option<ConstId> {
            usize::try_from(id)
                .ok()
                .and_then(|i| values.get(i))
                .map(|v| v.id)
        };
        let mut ccx = ConstCx {
            bc_types: cx.bc_types,
            types: cx.types,
            consts: cx.consts,
            globals: cx.globals,
        };
        let decoded = constants::decode(s, &mut ccx, u64::from(self.next), &prior, m)?;
        m.reserve(&mut self.local, decoded.len())?;
        m.reserve(&mut self.local_type_ids, decoded.len())?;
        for c in decoded {
            let ty = cx
                .consts
                .ty(c.id)
                .ok_or_else(|| s.err(BitcodeError::BadValueRef))?;
            self.local.push((Value::Const(c.id), ty));
            self.local_type_ids.push(c.bc_type);
            self.next = self
                .next
                .checked_add(1)
                .ok_or(Error::LimitExceeded(Limit::InstructionCount))?;
        }
        Ok(())
    }

    /// A function-level `METADATA` block, decoded into the function's arena. Its ids continue
    /// after the module's and after any earlier function-level block.
    fn metadata(
        &mut self,
        s: &mut Stream<'_>,
        cx: &mut FnCx<'_>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let base = u32::try_from(cx.module_md.len())
            .map_err(|_| Error::LimitExceeded(Limit::MetadataNodes))?;
        let mut named = Vec::new();
        let FnDecoder {
            local,
            module_count,
            next,
            local_md,
            md_ahead,
            ..
        } = self;
        let (local, module_count, next) = (&*local, *module_count, *next);
        let consts = &*cx.consts;
        let types = &*cx.types;
        let (bc_types, values) = (cx.bc_types, cx.values);
        // `METADATA_VALUE: [type, value id]`, the value absolute. A function-local argument or
        // instruction is `LocalAsMetadata`, which the IR does not model; one the body defines
        // later (LLVM writes the block before the instructions) is checked by `finish`.
        let value = |ty: u64, id: u64| -> MdValue {
            let Some(want) = bc_types.ty(ty) else {
                return MdValue::Bad;
            };
            let Ok(id) = u32::try_from(id) else {
                return MdValue::Bad;
            };
            if id >= next {
                return MdValue::Ahead(id, want);
            }
            match lookup(values, consts, module_count, local, id) {
                Some((Value::Const(c), t)) if t == want => MdValue::Const(c),
                Some((Value::Arg(_) | Value::Inst(_), t)) if t == want => MdValue::Local,
                _ => MdValue::Bad,
            }
        };
        let operand_type = |ty: u64| operand_type(bc_types, types, ty);
        let mut mcx = MdCx {
            symbols: cx.symbols,
            metadata: local_md,
            base,
            named: &mut named,
            ids: cx.md_ids,
            kinds: None,
            ahead: Some(md_ahead),
        };
        metadata::decode(s, &mut mcx, &value, &operand_type, &|_| false, m)?;
        if !named.is_empty() {
            return Err(s.malformed(METADATA_BLOCK, METADATA_NAMED_NODE));
        }
        Ok(())
    }

    /// The metadata entry `id` (module or function-local).
    fn md<'a>(&'a self, cx: &'a FnCx<'_>, id: MdId) -> Option<&'a Md> {
        let module = cx.module_md.len();
        match (id.raw() as usize).checked_sub(module) {
            None => cx.module_md.get(id),
            Some(local) => self.local_md.get(MdId::new(u32::try_from(local).ok()?)),
        }
    }

    fn attachments(
        &mut self,
        s: &mut Stream<'_>,
        cx: &mut FnCx<'_>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        const AB: u32 = METADATA_ATTACHMENT_BLOCK;
        let kinds = cx.md_kinds;
        loop {
            match s.next(m)? {
                Item::EndBlock => return Ok(()),
                Item::End => return Err(s.malformed(AB, 0)),
                Item::SubBlock(block) => return Err(s.err(BitcodeError::UnknownBlock { block })),
                Item::Record { code, .. } => {
                    if code != METADATA_ATTACHMENT {
                        return Err(s.err(BitcodeError::UnknownRecord { block: AB, code }));
                    }
                    let ops = s.ops();
                    // Odd: `[instruction, (kind, node)*]`; even: function attachments.
                    let (inst, pairs) = if !ops.len().is_multiple_of(2) {
                        let (&i, rest) = ops.split_first().ok_or_else(|| s.malformed(AB, code))?;
                        (Some(i), rest)
                    } else {
                        (None, ops)
                    };
                    for &[kind, node] in pairs.as_chunks::<2>().0 {
                        m.tick(1)?;
                        let node = cx.md_ids.arena(node).ok_or_else(|| s.malformed(AB, code))?;
                        if self.md(cx, node).is_none() {
                            return Err(s.err(BitcodeError::BadMetadata));
                        }
                        let Some(i) = inst else {
                            // The IR keeps no function attachments.
                            continue;
                        };
                        let idx = match self.inst_of_record(i) {
                            None => return Err(s.malformed(AB, code)),
                            // An attachment on a marker decode dropped goes with it.
                            Some(None) => continue,
                            Some(Some(idx)) => idx,
                        };
                        if Some(kind) == kinds.loop_hints {
                            let hints = self
                                .loop_hints(cx, node)
                                .ok_or_else(|| s.err(BitcodeError::BadMetadata))?;
                            let target = self
                                .insts
                                .get_mut(idx)
                                .ok_or_else(|| s.malformed(AB, code))?;
                            match &mut target.kind {
                                InstKind::Br { hints: h, .. }
                                | InstKind::CondBr { hints: h, .. }
                                | InstKind::Switch { hints: h, .. } => *h = Some(hints),
                                _ => return Err(s.malformed(AB, code)),
                            }
                        } else if Some(kind) == kinds.range {
                            // Advice, whose bounds the IR keeps in 64 bits: none of a wider integer.
                            let ty = self.insts.get(idx).map(|i| cx.types.scalar(i.ty));
                            if ty.is_some_and(|t| matches!(cx.types.get(t), Some(Type::Wide(_)))) {
                                continue;
                            }
                            let range = self
                                .range(cx, node, m)?
                                .ok_or_else(|| s.err(BitcodeError::BadMetadata))?;
                            let target = self
                                .insts
                                .get_mut(idx)
                                .ok_or_else(|| s.malformed(AB, code))?;
                            match &mut target.kind {
                                InstKind::Load { range: r, .. } => *r = Some(range),
                                InstKind::Call(call) => call.range = Some(range),
                                _ => return Err(s.malformed(AB, code)),
                            }
                        }
                    }
                }
            }
        }
    }

    /// Decode a `!llvm.loop` node: its property nodes named by stable `llvm.loop.*` keys. Other
    /// properties (vectorizer, distribution, debug locations) are advisory and ignored.
    fn loop_hints(&self, cx: &FnCx<'_>, node: MdId) -> Option<LoopHints> {
        let Some(Md::Node { ops, .. }) = self.md(cx, node) else {
            return None;
        };
        let mut hints = LoopHints::default();
        for op in ops.iter().skip(1).flatten() {
            let Some(Md::Node { ops: prop, .. }) = self.md(cx, *op) else {
                continue;
            };
            let Some(Some(key)) = prop.first() else {
                continue;
            };
            let Some(Md::String(key)) = self.md(cx, *key) else {
                continue;
            };
            match cx.symbols.get(*key)? {
                b"llvm.loop.mustprogress" => hints.must_progress = true,
                b"llvm.loop.unroll.disable" => hints.unroll = Unroll::Disable,
                b"llvm.loop.unroll.enable" => hints.unroll = Unroll::Enable,
                b"llvm.loop.unroll.full" => hints.unroll = Unroll::Full,
                b"llvm.loop.unroll.count" => {
                    let Some(Some(v)) = prop.get(1) else {
                        return None;
                    };
                    let Some(Md::Value(c)) = self.md(cx, *v) else {
                        return None;
                    };
                    let Some(Const::Int(n)) = cx.consts.get(*c).map(|c| &c.value) else {
                        return None;
                    };
                    hints.unroll = Unroll::Count(u32::try_from(*n).ok()?);
                }
                _ => {}
            }
        }
        Some(hints)
    }

    /// Decode a `!range` node: pairs of integer constants.
    fn range(&self, cx: &FnCx<'_>, node: MdId, m: &mut Meter) -> Result<Option<RangeMd>, Error> {
        let Some(Md::Node { ops, .. }) = self.md(cx, node) else {
            return Ok(None);
        };
        if ops.is_empty() || !ops.len().is_multiple_of(2) {
            return Ok(None);
        }
        let mut ranges = Vec::new();
        m.reserve_exact(&mut ranges, ops.len() / 2)?;
        let int = |op: &Option<MdId>| -> Option<u64> {
            let Some(Md::Value(c)) = self.md(cx, (*op)?) else {
                return None;
            };
            match cx.consts.get(*c)?.value {
                Const::Int(v) => Some(v),
                _ => None,
            }
        };
        for [lo, hi] in ops.as_chunks::<2>().0 {
            let (Some(lo), Some(hi)) = (int(lo), int(hi)) else {
                return Ok(None);
            };
            ranges.push((lo, hi));
        }
        Ok(Some(RangeMd {
            ranges: ranges.into_boxed_slice(),
        }))
    }

    /// The function-level `VALUE_SYMTAB`: argument and block names. Instruction and constant
    /// names are dropped (the IR keeps none).
    fn symtab(
        &mut self,
        s: &mut Stream<'_>,
        cx: &mut FnCx<'_>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        const VB: u32 = VALUE_SYMTAB_BLOCK;
        let module_count = u64::from(self.module_count);
        let next = u64::from(self.next);
        let nparams = self.param_names.len() as u64;
        loop {
            match s.next(m)? {
                Item::EndBlock => return Ok(()),
                Item::End => return Err(s.malformed(VB, 0)),
                Item::SubBlock(block) => return Err(s.err(BitcodeError::UnknownBlock { block })),
                Item::Record { code, .. } => match code {
                    VST_ENTRY => {
                        let id = s.op(VB, code, 0)?;
                        let name = s.text(VB, code, 1)?;
                        match id.checked_sub(module_count) {
                            Some(a) if a < nparams => {
                                let sym = cx.symbols.intern_ops(name, m)?;
                                let slot = usize::try_from(a)
                                    .ok()
                                    .and_then(|a| self.param_names.get_mut(a))
                                    .ok_or_else(|| s.malformed(VB, code))?;
                                *slot = sym;
                            }
                            Some(_) if id < next => {}
                            _ => return Err(s.err(BitcodeError::BadValueRef)),
                        }
                    }
                    VST_BBENTRY => {
                        let bb = s.op32(VB, code, 0)?;
                        let sym = s.symbol(cx.symbols, m, VB, code, 1)?;
                        if self.declared.is_none_or(|n| bb >= n) {
                            return Err(s.malformed(VB, code));
                        }
                        m.grow(&mut self.bb_names, 1)?;
                        self.bb_names.push((bb, sym));
                    }
                    VST_FNENTRY => return Err(s.malformed(VB, code)),
                    VST_COMBINED_ENTRY => {
                        return Err(s.unsupported(Feature::BitcodeRecord { block: VB, code }))
                    }
                    _ => return Err(s.err(BitcodeError::UnknownRecord { block: VB, code })),
                },
            }
        }
    }

    /// The value numbered `id` and its type, if defined.
    fn get(&self, values: &[ModuleValue], consts: &ConstTable, id: u32) -> Option<(Value, TypeId)> {
        lookup(values, consts, self.module_count, &self.local, id)
    }

    /// The type id of defined value `id`.
    fn type_id(&self, cx: &FnCx<'_>, id: u32) -> u32 {
        let found = match id.checked_sub(self.module_count) {
            None => cx.value_type_ids.get(id as usize),
            Some(l) => self.local_type_ids.get(l as usize),
        };
        found.copied().unwrap_or(NO_TYPE_ID)
    }

    /// Contained id `i` of type id `id`.
    fn contained(cx: &FnCx<'_>, id: u32, i: u32) -> u32 {
        cx.type_ids.contained(cx.bc_types, id, i)
    }

    /// A forward reference to value `id` of type `ty`.
    fn forward(&mut self, id: u32, ty: TypeId, m: &mut Meter) -> Result<Value, Error> {
        let k = u32::try_from(self.forward.len())
            .ok()
            .filter(|&k| k < u32::MAX / 2)
            .ok_or(Error::LimitExceeded(Limit::InstructionCount))?;
        m.grow(&mut self.forward, 1)?;
        self.forward.push((id, ty));
        Ok(Value::Inst(InstId::new(u32::MAX - k)))
    }

    /// The value `id` required to have type `ty` (a forward reference when not yet defined).
    fn value_at(
        &mut self,
        s: &Stream<'_>,
        cx: &FnCx<'_>,
        id: u32,
        ty: TypeId,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        if id < self.next {
            match self.get(cx.values, cx.consts, id) {
                Some((v, t)) if t == ty => Ok(v),
                _ => Err(s.err(BitcodeError::BadValueRef)),
            }
        } else {
            self.forward(id, ty, m)
        }
    }

    /// A relative operand whose type the record fixes.
    fn typed(
        &mut self,
        s: &Stream<'_>,
        cx: &FnCx<'_>,
        r: &mut Ops<'_>,
        ty: TypeId,
        m: &mut Meter,
    ) -> Result<Value, Error> {
        let rel = r.next32(s)?;
        let id = self.next.wrapping_sub(rel);
        self.value_at(s, cx, id, ty, m)
    }

    /// A relative operand followed, when it is a forward reference, by its type.
    fn pair(
        &mut self,
        s: &Stream<'_>,
        cx: &FnCx<'_>,
        r: &mut Ops<'_>,
        m: &mut Meter,
    ) -> Result<(Value, TypeId), Error> {
        self.pair_id(s, cx, r, m).map(|(v, ty, _)| (v, ty))
    }

    /// [`Self::pair`] with the operand's type id: a defined value's own, a forward reference's
    /// the record's (`getValueTypePair`).
    fn pair_id(
        &mut self,
        s: &Stream<'_>,
        cx: &FnCx<'_>,
        r: &mut Ops<'_>,
        m: &mut Meter,
    ) -> Result<(Value, TypeId, u32), Error> {
        let rel = r.next32(s)?;
        let id = self.next.wrapping_sub(rel);
        if id < self.next {
            let (v, ty) = self
                .get(cx.values, cx.consts, id)
                .ok_or_else(|| s.err(BitcodeError::BadValueRef))?;
            return Ok((v, ty, self.type_id(cx, id)));
        }
        let raw = r.next(s)?;
        let ty = bc_ty(s, cx, raw)?;
        let tid = u32::try_from(raw).map_err(|_| s.err(BitcodeError::BadType))?;
        Ok((self.forward(id, ty, m)?, ty, tid))
    }

    /// A relative operand whose type is the pointee of the pointer operand of type `ptr`, with its
    /// type and type id (`popValue` of `getContainedTypeID(PtrTypeID)`).
    fn pointee(
        &mut self,
        s: &Stream<'_>,
        cx: &FnCx<'_>,
        r: &mut Ops<'_>,
        ptr: (TypeId, u32),
        m: &mut Meter,
    ) -> Result<(Value, TypeId, u32), Error> {
        let tid = pointee_id(s, cx, r.code, ptr)?;
        let ty = cx
            .type_ids
            .ty(cx.bc_types, tid)
            .ok_or_else(|| s.err(BitcodeError::BadType))?;
        Ok((self.typed(s, cx, r, ty, m)?, ty, tid))
    }

    /// A defined value by absolute id (switch cases, alloca sizes).
    fn absolute(&self, s: &Stream<'_>, cx: &FnCx<'_>, id: u64, ty: TypeId) -> Result<Value, Error> {
        u32::try_from(id)
            .ok()
            .filter(|&id| id < self.next)
            .and_then(|id| self.get(cx.values, cx.consts, id))
            .filter(|&(_, t)| t == ty)
            .map(|(v, _)| v)
            .ok_or_else(|| s.err(BitcodeError::BadValueRef))
    }

    /// Block operand `raw`.
    fn block(&self, s: &Stream<'_>, code: u32, raw: u64) -> Result<BlockId, Error> {
        match (u32::try_from(raw), self.declared) {
            (Ok(b), Some(n)) if b < n => Ok(BlockId::new(b)),
            _ => Err(s.malformed(B, code)),
        }
    }

    /// Append an instruction to the open block; a non-void result of type `ty` takes the next
    /// value number, with type id `tid` (LLVM's reader's `ResTypeID`), and a terminator closes
    /// the block.
    fn push(
        &mut self,
        s: &Stream<'_>,
        cx: &mut FnCx<'_>,
        code: u32,
        (ty, tid): (TypeId, u32),
        kind: InstKind,
        m: &mut Meter,
    ) -> Result<(), Error> {
        self.count_record(s, cx, code, m)?;
        let id = InstId::new(
            u32::try_from(self.insts.len())
                .map_err(|_| Error::LimitExceeded(Limit::InstructionCount))?,
        );
        let terminator = kind.is_terminator();
        m.grow(&mut self.insts, 1)?;
        self.insts.push(Inst { ty, kind });
        if !matches!(cx.types.get(ty), Some(Type::Void)) {
            m.grow(&mut self.local, 1)?;
            m.grow(&mut self.local_type_ids, 1)?;
            self.local.push((Value::Inst(id), ty));
            self.local_type_ids.push(tid);
            self.next = self
                .next
                .checked_add(1)
                .ok_or(Error::LimitExceeded(Limit::InstructionCount))?;
        }
        if terminator {
            let end = InstId::new(id.raw() + 1);
            m.grow(&mut self.blocks, 1)?;
            self.blocks.push(Block {
                start: InstId::new(self.block_start),
                end,
                name: None,
            });
            self.block_start = end.raw();
        }
        Ok(())
    }

    /// Count one instruction record in the open block.
    fn count_record(
        &mut self,
        s: &Stream<'_>,
        cx: &mut FnCx<'_>,
        code: u32,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let open = self
            .declared
            .is_some_and(|n| (self.blocks.len() as u64) < u64::from(n));
        if !open {
            return Err(s.malformed(B, code));
        }
        *cx.inst_total = cx.inst_total.saturating_add(1);
        m.cap(Limit::InstructionCount, *cx.inst_total)?;
        self.records = self
            .records
            .checked_add(1)
            .ok_or(Error::LimitExceeded(Limit::InstructionCount))?;
        Ok(())
    }

    /// Record a call to a marker decode drops: it takes a record number, which attachments refer
    /// to, but no instruction id and no value number (it returns void).
    fn drop_call(&mut self, s: &Stream<'_>, cx: &mut FnCx<'_>, m: &mut Meter) -> Result<(), Error> {
        let record = self.records;
        self.count_record(s, cx, FUNC_CALL, m)?;
        m.grow(&mut self.dropped, 1)?;
        self.dropped.push(record);
        Ok(())
    }

    /// The instruction index of instruction record `record`: `None` when out of range,
    /// `Some(None)` for a dropped marker.
    fn inst_of_record(&self, record: u64) -> Option<Option<usize>> {
        let record = u32::try_from(record).ok().filter(|&r| r < self.records)?;
        if self.dropped.binary_search(&record).is_ok() {
            return Some(None);
        }
        let before = self.dropped.partition_point(|&d| d < record);
        Some(Some((record as usize).saturating_sub(before)))
    }

    fn intern(&self, cx: &mut FnCx<'_>, ty: Type, m: &mut Meter) -> Result<TypeId, Error> {
        cx.types.intern(ty, m)
    }

    fn record(
        &mut self,
        s: &Stream<'_>,
        cx: &mut FnCx<'_>,
        code: u32,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let mut r = Ops {
            ops: s.ops(),
            i: 0,
            code,
        };
        let bad = || s.malformed(B, code);
        let void = self.intern(cx, Type::Void, m)?;
        match code {
            FUNC_DECLAREBLOCKS => {
                if self.declared.is_some() {
                    return Err(bad());
                }
                let n = r.next32(s)?;
                r.end(s)?;
                if n == 0 {
                    return Err(bad());
                }
                self.declared = Some(n);
                Ok(())
            }
            FUNC_BINOP => {
                let (a, ty, tid) = self.pair_id(s, cx, &mut r, m)?;
                let b = self.typed(s, cx, &mut r, ty, m)?;
                let float = cx.types.float_bits(ty).is_some();
                let op = binop(r.next(s)?, float).ok_or_else(bad)?;
                let (mut flags, mut fmf) = (IntFlags::NONE, FastMath::NONE);
                if let Some(raw) = r.opt() {
                    if op.is_float() {
                        fmf = fast_math(raw).ok_or_else(bad)?;
                    } else {
                        flags = int_flags(op, raw).ok_or_else(bad)?;
                    }
                }
                r.end(s)?;
                let kind = InstKind::BinOp {
                    op,
                    flags,
                    fmf,
                    a,
                    b,
                };
                self.push(s, cx, code, (ty, tid), kind, m)
            }
            FUNC_CAST => {
                let (v, _) = self.pair(s, cx, &mut r, m)?;
                let to_raw = r.next(s)?;
                let to = bc_ty(s, cx, to_raw)?;
                let op = match r.next(s)? {
                    CAST_PTRTOADDR => return Err(refused(s, code, InstructionForm::PtrToAddr)),
                    op => cast_op(op).ok_or_else(bad)?,
                };
                if let Some(raw) = r.opt() {
                    // nneg (zext, uitofp), nuw/nsw (trunc), or fast-math flags (FP casts): all
                    // dropped (see the module docs). LLVM 23 gives `uitofp` fast-math flags too,
                    // above its `nneg` bit.
                    let known = match op {
                        CastOp::ZExt => 1,
                        CastOp::UIToFP => 0x1FF,
                        CastOp::Trunc => 3,
                        CastOp::FPTrunc
                        | CastOp::FPExt
                        | CastOp::FPToUI
                        | CastOp::FPToSI
                        | CastOp::SIToFP => 0xFF,
                        _ => 0,
                    };
                    if raw & !known != 0 {
                        return Err(bad());
                    }
                }
                r.end(s)?;
                let tid = u32::try_from(to_raw).map_err(|_| bad())?;
                self.push(s, cx, code, (to, tid), InstKind::cast(op, v), m)
            }
            FUNC_UNOP => {
                let (v, ty, tid) = self.pair_id(s, cx, &mut r, m)?;
                if r.next(s)? != 0 {
                    return Err(bad());
                }
                let fmf = match r.opt() {
                    Some(raw) => fast_math(raw).ok_or_else(bad)?,
                    None => FastMath::NONE,
                };
                r.end(s)?;
                self.push(s, cx, code, (ty, tid), InstKind::FNeg { v, fmf }, m)
            }
            FUNC_EXTRACTELT => {
                let (vec, vt, vec_tid) = self.pair_id(s, cx, &mut r, m)?;
                let (idx, _) = self.pair(s, cx, &mut r, m)?;
                r.end(s)?;
                let elem = match cx.types.get(vt) {
                    Some(Type::Vector { elem, .. }) => *elem,
                    _ => return Err(bad()),
                };
                let tid = Self::contained(cx, vec_tid, 0);
                let kind = InstKind::ExtractElement { vec, idx };
                self.push(s, cx, code, (elem, tid), kind, m)
            }
            FUNC_INSERTELT => {
                let (vec, vt, tid) = self.pair_id(s, cx, &mut r, m)?;
                let elem = match cx.types.get(vt) {
                    Some(Type::Vector { elem, .. }) => *elem,
                    _ => return Err(bad()),
                };
                let elt = self.typed(s, cx, &mut r, elem, m)?;
                let (idx, _) = self.pair(s, cx, &mut r, m)?;
                r.end(s)?;
                let kind = InstKind::InsertElement { vec, elt, idx };
                self.push(s, cx, code, (vt, tid), kind, m)
            }
            FUNC_SHUFFLEVEC => {
                let (a, vt, a_tid) = self.pair_id(s, cx, &mut r, m)?;
                let b = self.typed(s, cx, &mut r, vt, m)?;
                let (mask, mt) = self.pair(s, cx, &mut r, m)?;
                r.end(s)?;
                let elem = match cx.types.get(vt) {
                    Some(Type::Vector { elem, .. }) => *elem,
                    _ => return Err(bad()),
                };
                let lanes = cx.types.lanes(mt).ok_or_else(bad)?;
                let mask = shuffle_mask(cx.consts, mask, lanes, m)?.ok_or_else(bad)?;
                let ty = self.intern(cx, Type::Vector { elem, len: lanes }, m)?;
                let elem_tid = Self::contained(cx, a_tid, 0);
                let tid = cx.type_ids.id(cx.bc_types, ty, &[elem_tid], m)?;
                let kind = InstKind::ShuffleVector { a, b, mask };
                self.push(s, cx, code, (ty, tid), kind, m)
            }
            FUNC_CMP | FUNC_CMP2 => {
                let (a, ty) = self.pair(s, cx, &mut r, m)?;
                let b = self.typed(s, cx, &mut r, ty, m)?;
                let pred = r.next(s)?;
                let flags = r.opt();
                r.end(s)?;
                let i1 = self.intern(cx, Type::Int(1), m)?;
                let res = match cx.types.lanes(ty) {
                    Some(len) => self.intern(cx, Type::Vector { elem: i1, len }, m)?,
                    None => i1,
                };
                let kind = if cx.types.float_bits(ty).is_some() {
                    let pred = usize::try_from(pred)
                        .ok()
                        .and_then(|p| FloatPredicate::ALL.get(p))
                        .copied()
                        .ok_or_else(bad)?;
                    let fmf = match flags {
                        Some(raw) => fast_math(raw).ok_or_else(bad)?,
                        None => FastMath::NONE,
                    };
                    InstKind::FCmp { pred, fmf, a, b }
                } else {
                    let pred = pred
                        .checked_sub(32)
                        .and_then(|p| usize::try_from(p).ok())
                        .and_then(|p| IntPredicate::ALL.get(p))
                        .copied()
                        .ok_or_else(bad)?;
                    // `samesign` (bit 0) is dropped.
                    if flags.is_some_and(|f| f & !1 != 0) {
                        return Err(bad());
                    }
                    InstKind::icmp(pred, a, b)
                };
                // An `i1` or a vector of them: nothing contained to read back (`TypeIds`).
                self.push(s, cx, code, (res, NO_TYPE_ID), kind, m)
            }
            FUNC_VSELECT => {
                let (t, ty, tid) = self.pair_id(s, cx, &mut r, m)?;
                let f = self.typed(s, cx, &mut r, ty, m)?;
                let (c, _) = self.pair(s, cx, &mut r, m)?;
                let fmf = match r.opt() {
                    Some(raw) => fast_math(raw).ok_or_else(bad)?,
                    None => FastMath::NONE,
                };
                r.end(s)?;
                self.push(s, cx, code, (ty, tid), InstKind::Select { c, t, f, fmf }, m)
            }
            FUNC_EXTRACTVAL => {
                let (agg, at, agg_tid) = self.pair_id(s, cx, &mut r, m)?;
                let indices = indices(s, &mut r, m)?;
                let leaf = cx.types.aggregate_leaf(at, &indices).ok_or_else(bad)?;
                let tid = aggregate_leaf_id(cx, at, agg_tid, &indices);
                let kind = InstKind::ExtractValue { agg, indices };
                self.push(s, cx, code, (leaf, tid), kind, m)
            }
            FUNC_INSERTVAL => {
                let (agg, at, tid) = self.pair_id(s, cx, &mut r, m)?;
                let (val, _) = self.pair(s, cx, &mut r, m)?;
                let indices = indices(s, &mut r, m)?;
                cx.types.aggregate_leaf(at, &indices).ok_or_else(bad)?;
                let kind = InstKind::InsertValue { agg, val, indices };
                self.push(s, cx, code, (at, tid), kind, m)
            }
            FUNC_FREEZE => {
                let (v, ty, tid) = self.pair_id(s, cx, &mut r, m)?;
                r.end(s)?;
                self.push(s, cx, code, (ty, tid), InstKind::Freeze(v), m)
            }
            FUNC_RET => {
                let v = if r.left() == 0 {
                    None
                } else {
                    let (v, ty) = self.pair(s, cx, &mut r, m)?;
                    if ty != self.ret {
                        return Err(s.err(BitcodeError::BadValueRef));
                    }
                    Some(v)
                };
                r.end(s)?;
                self.push(s, cx, code, (void, NO_TYPE_ID), InstKind::Ret(v), m)
            }
            FUNC_BR => {
                let dest = self.block(s, code, r.next(s)?)?;
                let kind = if r.left() == 0 {
                    InstKind::Br { dest, hints: None }
                } else {
                    let f = self.block(s, code, r.next(s)?)?;
                    let i1 = self.intern(cx, Type::Int(1), m)?;
                    let c = self.typed(s, cx, &mut r, i1, m)?;
                    r.end(s)?;
                    InstKind::CondBr {
                        c,
                        t: dest,
                        f,
                        hints: None,
                    }
                };
                self.push(s, cx, code, (void, NO_TYPE_ID), kind, m)
            }
            FUNC_SWITCH => {
                let opty_raw = r.next(s)?;
                if opty_raw >> 16 == SWITCH_INST_MAGIC {
                    return Err(refused(s, code, InstructionForm::CaseRanges));
                }
                let opty = bc_ty(s, cx, opty_raw)?;
                let v = self.typed(s, cx, &mut r, opty, m)?;
                let default = self.block(s, code, r.next(s)?)?;
                if !r.left().is_multiple_of(2) {
                    return Err(bad());
                }
                let mut cases = Vec::new();
                m.reserve_exact(&mut cases, r.left() / 2)?;
                while r.left() > 0 {
                    m.tick(1)?;
                    let c = self.absolute(s, cx, r.next(s)?, opty)?;
                    let bits = match c {
                        Value::Const(c) => match cx.consts.get(c).map(|c| &c.value) {
                            Some(Const::Int(v)) => *v,
                            _ => return Err(bad()),
                        },
                        _ => return Err(bad()),
                    };
                    let dest = self.block(s, code, r.next(s)?)?;
                    cases.push((bits, dest));
                }
                let kind = InstKind::Switch {
                    v,
                    default,
                    cases: cases.into_boxed_slice(),
                    hints: None,
                };
                self.push(s, cx, code, (void, NO_TYPE_ID), kind, m)
            }
            FUNC_UNREACHABLE => {
                r.end(s)?;
                self.push(s, cx, code, (void, NO_TYPE_ID), InstKind::Unreachable, m)
            }
            FUNC_PHI => self.phi(s, cx, &mut r, m),
            FUNC_ALLOCA => {
                if !(4..=5).contains(&r.ops.len()) {
                    return Err(bad());
                }
                let ty_raw = r.next(s)?;
                let opty = bc_ty(s, cx, r.next(s)?)?;
                let count = self.absolute(s, cx, r.next(s)?, opty)?;
                let rec = r.next(s)?;
                if rec & ALLOCA_INALLOCA != 0 {
                    return Err(refused(s, code, InstructionForm::InAlloca));
                }
                if rec & ALLOCA_SWIFTERROR != 0 {
                    return Err(refused(s, code, InstructionForm::SwiftError));
                }
                // Without the explicit-type bit (pre-3.7 writers) the record names the pointer
                // type the `alloca` yields, which must be a typed one, as LLVM 3.7's reader
                // requires.
                let ty_id = if rec & ALLOCA_EXPLICIT_TYPE != 0 {
                    table_id(s, cx, ty_raw)?
                } else {
                    (cx.bc_types.pointee(ty_raw)).ok_or_else(|| s.err(BitcodeError::BadType))?
                };
                let upper = rec >> ALLOCA_ALIGN_UPPER_SHIFT;
                if upper & !ALLOCA_ALIGN_UPPER != 0 {
                    return Err(bad());
                }
                let align = align((rec & ALLOCA_ALIGN_LOWER) | (upper << 5)).ok_or_else(bad)?;
                let ty = bc_ty(s, cx, u64::from(ty_id))?;
                let raw_space = match r.opt() {
                    Some(sp) => u32::try_from(sp).map_err(|_| bad())?,
                    None => cx.alloca_space,
                };
                let space = AddrSpace::from_raw(raw_space).map_err(|u| s.unsupported(u.feature))?;
                let ptr = self.intern(cx, Type::Ptr { space }, m)?;
                // `getVirtualTypeID(AI->getType(), TyID)`.
                let tid = cx.type_ids.id(cx.bc_types, ptr, &[ty_id], m)?;
                let kind = InstKind::alloca(ty, count, align);
                self.push(s, cx, code, (ptr, tid), kind, m)
            }
            FUNC_LOAD | FUNC_LOADATOMIC => {
                let (ptr, ptr_ty, ptr_tid) = self.pair_id(s, cx, &mut r, m)?;
                let fixed = if code == FUNC_LOAD { 2 } else { 4 };
                let tid = if r.left() == fixed + 1 {
                    table_id(s, cx, r.next(s)?)?
                } else if r.left() == fixed {
                    // The typed-pointer spelling without an explicit type (pre-3.7 writers): the
                    // pointer operand's contained type, as LLVM's reader takes it
                    // (`BitcodeReader.cpp:6418-6436` and `6456-6475` at `llvmorg-23.1.2`).
                    pointee_id(s, cx, code, (ptr_ty, ptr_tid))?
                } else {
                    return Err(bad());
                };
                let ty = cx
                    .type_ids
                    .ty(cx.bc_types, tid)
                    .ok_or_else(|| s.err(BitcodeError::BadType))?;
                let align = align(r.next(s)?).ok_or_else(bad)?;
                let volatile = flag(s, code, r.next(s)?)?;
                let atomic = if code == FUNC_LOADATOMIC {
                    Some(self.atomic(s, cx, code, &mut r)?)
                } else {
                    None
                };
                let kind = InstKind::Load {
                    ptr,
                    align,
                    volatile,
                    atomic,
                    range: None,
                    speculative: false,
                };
                self.push(s, cx, code, (ty, tid), kind, m)
            }
            FUNC_STORE | FUNC_STORE_OLD | FUNC_STOREATOMIC | FUNC_STOREATOMIC_OLD => {
                let (ptr, ptr_ty, ptr_tid) = self.pair_id(s, cx, &mut r, m)?;
                let val = if matches!(code, FUNC_STORE_OLD | FUNC_STOREATOMIC_OLD) {
                    self.pointee(s, cx, &mut r, (ptr_ty, ptr_tid), m)?.0
                } else {
                    self.pair(s, cx, &mut r, m)?.0
                };
                let is_atomic = matches!(code, FUNC_STOREATOMIC | FUNC_STOREATOMIC_OLD);
                if r.left() != if is_atomic { 4 } else { 2 } {
                    return Err(bad());
                }
                let align = align(r.next(s)?).ok_or_else(bad)?;
                let volatile = flag(s, code, r.next(s)?)?;
                let atomic = if is_atomic {
                    Some(self.atomic(s, cx, code, &mut r)?)
                } else {
                    None
                };
                let kind = InstKind::Store {
                    val,
                    ptr,
                    align,
                    volatile,
                    atomic,
                };
                self.push(s, cx, code, (void, NO_TYPE_ID), kind, m)
            }
            FUNC_FENCE => {
                let a = self.atomic(s, cx, code, &mut r)?;
                r.end(s)?;
                self.push(s, cx, code, (void, NO_TYPE_ID), InstKind::Fence(a), m)
            }
            FUNC_ATOMICRMW | FUNC_ATOMICRMW_OLD => {
                let (ptr, ptr_ty, ptr_tid) = self.pair_id(s, cx, &mut r, m)?;
                let (val, ty, tid) = if code == FUNC_ATOMICRMW_OLD {
                    self.pointee(s, cx, &mut r, (ptr_ty, ptr_tid), m)?
                } else {
                    self.pair_id(s, cx, &mut r, m)?
                };
                if !(4..=5).contains(&r.left()) {
                    return Err(bad());
                }
                let op = rmw_op(r.next(s)?)
                    .ok_or_else(|| refused(s, code, InstructionForm::AtomicOperation))?;
                let volatile = flag(s, code, r.next(s)?)?;
                let atomic = self.atomic(s, cx, code, &mut r)?;
                let align = match r.opt() {
                    Some(a) => align(a).ok_or_else(bad)?,
                    None => None,
                };
                let kind = InstKind::AtomicRmw {
                    op,
                    ptr,
                    val,
                    atomic,
                    volatile,
                    align,
                };
                self.push(s, cx, code, (ty, tid), kind, m)
            }
            FUNC_CMPXCHG | FUNC_CMPXCHG_OLD => {
                let (ptr, ptr_ty, ptr_tid) = self.pair_id(s, cx, &mut r, m)?;
                let (cmp, ty, cmp_tid) = if code == FUNC_CMPXCHG_OLD {
                    self.pointee(s, cx, &mut r, (ptr_ty, ptr_tid), m)?
                } else {
                    self.pair_id(s, cx, &mut r, m)?
                };
                let new = self.typed(s, cx, &mut r, ty, m)?;
                // `CMPXCHG_OLD: [ptrty, ptr, cmp, new, vol, success, scope, failure, weak]`: LLVM's
                // reader takes the loaded value alone from one without the last two, or `weak`
                // (`BitcodeReader.cpp:6578-6645` at `llvmorg-23.1.2`).
                match (code, r.left()) {
                    (FUNC_CMPXCHG, 3..=6) | (_, 5) => {}
                    (FUNC_CMPXCHG_OLD, 3..=4) => {
                        return Err(refused(s, code, InstructionForm::LoadedValueAlone));
                    }
                    _ => return Err(bad()),
                }
                let volatile = flag(s, code, r.next(s)?)?;
                let success = self.atomic(s, cx, code, &mut r)?;
                let failure = match r.opt() {
                    Some(o) => ordering(o).ok_or_else(bad)?,
                    None => strongest_failure(success.ordering),
                };
                let weak = match r.opt() {
                    Some(w) => flag(s, code, w)?,
                    None => false,
                };
                let align = match r.opt() {
                    Some(a) => align(a).ok_or_else(bad)?,
                    None => None,
                };
                let i1 = self.intern(cx, Type::Int(1), m)?;
                let res = self.intern(
                    cx,
                    Type::Struct {
                        fields: Box::new([ty, i1]),
                        packed: false,
                        name: None,
                    },
                    m,
                )?;
                let kind = InstKind::CmpXchg {
                    ptr,
                    cmp,
                    new,
                    success,
                    failure,
                    weak,
                    volatile,
                    align,
                };
                // `getVirtualTypeID(I->getType(), {CmpTypeID, I1TypeID})`.
                let tid = cx
                    .type_ids
                    .id(cx.bc_types, res, &[cmp_tid, NO_TYPE_ID], m)?;
                self.push(s, cx, code, (res, tid), kind, m)
            }
            FUNC_GEP | FUNC_GEP_OLD | FUNC_INBOUNDS_GEP_OLD => {
                // `GEP: [flags, ty, base, indices...]`, and the typed-pointer spelling without
                // the flags and the type (pre-3.7 writers): `GEP_OLD` and `INBOUNDS_GEP_OLD: [base,
                // indices...]`, its source element type the base pointer's contained type
                // (`BitcodeReader.cpp:5383-5450` at `llvmorg-23.1.2`).
                let explicit = if code == FUNC_GEP {
                    let flags = r.next(s)?;
                    // inbounds (bit 0); nusw and nuw (bits 1, 2) are dropped.
                    if flags & !7 != 0 {
                        return Err(bad());
                    }
                    Some((flags, table_id(s, cx, r.next(s)?)?))
                } else {
                    None
                };
                let (base, bt, base_tid) = self.pair_id(s, cx, &mut r, m)?;
                let (flags, src_tid) = match explicit {
                    Some(e) => e,
                    // A vector of pointers (a vector GEP) is refused below.
                    None => (
                        u64::from(code == FUNC_INBOUNDS_GEP_OLD),
                        Self::contained(cx, base_tid, 0),
                    ),
                };
                let mut idx = Vec::new();
                m.reserve_exact(&mut idx, r.left())?;
                while r.left() > 0 {
                    m.tick(1)?;
                    let (v, t) = self.pair(s, cx, &mut r, m)?;
                    if cx.types.lanes(t).is_some() {
                        return Err(refused(s, code, InstructionForm::VectorPointers));
                    }
                    idx.push(v);
                }
                let space = match cx.types.get(bt) {
                    Some(Type::Ptr { space }) => *space,
                    // A vector of pointers: a vector GEP.
                    Some(Type::Vector { .. }) => {
                        return Err(refused(s, code, InstructionForm::VectorPointers));
                    }
                    _ => return Err(bad()),
                };
                let src_ty = cx
                    .type_ids
                    .ty(cx.bc_types, src_tid)
                    .ok_or_else(|| s.err(BitcodeError::BadType))?;
                let ptr = self.intern(cx, Type::Ptr { space }, m)?;
                let elem = gep_element_id(cx, src_ty, src_tid, &idx);
                let tid = cx.type_ids.id(cx.bc_types, ptr, &[elem], m)?;
                let kind = InstKind::Gep {
                    src_ty,
                    base,
                    indices: idx.into_boxed_slice(),
                    inbounds: flags & 1 != 0,
                };
                self.push(s, cx, code, (ptr, tid), kind, m)
            }
            FUNC_CALL => self.call(s, cx, &mut r, m),
            FUNC_DEBUG_LOC | FUNC_DEBUG_LOC_AGAIN | FUNC_BLOCKADDR_USERS => Ok(()),
            c if FUNC_DEBUG_RECORDS.contains(&c) => Ok(()),
            c if FUNC_UNSUPPORTED.contains(&c) => Err(refused(s, code, InstructionForm::Code)),
            _ => Err(s.err(BitcodeError::UnknownRecord { block: B, code })),
        }
    }

    /// `[ordering, sync scope]` at the cursor.
    fn atomic(
        &self,
        s: &Stream<'_>,
        cx: &FnCx<'_>,
        code: u32,
        r: &mut Ops<'_>,
    ) -> Result<Atomic, Error> {
        let ordering = ordering(r.next(s)?).ok_or_else(|| s.malformed(B, code))?;
        let scope = match r.next(s)? {
            0 => SyncScope::SingleThread,
            1 => SyncScope::System,
            other => match usize::try_from(other)
                .ok()
                .and_then(|i| cx.sync_scopes.get(i))
            {
                Some(Some(scope)) => *scope,
                Some(None) => return Err(s.unsupported(Feature::SyncScope)),
                None => return Err(s.malformed(B, code)),
            },
        };
        Ok(Atomic { ordering, scope })
    }

    /// `PHI: [ty, (value, block)*, fmf?]`, values signed-relative. A block named twice reuses the
    /// value of its first entry, as LLVM's reader does.
    fn phi(
        &mut self,
        s: &Stream<'_>,
        cx: &mut FnCx<'_>,
        r: &mut Ops<'_>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let code = FUNC_PHI;
        let bad = || s.malformed(B, code);
        let tid = table_id(s, cx, r.next(s)?)?;
        let ty = bc_ty(s, cx, u64::from(tid))?;
        let n = r.left() / 2;
        let fmf = if !r.left().is_multiple_of(2) {
            let raw = r.ops.last().copied().ok_or_else(bad)?;
            if cx.types.float_bits(ty).is_none() {
                return Err(bad());
            }
            fast_math(raw).ok_or_else(bad)?
        } else {
            FastMath::NONE
        };
        let mut incoming = Vec::new();
        m.reserve_exact(&mut incoming, n)?;
        let mut seen: HashMap<BlockId, Value> = HashMap::new();
        for _ in 0..n {
            m.tick(1)?;
            let raw = r.next(s)?;
            let bb = self.block(s, code, r.next(s)?)?;
            if let Some(&v) = seen.get(&bb) {
                incoming.push((v, bb));
                continue;
            }
            let rel = signed_vbr(raw);
            let id = i64::from(self.next)
                .checked_sub(rel)
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| s.err(BitcodeError::BadValueRef))?;
            let v = self.value_at(s, cx, id, ty, m)?;
            m.charge(std::mem::size_of::<(BlockId, Value)>().saturating_mul(2))?;
            seen.insert(bb, v);
            incoming.push((v, bb));
        }
        let kind = InstKind::Phi {
            incoming: incoming.into_boxed_slice(),
            fmf,
        };
        self.push(s, cx, code, (ty, tid), kind, m)
    }

    /// `CALL: [paramattrs, cc, fmf?, fnty, callee, args...]`.
    fn call(
        &mut self,
        s: &Stream<'_>,
        cx: &mut FnCx<'_>,
        r: &mut Ops<'_>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let code = FUNC_CALL;
        let bad = || s.malformed(B, code);
        let attr_list = r.next(s)?;
        let cc_info = r.next(s)?;
        if cc_info & !CALL_KNOWN != 0 {
            return Err(bad());
        }
        let fmf = if cc_info & CALL_FMF != 0 {
            let f = fast_math(r.next(s)?).ok_or_else(bad)?;
            if f.is_empty() {
                return Err(bad());
            }
            f
        } else {
            FastMath::NONE
        };
        let explicit = if cc_info & CALL_EXPLICIT_TYPE != 0 {
            Some(r.next(s)?)
        } else {
            None
        };
        match (cc_info & CALL_CCONV_MASK) >> CALL_CCONV_SHIFT {
            CC_C | CC_FAST => {}
            other => {
                let cc = u32::try_from(other).unwrap_or(u32::MAX);
                return Err(s.unsupported(Feature::CallingConvention(cc)));
            }
        }
        let tail = match (
            cc_info & CALL_TAIL != 0,
            cc_info & CALL_MUSTTAIL != 0,
            cc_info & CALL_NOTAIL != 0,
        ) {
            (false, false, false) => TailKind::None,
            (true, false, false) => TailKind::Tail,
            (true, true, false) | (false, true, false) => TailKind::MustTail,
            (false, false, true) => TailKind::NoTail,
            _ => return Err(bad()),
        };
        let (callee, callee_ty, callee_tid) = self.pair_id(s, cx, r, m)?;
        let fn_bc = match explicit {
            Some(raw) => raw,
            // The typed-pointer spelling without the explicit-type flag (pre-3.7 writers): the
            // callee pointer's contained type, as LLVM's reader takes it (`BitcodeReader.cpp:
            // 6886-6930` at `llvmorg-23.1.2`).
            None => {
                if !matches!(cx.types.get(callee_ty), Some(Type::Ptr { .. })) {
                    return Err(s.err(BitcodeError::BadType));
                }
                u64::from(Self::contained(cx, callee_tid, 0))
            }
        };
        let fn_ty = bc_ty(s, cx, fn_bc)?;
        let target = self.callee(cx, callee, fn_ty);
        let (ret, arity, vararg, nothing) = match cx.types.get(fn_ty) {
            Some(Type::Function {
                ret,
                params,
                vararg,
            }) => {
                let nothing =
                    executes_nothing(cx.consts, callee, (*ret, params, *vararg), cx.types);
                (*ret, params.len(), *vararg, nothing)
            }
            _ => return Err(s.err(BitcodeError::BadType)),
        };
        let dropped = nothing || matches!(target, Target::Intrinsic(_, DeclClass::Drop(_)));
        let mut args = Vec::new();
        m.reserve_exact(&mut args, arity)?;
        for i in 0..arity {
            m.tick(1)?;
            let p = cx
                .types
                .param(fn_ty, i)
                .ok_or_else(|| s.err(BitcodeError::BadType))?;
            match cx.types.get(p) {
                // A dropped marker's metadata operand (`noalias.scope.decl`'s scope, a debug
                // marker's location, variable and expression) is checked to name metadata and
                // not kept.
                Some(Type::Metadata) if dropped => self.metadata_operand(s, cx, r)?,
                Some(Type::Label | Type::Metadata) => {
                    return Err(refused(s, code, InstructionForm::LabelOrMetadata));
                }
                _ => args.push(self.typed(s, cx, r, p, m)?),
            }
        }
        if vararg {
            while r.left() > 0 {
                m.tick(1)?;
                let (v, _) = self.pair(s, cx, r, m)?;
                m.grow(&mut args, 1)?;
                args.push(v);
            }
        }
        r.end(s)?;
        let list = match attr_list.checked_sub(1) {
            None => None,
            Some(i) => Some(
                usize::try_from(i)
                    .ok()
                    .and_then(|i| cx.attr_lists.get(i))
                    .ok_or_else(bad)?,
            ),
        };
        if dropped {
            return self.drop_call(s, cx, m);
        }
        let mut enums = SiteEnums::default();
        let mut attrs = match list {
            None => None,
            Some(list) => {
                let bc_params = cx.bc_types.params(fn_bc).unwrap_or(&[]);
                let bc_types = cx.bc_types;
                let pointee = |p: usize| {
                    bc_params
                        .get(p)
                        .and_then(|&t| bc_types.pointee(u64::from(t)))
                };
                let resolved = list
                    .resolve(cx.bc_types, args.len(), pointee, cx.keep_enums, m)?
                    .ok_or_else(bad)?;
                enums = resolved.enums;
                // The lists were charged as they were resolved; the box is the call's.
                m.charge(std::mem::size_of::<CallAttrs>())?;
                Some(Box::new(CallAttrs {
                    func: resolved.func,
                    ret: resolved.ret,
                    params: resolved.params.into_boxed_slice(),
                }))
            }
        };
        if let Target::Intrinsic(_, class) = &target {
            // An older LLVM's memory intrinsic takes its alignment as an operand; the current
            // form states it as the pointers' `align` attribute, which lowering reads. A constant
            // alignment that is not a power of two is a malformed record, as an `align`
            // attribute of that value is.
            let upgraded = intrinsics::upgrade_legacy_memory(*class, &mut args, cx.consts)
                .map_err(|e| match e {
                    LegacyAlignmentError::Intrinsic(e) => {
                        Error::from(InputError::new(InputErrorKind::Intrinsic(e), s.location()))
                    }
                    LegacyAlignmentError::Malformed => bad(),
                })?;
            if let Some(legacy) = upgraded {
                attrs = upgrade_legacy_attrs(attrs, &mut enums, legacy, m)?;
            }
        }
        let callee = match target {
            Target::Callee(c) => c,
            Target::Intrinsic(f, class) => match intrinsics::bind(class, &args, cx.consts) {
                Ok(Bound::Air(op)) => Callee::Air { decl: f, op },
                Ok(Bound::Llvm(op)) => Callee::Llvm { decl: f, op },
                Ok(Bound::Unknown) => Callee::UnknownIntrinsic(f),
                // A declaration typed unlike the intrinsic's signature is another Metal
                // compiler's spelling of the operation, so the report names the declaration and
                // the function that calls it rather than a bitstream position alone.
                Err(IntrinsicError::SignatureMismatch) => {
                    let kind =
                        InputErrorKind::Intrinsic(IntrinsicError::DeclaredSignatureMismatch {
                            name: self.symbol_name(cx, f),
                        });
                    let at = Location::function(self.symbol_name(cx, self.func), None, None);
                    return Err(InputError::new(kind, at).into());
                }
                // An immediate this function computes, such as one of its parameters (OpenCL
                // C's `barrier(flags)` out of line): specialization binds the call where inlining
                // and constant propagation make it each call site's constant.
                Err(e) => match (e, class.template()) {
                    (IntrinsicError::ImmediateNotConstant, Some(template)) => {
                        Callee::Unbound { decl: f, template }
                    }
                    (e, _) => {
                        return Err(
                            InputError::new(InputErrorKind::Intrinsic(e), s.location()).into()
                        );
                    }
                },
            },
        };
        let call = Call {
            callee,
            args: args.into_boxed_slice(),
            fmf,
            tail,
            attrs,
            range: None,
        };
        // The arguments were charged as they were read; the payload's box is charged here.
        m.charge(std::mem::size_of::<Call>())?;
        if !enums.is_empty() {
            let id = InstId::new(
                u32::try_from(self.insts.len())
                    .map_err(|_| Error::LimitExceeded(Limit::InstructionCount))?,
            );
            m.grow(&mut self.call_enums, 1)?;
            self.call_enums.push((id, enums));
        }
        // `ResTypeID = getContainedTypeID(FTyID)`: the function type's return.
        let fn_tid = u32::try_from(fn_bc).map_err(|_| s.err(BitcodeError::BadType))?;
        let tid = Self::contained(cx, fn_tid, 0);
        self.push(s, cx, code, (ret, tid), InstKind::Call(Box::new(call)), m)
    }

    /// A relative metadata operand (`metadata !N` as a call argument): it must name module or
    /// function metadata.
    fn metadata_operand(
        &self,
        s: &Stream<'_>,
        cx: &FnCx<'_>,
        r: &mut Ops<'_>,
    ) -> Result<(), Error> {
        let rel = r.next32(s)?;
        let id = cx.md_ids.arena(u64::from(self.next.wrapping_sub(rel)));
        match id.and_then(|id| self.md(cx, id)) {
            Some(_) => Ok(()),
            None => Err(s.err(BitcodeError::BadMetadata)),
        }
    }

    /// The symbol of function `f`, for a diagnostic; `?` where the module has no such function
    /// or its name is not interned.
    fn symbol_name(&self, cx: &FnCx<'_>, f: FuncId) -> DiagName {
        let bytes = cx
            .funcs
            .get(f)
            .and_then(|f| cx.symbols.get(f.name))
            .unwrap_or(b"?");
        DiagName::new(String::from_utf8_lossy(bytes))
    }

    /// Classify a callee: a function whose type matches the call is direct, or an intrinsic
    /// when it is a declaration named with the stable `air.`/`llvm.` ABI prefix (classified
    /// once per declaration by `air::intrinsics`). Any other callee is a call through a pointer
    /// with the call's function type.
    fn callee(&self, cx: &FnCx<'_>, callee: Value, fn_ty: TypeId) -> Target {
        let func = match callee {
            Value::Const(c) => match cx.consts.get(c).map(|c| &c.value) {
                Some(Const::FuncAddr(f)) => Some(*f),
                _ => None,
            },
            _ => None,
        };
        let indirect = Target::Callee(Callee::Indirect { callee, fn_ty });
        let Some((f, decl)) = func.and_then(|f| Some((f, cx.funcs.get(f)?))) else {
            return indirect;
        };
        if decl.ty != fn_ty {
            return indirect;
        }
        match cx.intrinsics.binary_search_by_key(&f, |&(g, _)| g) {
            Ok(i) => match cx.intrinsics.get(i) {
                Some(&(_, class)) => Target::Intrinsic(f, class),
                None => Target::Callee(Callee::Direct(f)),
            },
            Err(_) => Target::Callee(Callee::Direct(f)),
        }
    }

    /// Check the block structure, resolve forward references, and assemble the body.
    fn finish(mut self, s: &Stream<'_>, m: &mut Meter) -> Result<DecodedBody, Error> {
        let bad_ref = || s.err(BitcodeError::BadValueRef);
        let declared = self
            .declared
            .ok_or_else(|| s.malformed(B, FUNC_DECLAREBLOCKS))?;
        if self.blocks.len() as u64 != u64::from(declared)
            || self.block_start as usize != self.insts.len()
        {
            return Err(s.malformed(B, FUNC_DECLAREBLOCKS));
        }
        // Resolve forward references; the first failure wins.
        let limit = self.insts.len();
        let mut failed = false;
        {
            let FnDecoder {
                insts,
                forward,
                local,
                module_count,
                ..
            } = &mut self;
            for inst in insts.iter_mut() {
                m.tick(1)?;
                inst.kind.for_each_value_mut(|v| {
                    let Value::Inst(i) = *v else {
                        return;
                    };
                    if (i.raw() as usize) < limit {
                        return;
                    }
                    let k = (u32::MAX - i.raw()) as usize;
                    let resolved = forward.get(k).and_then(|&(id, ty)| {
                        let (value, t) = *local.get(id.checked_sub(*module_count)? as usize)?;
                        (t == ty && matches!(value, Value::Inst(_))).then_some(value)
                    });
                    match resolved {
                        Some(value) => *v = value,
                        None => failed = true,
                    }
                });
            }
        }
        if failed {
            return Err(bad_ref());
        }
        // A value the metadata named ahead must be an instruction of the type it gave, as LLVM's
        // reader requires of a forward reference.
        for &(id, ty) in &self.md_ahead {
            m.tick(1)?;
            let defined = id
                .checked_sub(self.module_count)
                .and_then(|l| self.local.get(l as usize));
            if !matches!(defined, Some(&(Value::Inst(_), t)) if t == ty) {
                return Err(bad_ref());
            }
        }
        for &(bb, name) in &self.bb_names {
            if let Some(b) = self.blocks.get_mut(bb as usize) {
                b.name = Some(name);
            }
        }
        let mut blocks = Arena::new();
        for b in self.blocks {
            blocks.push(b, m)?;
        }
        // Each instruction's lists were charged as its record was read (and a call's boxes with
        // them), so the arena charges only its slots here, not `Body::push_inst`'s payload.
        let mut insts = Arena::new();
        for i in self.insts {
            insts.push(i, m)?;
        }
        Ok(DecodedBody {
            body: Body { blocks, insts },
            param_names: self.param_names,
            call_enums: self.call_enums,
        })
    }
}

/// `attrs` and `enums` of a legacy memory intrinsic's call, upgraded as LLVM's reader does: the
/// removed alignment operand's attributes go with it, the later positions move down, and the
/// leading pointer operands' `align` is the alignment the operand stated (replacing their own,
/// none for an alignment of 0).
pub(super) fn upgrade_legacy_attrs(
    attrs: Option<Box<CallAttrs>>,
    enums: &mut SiteEnums,
    legacy: intrinsics::LegacyAlignment,
    m: &mut Meter,
) -> Result<Option<Box<CallAttrs>>, Error> {
    if enums.params.len() > legacy.removed {
        enums.params.remove(legacy.removed);
    }
    let CallAttrs { func, ret, params } = match attrs {
        Some(a) => *a,
        None if legacy.align.is_none() => return Ok(None),
        None => {
            m.charge(std::mem::size_of::<CallAttrs>())?;
            CallAttrs::default()
        }
    };
    let mut params = params.into_vec();
    if params.len() > legacy.removed {
        params.remove(legacy.removed);
    }
    if legacy.align.is_some() {
        let missing = legacy.pointers.saturating_sub(params.len());
        m.reserve(&mut params, missing)?;
        params.resize(params.len().max(legacy.pointers), ParamAttrs::default());
    }
    for p in params.iter_mut().take(legacy.pointers) {
        p.align = legacy.align;
    }
    Ok(Some(Box::new(CallAttrs {
        func,
        ret,
        params: params.into_boxed_slice(),
    })))
}

/// What a call's callee operand names, before its arguments are read.
enum Target {
    /// A direct or indirect call.
    Callee(Callee),
    /// A call to a classified `air.*`/`llvm.*` declaration.
    Intrinsic(FuncId, DeclClass),
}

/// Whether a call of `callee` with signature `(ret, params, vararg)` is the one inline assembly MSL
/// accepts, `call void asm sideeffect "", ""()`: an empty template with an empty constraint string,
/// so no operand, result or clobber, and no flag but `sideeffect`. It assembles to no instruction
/// and names nothing it reads or writes. Its `sideeffect` only keeps an optimizer from removing it
/// or moving memory accesses across it (a shader generator writes it into loop bodies so that a
/// loop is kept): no value a race-free program computes depends on it. Decode drops the call, as it
/// drops the markers; any other inline assembly is kept, and refused where an entry reaches it.
fn executes_nothing(
    consts: &ConstTable,
    callee: Value,
    (ret, params, vararg): (TypeId, &[TypeId], bool),
    types: &TypeTable,
) -> bool {
    let empty = consts.inline_asm(callee).is_some_and(|a| {
        a.template.is_empty()
            && a.constraints.is_empty()
            && a.side_effects
            && !a.align_stack
            && !a.intel_dialect
            && !a.can_throw
    });
    empty && params.is_empty() && !vararg && matches!(types.get(ret), Some(Type::Void))
}

/// The value numbered `id` and its type: a module value below `module_count`, else a local one.
fn lookup(
    values: &[ModuleValue],
    consts: &ConstTable,
    module_count: u32,
    local: &[(Value, TypeId)],
    id: u32,
) -> Option<(Value, TypeId)> {
    match id.checked_sub(module_count) {
        None => {
            let c = values.get(id as usize)?.id;
            Some((Value::Const(c), consts.ty(c)?))
        }
        Some(l) => local.get(l as usize).copied(),
    }
}

/// What an `OLD_NODE` operand of bitcode type `idx` holds (`None`: no such type).
pub(crate) fn operand_type(
    bc_types: &BitcodeTypes,
    types: &TypeTable,
    idx: u64,
) -> Option<OperandType> {
    Some(match types.get(bc_types.ty(idx)?)? {
        Type::Metadata => OperandType::Metadata,
        Type::Void => OperandType::Void,
        _ => OperandType::Value,
    })
}

/// Bitcode type `idx` of the table, as a type id.
fn table_id(s: &Stream<'_>, cx: &FnCx<'_>, idx: u64) -> Result<u32, Error> {
    bc_ty(s, cx, idx)?;
    u32::try_from(idx).map_err(|_| s.err(BitcodeError::BadType))
}

/// The type id of the pointee of an operand of type `ty` and type id `tid`, which must be a
/// pointer: none ([`NO_TYPE_ID`]) where the pointer is opaque.
fn pointee_id(
    s: &Stream<'_>,
    cx: &FnCx<'_>,
    code: u32,
    (ty, tid): (TypeId, u32),
) -> Result<u32, Error> {
    match cx.types.get(ty) {
        Some(Type::Ptr { .. }) => Ok(cx.type_ids.contained(cx.bc_types, tid, 0)),
        _ => Err(s.malformed(B, code)),
    }
}

/// The erased IR type of bitcode type `idx`.
fn bc_ty(s: &Stream<'_>, cx: &FnCx<'_>, idx: u64) -> Result<TypeId, Error> {
    cx.bc_types
        .ty(idx)
        .ok_or_else(|| s.err(BitcodeError::BadType))
}

/// The remaining operands as aggregate indices (at least one).
fn indices(s: &Stream<'_>, r: &mut Ops<'_>, m: &mut Meter) -> Result<Box<[u32]>, Error> {
    if r.left() == 0 {
        return Err(s.malformed(B, r.code));
    }
    let mut out = Vec::new();
    m.reserve_exact(&mut out, r.left())?;
    while r.left() > 0 {
        out.push(r.next32(s)?);
    }
    Ok(out.into_boxed_slice())
}

/// The type id `extractvalue` reaches from aggregate `agg` (type id `agg_id`) by `indices`: a
/// struct's field `i`, an array's element, as LLVM's reader walks it (`BitcodeReader.cpp:
/// 5470-5492` at `llvmorg-23.1.2`). The indices were checked by [`TypeTable::aggregate_leaf`].
fn aggregate_leaf_id(cx: &FnCx<'_>, agg: TypeId, agg_id: u32, indices: &[u32]) -> u32 {
    let (mut cur, mut id) = (agg, agg_id);
    for &i in indices {
        let Some(t) = cx.types.get(cur) else {
            return NO_TYPE_ID;
        };
        (cur, id) = match t {
            Type::Struct { fields, .. } => match fields.get(i as usize) {
                Some(&f) => (f, cx.type_ids.contained(cx.bc_types, id, i)),
                None => return NO_TYPE_ID,
            },
            Type::Array { elem, .. } => (*elem, cx.type_ids.contained(cx.bc_types, id, 0)),
            _ => return NO_TYPE_ID,
        };
    }
    id
}

/// The type id of the element a `getelementptr` of source element type `src` (type id `src_id`)
/// addresses with `indices`: after the first index, a struct's field by its constant index, an
/// array's or vector's element, as LLVM's reader walks it (`BitcodeReader.cpp:5428-5445` at
/// `llvmorg-23.1.2`). A struct index that is not an integer constant reaches no id; the verifier
/// refuses such an index.
fn gep_element_id(cx: &FnCx<'_>, src: TypeId, src_id: u32, indices: &[Value]) -> u32 {
    let (mut cur, mut id) = (src, src_id);
    for v in indices.iter().skip(1) {
        let Some(t) = cx.types.get(cur) else {
            return NO_TYPE_ID;
        };
        (cur, id) = match t {
            Type::Struct { fields, .. } => {
                let field = match v {
                    Value::Const(c) => match cx.consts.get(*c).map(|c| &c.value) {
                        Some(Const::Int(i)) => u32::try_from(*i).ok(),
                        _ => None,
                    },
                    _ => None,
                };
                match field.and_then(|f| Some((f, *fields.get(f as usize)?))) {
                    Some((f, ty)) => (ty, cx.type_ids.contained(cx.bc_types, id, f)),
                    None => return NO_TYPE_ID,
                }
            }
            Type::Array { elem, .. } | Type::Vector { elem, .. } => {
                (*elem, cx.type_ids.contained(cx.bc_types, id, 0))
            }
            _ => return NO_TYPE_ID,
        };
    }
    id
}

/// A shuffle mask constant of `lanes` lanes; `None` lanes are poison (an `undef` lane is poison
/// in a mask, as in LLVM).
fn shuffle_mask(
    consts: &ConstTable,
    mask: Value,
    lanes: u32,
    m: &mut Meter,
) -> Result<Option<Box<[Option<u32>]>>, Error> {
    let Value::Const(c) = mask else {
        return Ok(None);
    };
    let Some(c) = consts.get(c) else {
        return Ok(None);
    };
    let mut out = Vec::new();
    m.reserve_exact(&mut out, lanes as usize)?;
    match &c.value {
        Const::Null => out.resize(lanes as usize, Some(0)),
        Const::Undef | Const::Poison => out.resize(lanes as usize, None),
        Const::Aggregate(elems) if elems.len() == lanes as usize => {
            for &e in elems.iter() {
                let lane = match consts.get(e).map(|e| &e.value) {
                    Some(Const::Int(v)) => match u32::try_from(*v) {
                        Ok(v) => Some(v),
                        Err(_) => return Ok(None),
                    },
                    Some(Const::Undef | Const::Poison) => None,
                    _ => return Ok(None),
                };
                out.push(lane);
            }
        }
        _ => return Ok(None),
    }
    Ok(Some(out.into_boxed_slice()))
}

/// LLVM's bitcode fast-math flags (`getDecodedFastMathFlags`). The legacy "unsafe algebra" bit
/// sets every flag. `None` for an unknown bit.
pub(crate) fn fast_math(raw: u64) -> Option<FastMath> {
    if raw & !0xFF != 0 {
        return None;
    }
    let bit = |n: u32, f: FastMath| {
        if raw & (1 << n) != 0 {
            f
        } else {
            FastMath::NONE
        }
    };
    let all = FastMath::ALL
        .iter()
        .fold(FastMath::NONE, |acc, &(f, _)| acc.union(f));
    Some(
        bit(0, all)
            .union(bit(1, FastMath::NNAN))
            .union(bit(2, FastMath::NINF))
            .union(bit(3, FastMath::NSZ))
            .union(bit(4, FastMath::ARCP))
            .union(bit(5, FastMath::CONTRACT))
            .union(bit(6, FastMath::AFN))
            .union(bit(7, FastMath::REASSOC)),
    )
}

/// An atomic ordering (`NotAtomic` is not one).
fn ordering(raw: u64) -> Option<Ordering> {
    Some(match raw {
        1 => Ordering::Unordered,
        2 => Ordering::Monotonic,
        3 => Ordering::Acquire,
        4 => Ordering::Release,
        5 => Ordering::AcqRel,
        6 => Ordering::SeqCst,
        _ => return None,
    })
}

/// `AtomicCmpXchgInst::getStrongestFailureOrdering`.
fn strongest_failure(success: Ordering) -> Ordering {
    match success {
        Ordering::Release | Ordering::Monotonic | Ordering::Unordered => Ordering::Monotonic,
        Ordering::Acquire | Ordering::AcqRel => Ordering::Acquire,
        Ordering::SeqCst => Ordering::SeqCst,
    }
}

/// An `atomicrmw` operator (`RMW_*`); `None` for one the IR does not model (`usub_cond`,
/// `usub_sat`, `fmaximum`, `fminimum`, …).
fn rmw_op(raw: u64) -> Option<AtomicRmwOp> {
    Some(match raw {
        0 => AtomicRmwOp::Xchg,
        1 => AtomicRmwOp::Add,
        2 => AtomicRmwOp::Sub,
        3 => AtomicRmwOp::And,
        4 => AtomicRmwOp::Nand,
        5 => AtomicRmwOp::Or,
        6 => AtomicRmwOp::Xor,
        7 => AtomicRmwOp::Max,
        8 => AtomicRmwOp::Min,
        9 => AtomicRmwOp::UMax,
        10 => AtomicRmwOp::UMin,
        11 => AtomicRmwOp::FAdd,
        12 => AtomicRmwOp::FSub,
        13 => AtomicRmwOp::FMax,
        14 => AtomicRmwOp::FMin,
        15 => AtomicRmwOp::UIncWrap,
        16 => AtomicRmwOp::UDecWrap,
        _ => return None,
    })
}

/// The refusal of a record of `code` for `form`.
fn refused(s: &Stream<'_>, code: u32, form: InstructionForm) -> Error {
    s.unsupported(Feature::Instruction { code, form })
}

/// A 0/1 flag operand.
fn flag(s: &Stream<'_>, code: u32, v: u64) -> Result<bool, Error> {
    match v {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(s.malformed(B, code)),
    }
}
