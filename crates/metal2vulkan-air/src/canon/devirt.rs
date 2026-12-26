//! Devirtualization of the inlined entry.
//!
//! Inlining takes direct calls. A call through a function pointer is devirtualized here, over the
//! one inlined body, and inlining then runs again on the direct calls it made
//! ([`super::inline_rounds`]):
//!
//! - **A constant function address.** A call whose callee is the constant address of a defined
//!   function (or of a visible-function reference linking resolved), at that function's own
//!   type, is a direct call to it: the shape a function pointer argument has once the helper that
//!   calls it is inlined. A function an explicit call stack calls is called through its enter
//!   marker instead (`Cx::enters`). At another type it stays, and the post-check refuses it.
//! - **Visible-function tables.** The entry's `visible_function_table` parameters are read as
//!   buffers of `u32` words (`pipeline::table`): `size()` loads word 1,
//!   `is_null_visible_function_table` compares word 0 with 0, and entry `i` is word `2 + i`, the
//!   function pointer's value. So is a function pointer loaded from a program-scope constant, whose
//!   functions' addresses become their words (`super::function_words`), whether it is called or
//!   only compared. A function pointer so made (through `phi`, `select`, `freeze`, and
//!   no-op casts whose other operands are words too) is carried as that word: an equality
//!   comparison of two words (or a word and null, 0) compares words, a `ptrtoint` is the word,
//!   and a call through it is a **switch at the call** over
//!   the functions the pipeline can place in a table ([`Candidate`]s) whose type is the call's:
//!   each case calls one directly, and the default (a null entry, or a word no candidate of this
//!   type has; both undefined in Metal, see `pipeline::table`) calls nothing and yields zero. The
//!   switch dispatches on the call's own operand, so its divergence is the source call's: the rule
//!   for switches the translation introduces over one use does not apply to it.
//!
//! Nothing here refuses a call SCCP may still remove. A candidate that cannot be imported, of
//! the call's type or of a type unknown because its module did not decode, is called through a
//! declaration that the post-check refuses with that candidate's reason; a table call no
//! candidate can answer is the empty switch, whose default answers, because a table entry holds a
//! handle and a handle exists only for a linked function. A word used any other
//! way (stored to a buffer, compared with something that is not one, or merged with a pointer from
//! memory) is an escape ([`Escapes`]): the use takes `poison` in its place, after a call the
//! post-check refuses as `DynamicCall` if it survives.
//!
//! **Arguments.** A word, or a table's resource id, that a direct call or a switch's calls take as
//! an argument is passed as a pointer again, an `inttoptr` before the call ([`Passed`]): once the
//! callee is inlined its uses there are of that `inttoptr`, which the next pass reads as the word
//! or the id it was made of. A copy of a recursive function that takes it unchanged in every
//! activation takes the root's (`super::recursion`). A parameter that varies between activations and
//! is used as a word is its function's word, which each call of the function passes
//! ([`Passing`]).
//!
//! **Tables loaded from memory**. A table held in memory, an argument buffer's
//! `visible_function_table` member, is the 8 bytes of its resource id (`gpuResourceID`, the
//! member's AIR type is a pointer of that size; an array member is an `i64` that `inttoptr`
//! makes the table). A table value made of such loads ([`ids`]: a `load` of it, an `inttoptr`
//! of an `i64`, and `phi`, `select`, `freeze`, and no-op casts of those and of null, `undef`, or
//! `poison`, and of an entry parameter's table, whose id is the address of its words) is
//! carried as its `i64` id: the load reads the id (`load i64` from the same address), and a table operation on it is word `w` of the table of that id
//! ([`FunctionTable::Word`], which the access family reads at the id, the device address of the
//! table's words): `size()` is word 1, `is_null_visible_function_table` word 0 = 0,
//! and entry `i` word `2 + i`, a function-pointer word as above. Every word of the null table
//! itself, the constant, is 0 and reads nothing. A store of one stores its id,
//! the 8 bytes Metal stores (a table copied into memory). An id used any other way is an
//! escape as a word is. A table operation on anything else is left as it is, and a call through it
//! is `DynamicCall`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::budget::Meter;
use crate::error::{DiagName, Error, Feature, MissingInput, Unsupported};
use crate::intrinsics::{AirIntrinsic, FunctionTable};
use crate::ir::ArgIdx;
use crate::ir::{AddrSpace, Align, BlockId, Body, Call, Callee, CastOp, Const};
use crate::ir::{BinOp, IntPredicate, ModuleParts, Type, TypeId, Users, Value};
use crate::ir::{ConstExpr, ConstId, GlobalId};
use crate::ir::{Constant, FastMath, FuncId, Function, Idx, Inst, InstId, InstKind};

use super::fold::Folder;
use super::function_memory;
use super::function_table::{FIRST_ENTRY_WORD, SIZE_WORD};
use super::link::{self, Candidate, Stub, Stubs};
use super::out::Blocks;
use super::recursion::Passing;
use super::renumber::isomorphism;
use super::rewrite::{hold, invariant, scoped, Renamed, UNBUILT};
use super::sccp::{self, Fact, FcState};

/// An entry parameter that is a visible-function table.
#[derive(Clone, Copy, Debug)]
pub(super) struct TableParam {
    /// Its LLVM parameter index.
    pub arg: u32,
}

/// What a pass devirtualizes against.
pub(super) struct Cx<'a> {
    /// The entry's table parameters.
    pub tables: &'a [TableParam],
    /// The functions a table can hold.
    pub candidates: &'a [Candidate],
    /// The linked modules, whose types an unimported candidate's are.
    pub linked: &'a [link::LinkedModule],
    /// The entry's parameter types.
    pub params: &'a [TypeId],
    /// The functions an explicit call stack calls (recursion), each with its group's marker: a case
    /// of one of them is no direct call but a call of the marker with the switch's word before the
    /// call's arguments, one case block for all of a group's words (`super::recursion`).
    pub groups: &'a BTreeMap<FuncId, FuncId>,
    /// The functions an explicit call stack calls, each with its enter marker: a call through
    /// one's constant address calls the marker, as every direct call to it does.
    pub enters: &'a BTreeMap<FuncId, FuncId>,
    /// How those functions pass a function pointer that differs between their activations.
    pub passing: &'a Passing,
    /// The word each function whose address is taken is carried as.
    pub words: &'a FunctionWords,
    /// The function constants as SCCP sees them, and the entry's name: what the constants bound
    /// so far decide of a call through a pointer is decided before the call becomes a switch
    /// ([`sccp::facts`]).
    pub fcs: &'a HashMap<GlobalId, FcState>,
    pub name: &'a DiagName,
}

impl Cx<'_> {
    /// Whether `v` is an entry parameter's table.
    fn is_table(&self, v: Value) -> bool {
        matches!(v, Value::Arg(a) if self.tables.iter().any(|t| t.arg == a.raw()))
    }
}

/// The word a function's address is carried as.
///
/// A function a table can hold (a [`Candidate`]) has its handle's word, the one a table entry
/// holding it has, so a table's entry and the function's address compare as Metal compares them
/// (a table's entry holding a function equals that function's address). Every other function whose
/// address a body the entry reaches takes as a value has a word of the stage's own, past every
/// handle the pipeline numbers, ascending in function order: one only `private_functions` links,
/// one the module defines that is not visible, and a visible-function reference no linked function
/// resolves (whose every surviving use is refused as a call to it is). Metal's own value of a
/// function pointer is a GPU address that differs between pipelines of one descriptor, so no
/// program can depend on it; only equality, and the function called, are Metal's answers.
#[derive(Debug, Default)]
pub(super) struct FunctionWords {
    /// Each function's word: a definition's, or a stub declaration's that is not resolved.
    of: BTreeMap<FuncId, u32>,
    /// Per function type, the defined functions that have a word of the stage's own.
    own: BTreeMap<TypeId, Vec<(u32, FuncId)>>,
}

impl FunctionWords {
    /// The words of `candidates` and of `addressed`, the defined functions and unresolved stubs
    /// whose address a reached body takes, those no candidate is numbered from `first_own` in
    /// function order.
    pub(super) fn new(
        parts: &ModuleParts,
        candidates: &[Candidate],
        addressed: &BTreeSet<FuncId>,
        first_own: u32,
        m: &mut Meter,
    ) -> Result<FunctionWords, Error> {
        let mut words = FunctionWords::default();
        let entry = std::mem::size_of::<(FuncId, u32)>() * 2;
        for c in candidates {
            m.tick(1)?;
            if let Ok(g) = c.def {
                m.charge(entry)?;
                words.of.insert(g, c.word);
            }
        }
        let mut next = first_own;
        for &f in addressed {
            m.tick(1)?;
            if words.of.contains_key(&f) {
                continue;
            }
            let func = parts
                .funcs
                .get(f)
                .ok_or_else(|| invariant("an addressed function out of range"))?;
            m.charge(entry * 2)?;
            words.of.insert(f, next);
            if func.body.is_some() {
                words.own.entry(func.ty).or_default().push((next, f));
            }
            next = next
                .checked_add(1)
                .ok_or_else(|| invariant("function words past the word space"))?;
        }
        Ok(words)
    }

    /// The word of `f`, a definition or an unresolved stub, when it has one.
    pub(super) fn word(&self, f: FuncId) -> Option<u32> {
        self.of.get(&f).copied()
    }

    /// Whether any function has a word: a table can hold it, or its address is taken.
    pub(super) fn any(&self) -> bool {
        !self.of.is_empty()
    }

    /// Whether a body the entry reaches takes the address of a function no table can hold.
    pub(super) fn taken(&self) -> bool {
        !self.own.is_empty()
    }

    /// The defined functions of type `ty` that have a word of the stage's own.
    fn own(&self, ty: TypeId) -> &[(u32, FuncId)] {
        self.own.get(&ty).map_or(&[], Vec::as_slice)
    }
}

/// What one pass made of the body.
pub(super) struct Pass {
    pub body: Body,
    /// Whether it made a direct call to a defined function (inlining runs again).
    pub calls: bool,
    /// Whether a copy of a recursive function takes a function's word as a parameter, so what a
    /// call passes for it may be read as a word yet: another pass runs.
    pub passes: bool,
}

/// The table a table operation reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableRef {
    /// An entry parameter, read as a buffer of words.
    Param(Value),
    /// A table loaded from memory, by its resource id ([`ids`]): an id-web value, or null, `undef`,
    /// or `poison`.
    Id(Value),
}

/// How one instruction is rewritten.
#[derive(Clone, Copy, Debug)]
enum Plan {
    /// A function-pointer `phi`, `select`, or `freeze`, carried as its `i32` word.
    Retype,
    /// Replaced by this operand (a no-op cast of a function pointer or a table, a `ptrtoint` to
    /// `i32`, an `inttoptr` that makes a table of its id).
    Forward(Value),
    /// `size()`: word 1 of the table.
    Size(TableRef),
    /// `is_null_visible_function_table`: word 0 of the table is 0.
    IsNull(TableRef),
    /// Entry `index` of the table: word `2 + index`.
    Lookup { table: TableRef, index: Value },
    /// An equality comparison of function pointers, as words.
    Cmp,
    /// `ptrtoint` of a function pointer to another width than 32.
    Word(CastOp),
    /// A call made direct to this function.
    Direct(FuncId),
    /// A call through a table: the switch of this site.
    Site(usize),
    /// A table loaded from memory: the load of its resource id, `load i64` from its address.
    IdLoad,
    /// A table `phi`, `select`, or `freeze`, carried as its `i64` resource id.
    IdRetype,
    /// A table stored to memory: the store of its resource id, the 8 bytes Metal stores.
    IdStore,
    /// A function pointer loaded from memory: `load i64` from its address, the word in its low
    /// half.
    WordLoad,
    /// A parameter of a recursive function's copy: the call of the marker of its word
    /// ([`Passing::words`]).
    Param(FuncId),
    /// A function pointer made of an integer (`inttoptr`) other than 32 bits wide: that integer
    /// cast to the word's 32 bits by this.
    FromInt(CastOp),
    /// A function pointer stored to memory: its word, zero-extended to the pointer's 8 bytes.
    WordStore,
    /// A call through a word an unsupplied function constant leaves undefined ([`Fact::Settled`]):
    /// a call of this refused declaration with the word, so SCCP deletes it, and the post-check
    /// refuses it if it survives, as the call through the pointer was.
    Unfolded(FuncId),
}

/// The cases of one call through a table: each case's word and its arm, the arms in block order,
/// and the zero of the call's type the default yields (`None` for a `void` call).
struct Site {
    cases: Vec<(u32, usize)>,
    arms: Vec<Arm>,
    zero: Option<ConstId>,
}

/// One case block of a [`Site`]: it calls `callee` with the call's arguments, or, for a group
/// (`Cx::groups`), its marker with the switch's word first.
#[derive(Clone, Copy, Debug)]
struct Arm {
    callee: FuncId,
    grouped: bool,
}

impl Site {
    /// The site of `words`, each a word and the function a table holding it calls: a function of
    /// a group ([`Cx::groups`]) shares its group's block, and another function an explicit call
    /// stack calls is called through its enter marker ([`Cx::enters`]).
    fn new(words: Vec<(u32, FuncId)>, cx: &Cx<'_>, zero: Option<ConstId>) -> Site {
        let mut cases = Vec::with_capacity(words.len());
        let mut arms: Vec<Arm> = Vec::with_capacity(words.len());
        for (word, f) in words {
            let arm = match cx.groups.get(&f) {
                Some(&marker) => {
                    let found = arms.iter().position(|a| a.grouped && a.callee == marker);
                    found.unwrap_or_else(|| {
                        arms.push(Arm {
                            callee: marker,
                            grouped: true,
                        });
                        arms.len() - 1
                    })
                }
                None => {
                    arms.push(Arm {
                        callee: cx.enters.get(&f).copied().unwrap_or(f),
                        grouped: false,
                    });
                    arms.len() - 1
                }
            };
            cases.push((word, arm));
        }
        Site { cases, arms, zero }
    }

    /// The heap bytes the site holds.
    fn bytes(&self) -> usize {
        self.cases.len() * std::mem::size_of::<(u32, usize)>()
            + self.arms.len() * std::mem::size_of::<Arm>()
    }
}

/// Devirtualize `body`, the entry's inlined body: `None` when nothing is to be done.
pub(super) fn pass(
    body: &Body,
    parts: &mut ModuleParts,
    stubs: &mut Stubs,
    cx: &Cx<'_>,
    m: &mut Meter,
) -> Result<Option<Pass>, Error> {
    scoped(m, |m, held| {
        let Some(analysis) = analyze(body, parts, stubs, cx, m, held)? else {
            return Ok(None);
        };
        let (calls, passes) = (analysis.calls, analysis.passes);
        let body = emit(body, parts, &analysis, cx, m, held)?;
        Ok(Some(Pass {
            body,
            calls,
            passes,
        }))
    })
}

/// The plans of one pass.
struct Analysis {
    plans: BTreeMap<InstId, Plan>,
    sites: Vec<Site>,
    calls: bool,
    /// [`Pass::passes`].
    passes: bool,
    /// The function-pointer words (the web), which the rewrite carries as `i32`, and the tables
    /// carried as their `i64` resource ids ([`ids`]).
    words: BTreeSet<InstId>,
    /// The uses of a word in no position a word can take ([`Escapes`]).
    escapes: Escapes,
    /// The words and tables each call takes as arguments, each once.
    passed: BTreeMap<InstId, Vec<Passed>>,
    /// The declaration of [`FunctionTable::Word`], when a table operation reads a table by its
    /// resource id.
    word: Option<FuncId>,
    /// Each function address's word as an `i32` constant, for the word operands.
    addrs: BTreeMap<ConstId, ConstId>,
    /// Each constant converting a function's address to an integer, as its word at that width:
    /// replaced in every operand.
    consts: BTreeMap<ConstId, ConstId>,
    /// Whether an entry parameter's table is carried as its resource id, beside others.
    param_ids: bool,
}

/// A word, or a table carried as its resource id, that a call takes as an argument: the call takes
/// a pointer made of it again.
#[derive(Clone, Copy, Debug)]
struct Passed {
    value: InstId,
    /// Whether it is a table.
    table: bool,
}

/// The uses of words that are no word operations (a word stored to a buffer, or compared with
/// something that is not one). Each such instruction takes `poison` of the
/// pointer's type in place of the word, and a call to a declaration refused as `DynamicCall`
/// precedes it (or, for a `phi`, its block's first other instruction): the post-check refuses
/// that call if SCCP keeps it, so the `poison` is never observed, and a use SCCP removes costs
/// nothing.
///
/// A use of the word of a visible-function reference no linked function resolves is refused
/// the same way, with the reference's own refusal (`NeedsInput(LinkedFunction)`), as Metal
/// refuses to make a pipeline whose function takes such an address ("unresolved
/// visible function reference"), but only where the use survives, as a call to it is.
#[derive(Default)]
struct Escapes {
    /// The instructions that take `poison` for their word operands.
    users: BTreeSet<InstId>,
    /// The refused declarations called before each instruction they precede.
    markers: BTreeMap<InstId, Vec<FuncId>>,
    /// The refused declaration of an escape (`void ()`).
    decl: Option<FuncId>,
    /// The refused declaration (`void ()`) of each unresolved stub whose word is used.
    missing: BTreeMap<FuncId, FuncId>,
    /// `poison` of each pointer type a word had.
    poison: BTreeMap<TypeId, ConstId>,
}

impl Escapes {
    /// Record `u`, an instruction of `body` using a word of `words` in no position a word can
    /// take.
    fn record(
        &mut self,
        (body, words): (&Body, &dyn Fn(InstId) -> bool),
        (parts, stubs): (&mut ModuleParts, &mut Stubs),
        u: InstId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        if self.users.contains(&u) {
            return Ok(());
        }
        let inst = body
            .insts
            .get(u)
            .ok_or_else(|| invariant("a user out of range"))?;
        let charge = std::mem::size_of::<InstId>() * 4;
        hold(m, held, charge)?;
        self.users.insert(u);
        let decl = match self.decl {
            Some(d) => d,
            None => {
                let e = Unsupported::not_implemented(Feature::DynamicCall).into();
                let d = refused_marker(parts, stubs, b"function pointer", e, m)?;
                self.decl = Some(d);
                d
            }
        };
        self.mark(body, u, decl, m, held)?;
        let mut tys = Vec::new();
        inst.kind.for_each_value(|v| {
            if let Value::Inst(i) = v {
                if words(i) {
                    tys.push(body.insts.get(i).map(|w| w.ty));
                }
            }
        });
        for ty in tys {
            let ty = ty.ok_or_else(|| invariant("a word out of range"))?;
            if let std::collections::btree_map::Entry::Vacant(slot) = self.poison.entry(ty) {
                let poison = Constant {
                    ty,
                    value: Const::Poison,
                };
                let c = parts.consts.intern(poison, m)?;
                hold(m, held, std::mem::size_of::<(TypeId, ConstId)>() * 2)?;
                slot.insert(c);
            }
        }
        Ok(())
    }
}

impl Escapes {
    /// Call `decl`, a refused declaration, before `u`, or before a `phi`'s block's first other
    /// instruction.
    fn mark(
        &mut self,
        body: &Body,
        u: InstId,
        decl: FuncId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let inst = body
            .insts
            .get(u)
            .ok_or_else(|| invariant("a user out of range"))?;
        let at = match inst.kind {
            InstKind::Phi { .. } => {
                let block = body
                    .block_of(u)
                    .and_then(|b| body.blocks.get(b))
                    .ok_or_else(|| invariant("a phi outside the blocks"))?;
                block
                    .inst_ids()
                    .find(|&i| {
                        !matches!(
                            body.insts.get(i).map(|i| &i.kind),
                            Some(InstKind::Phi { .. })
                        )
                    })
                    .ok_or_else(|| invariant("a block without a terminator"))?
            }
            _ => u,
        };
        let decls = self.markers.entry(at).or_default();
        if !decls.contains(&decl) {
            let charge = std::mem::size_of::<(InstId, FuncId)>() * 2;
            hold(m, held, charge)?;
            decls.push(decl);
        }
        Ok(())
    }

    /// Refuse `u`, which uses the word of `stub`, an unresolved stub, as a surviving call to it
    /// is refused (see the type's docs).
    fn missing(
        &mut self,
        (body, parts, stubs): (&Body, &mut ModuleParts, &mut Stubs),
        (u, stub): (InstId, FuncId),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let decl = match self.missing.get(&stub) {
            Some(&d) => d,
            None => {
                let e = match stubs.get(stub) {
                    Some(Stub::Missing(s)) => Error::NeedsInput(MissingInput::LinkedFunction {
                        symbol: DiagName::new(String::from_utf8_lossy(&s.0)),
                    }),
                    Some(Stub::Refused(e)) => e.clone(),
                    Some(Stub::Resolved { .. }) | None => {
                        return Err(invariant("a word of a stub that is not unresolved"))
                    }
                };
                let d = refused_marker(parts, stubs, b"visible function reference", e, m)?;
                hold(m, held, std::mem::size_of::<(FuncId, FuncId)>() * 2)?;
                self.missing.insert(stub, d);
                d
            }
        };
        self.mark(body, u, decl, m, held)
    }
}

/// The refused declaration of type `ret (i32)` a settled call through a word returning `ret`
/// calls with its word ([`Plan::Unfolded`]): `DynamicCall` if a call to it survives, as a call
/// through a pointer that is no constant is.
fn unfolded_decl(
    parts: &mut ModuleParts,
    stubs: &mut Stubs,
    ret: TypeId,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let ty = parts.types.function(ret, &[i32t], m)?;
    let e = Unsupported::not_implemented(Feature::DynamicCall).into();
    refused(parts, stubs, (b"function pointer", ty), e, m)
}

/// A refused declaration of type `void ()` named `name`, whose surviving call the post-check
/// refuses with `e`.
fn refused_marker(
    parts: &mut ModuleParts,
    stubs: &mut Stubs,
    name: &[u8],
    e: Error,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let void = parts.types.intern(Type::Void, m)?;
    let ty = parts.types.function(void, &[], m)?;
    refused(parts, stubs, (name, ty), e, m)
}

/// The defined function a call through constant `callee` at type `fn_ty` calls, if any: for a stub or
/// a dynamic library's import, what a call to it calls ([`Stubs::target`]).
pub(super) fn constant_target(
    parts: &ModuleParts,
    stubs: &Stubs,
    callee: Value,
    fn_ty: TypeId,
) -> Option<FuncId> {
    let Value::Const(c) = callee else {
        return None;
    };
    let Some(Const::FuncAddr(f)) = parts.consts.get(c).map(|k| &k.value) else {
        return None;
    };
    let target = stubs.target(*f);
    let func = parts.funcs.get(target)?;
    (func.body.is_some() && func.ty == fn_ty).then_some(target)
}

/// Whether `v` is a constant a function-pointer word can take the place of: null (word 0),
/// `undef`, or `poison`.
fn word_constant(parts: &ModuleParts, v: Value) -> bool {
    match v {
        Value::Const(c) => matches!(
            parts.consts.get(c).map(|k| &k.value),
            Some(Const::Null | Const::Undef | Const::Poison)
        ),
        Value::Arg(_) | Value::Inst(_) => false,
    }
}

fn is_ptr(parts: &ModuleParts, ty: TypeId) -> bool {
    matches!(parts.types.get(ty), Some(Type::Ptr { .. }))
}

/// A declaration whose surviving call the post-check refuses with `e`, named `name`, of type
/// `ty`.
fn refused(
    parts: &mut ModuleParts,
    stubs: &mut Stubs,
    (name, ty): (&[u8], TypeId),
    e: Error,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let id = declare(parts, (name, ty), m)?;
    stubs.refuse(id, e, m)?;
    Ok(id)
}

/// The declaration of [`FunctionTable::Word`], `i32 (i64, i32)`: the module's own when it
/// already has one of that name and type (an earlier pass made it), else a new one. The name is
/// no AIR intrinsic's; the call's callee states the operation.
fn word_decl(parts: &mut ModuleParts, m: &mut Meter) -> Result<FuncId, Error> {
    const NAME: &[u8] = b"visible_function_table word";
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let i64t = parts.types.intern(Type::Int(64), m)?;
    let ty = parts.types.function(i32t, &[i64t, i32t], m)?;
    declare_once(parts, (NAME, ty), m)
}

/// The module's own declaration named `name`, of function type `ty`, or else a new one.
pub(super) fn declare_once(
    parts: &mut ModuleParts,
    (name, ty): (&[u8], TypeId),
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let found = parts
        .funcs
        .iter()
        .find(|(_, f)| f.body.is_none() && f.ty == ty && parts.symbols.get(f.name) == Some(name));
    match found {
        Some((id, _)) => Ok(id),
        None => declare(parts, (name, ty), m),
    }
}

/// A new declaration named `name`, of function type `ty`.
pub(super) fn declare(
    parts: &mut ModuleParts,
    (name, ty): (&[u8], TypeId),
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let params = match parts.types.get(ty) {
        Some(Type::Function { params, .. }) => params.len(),
        _ => return Err(invariant("a call's type is not a function type")),
    };
    let sym = parts.symbols.intern(name, m)?;
    let f = Function::plain((sym, ty), params, None, m)?;
    parts.funcs.push(f, m)
}

/// How table value `inst` is carried as its resource id, if it can be: a plain `load` reads the id
/// from the same address, an `inttoptr` of an `i64` is that `i64`, a no-op cast is its operand's
/// id, and a `phi`, `select`, or `freeze` merges ids. The operands whose ids it carries go to
/// `carried`.
fn id_plan(
    (body, parts, cx): (&Body, &ModuleParts, &Cx<'_>),
    inst: &Inst,
    carried: &mut Vec<Value>,
) -> Option<Plan> {
    if !is_ptr(parts, inst.ty) {
        return None;
    }
    match &inst.kind {
        InstKind::Load {
            volatile: false,
            atomic: None,
            ..
        } => Some(Plan::IdLoad),
        InstKind::Cast {
            op: CastOp::IntToPtr,
            v,
        } => {
            let bits = body
                .value_ty(&parts.consts, cx.params, *v)
                .and_then(|t| parts.types.int_bits(t));
            (bits == Some(64)).then_some(Plan::Forward(*v))
        }
        InstKind::Call(call) => match call.callee {
            Callee::Direct(f) if !is_fn_ptr(parts, inst.ty) => {
                cx.passing.words.get(&f).copied().map(Plan::Param)
            }
            _ => None,
        },
        InstKind::Cast {
            op: CastOp::Bitcast | CastOp::AddrSpaceCast,
            v,
        } => {
            carried.push(*v);
            Some(Plan::Forward(*v))
        }
        InstKind::Freeze(v) => {
            carried.push(*v);
            Some(Plan::IdRetype)
        }
        InstKind::Select { t, f, .. } => {
            carried.extend([*t, *f]);
            Some(Plan::IdRetype)
        }
        InstKind::Phi { incoming, .. } => {
            carried.extend(incoming.iter().map(|&(x, _)| x));
            Some(Plan::IdRetype)
        }
        _ => None,
    }
}

/// Whether `user`, a user of `v`, is a pointer that carries it on: a `phi`, `select`, `freeze` or
/// no-op cast of it.
fn carries(parts: &ModuleParts, user: &Inst, v: InstId) -> bool {
    let of = match &user.kind {
        InstKind::Phi { .. } | InstKind::Freeze(_) => true,
        InstKind::Select { c, .. } => *c != Value::Inst(v),
        InstKind::Cast { op, .. } => matches!(op, CastOp::Bitcast | CastOp::AddrSpaceCast),
        _ => false,
    };
    of && is_ptr(parts, user.ty)
}

/// The id web: the table values carried as their `i64` resource ids, found from `seeds` (the table
/// operands of table operations on no entry parameter) through each member's carried operands and
/// its `phi`, `select`, `freeze`, and no-op cast users. A value is a member when it has an
/// [`id_plan`] and every operand it carries is a member, an entry parameter's table, or null,
/// `undef`, or `poison`; the others are pruned to a fixed point, and a table operation on one is
/// left as it is.
fn ids(
    (body, parts, cx): (&Body, &ModuleParts, &Cx<'_>),
    seeds: &[Value],
    users: &Users,
    m: &mut Meter,
    held: &mut usize,
) -> Result<BTreeMap<InstId, Plan>, Error> {
    let entry = std::mem::size_of::<(InstId, Plan)>() * 2;
    let one = std::mem::size_of::<InstId>() * 2;
    let mut members: BTreeMap<InstId, Plan> = BTreeMap::new();
    let mut seen: BTreeSet<InstId> = BTreeSet::new();
    let mut work: Vec<InstId> = Vec::new();
    let mut carried = Vec::new();
    let push = |work: &mut Vec<InstId>, i: InstId, m: &mut Meter, held: &mut usize| {
        hold(m, held, std::mem::size_of::<InstId>())?;
        work.push(i);
        Ok::<(), Error>(())
    };
    for &v in seeds {
        if let Value::Inst(i) = v {
            push(&mut work, i, m, held)?;
        }
    }
    while let Some(v) = work.pop() {
        m.tick(1)?;
        if seen.contains(&v) {
            continue;
        }
        hold(m, held, one)?;
        seen.insert(v);
        let inst = body
            .insts
            .get(v)
            .ok_or_else(|| invariant("a table value out of range"))?;
        carried.clear();
        let Some(plan) = id_plan((body, parts, cx), inst, &mut carried) else {
            continue;
        };
        hold(m, held, entry)?;
        members.insert(v, plan);
        for &x in &carried {
            if let Value::Inst(i) = x {
                if !seen.contains(&i) {
                    push(&mut work, i, m, held)?;
                }
            }
        }
        for &u in users.get(v) {
            if seen.contains(&u) {
                continue;
            }
            let user = body
                .insts
                .get(u)
                .ok_or_else(|| invariant("a user out of range"))?;
            if carries(parts, user, v) {
                push(&mut work, u, m, held)?;
            }
        }
    }
    let mut check: Vec<InstId> = members.keys().copied().collect();
    hold(m, held, check.len() * std::mem::size_of::<InstId>())?;
    while let Some(v) = check.pop() {
        m.tick(1)?;
        if !members.contains_key(&v) {
            continue;
        }
        let inst = body
            .insts
            .get(v)
            .ok_or_else(|| invariant("a table value out of range"))?;
        carried.clear();
        id_plan((body, parts, cx), inst, &mut carried);
        let fine = carried.iter().all(|&x| match x {
            Value::Inst(i) => members.contains_key(&i),
            Value::Arg(_) => cx.is_table(x),
            Value::Const(_) => word_constant(parts, x),
        });
        if !fine {
            members.remove(&v);
            for &u in users.get(v) {
                if members.contains_key(&u) {
                    hold(m, held, std::mem::size_of::<InstId>())?;
                    check.push(u);
                }
            }
        }
    }
    Ok(members)
}

/// A table operation on no entry parameter: the operation, its table operand, and an entry lookup's
/// index.
struct IdOp {
    at: InstId,
    op: FunctionTable,
    table: Value,
    index: Option<Value>,
}

/// The function constant `v` holds the address of, what a call to it calls for a stub's or a
/// dynamic-library import's ([`Stubs::target`]), with its word when it has one.
fn addr_word(parts: &ModuleParts, stubs: &Stubs, cx: &Cx<'_>, v: Value) -> Option<(FuncId, u32)> {
    let Value::Const(c) = v else {
        return None;
    };
    let Some(Const::FuncAddr(f)) = parts.consts.get(c).map(|k| &k.value) else {
        return None;
    };
    let target = stubs.target(*f);
    cx.words.word(target).map(|w| (target, w))
}

/// Whether `ty` is a function pointer's type: a pointer into the thread space, as a function's
/// address is.
pub(super) fn is_fn_ptr(parts: &ModuleParts, ty: TypeId) -> bool {
    matches!(
        parts.types.get(ty),
        Some(Type::Ptr {
            space: AddrSpace::Thread
        })
    )
}

/// Whether `ptr`, an address, points into memory a function pointer can be written to: a thread's or
/// its threadgroup's. Metal refuses a function pointer as a buffer's pointee, so one
/// in device or constant memory has no Metal meaning to keep.
fn holds_fn_ptrs(body: &Body, parts: &ModuleParts, cx: &Cx<'_>, ptr: Value) -> bool {
    matches!(
        body.value_ty(&parts.consts, cx.params, ptr)
            .and_then(|t| parts.types.get(t)),
        Some(Type::Ptr {
            space: AddrSpace::Thread | AddrSpace::Threadgroup
        })
    )
}

/// Whether `ptr` points into constant memory. A function pointer loaded from there is a
/// program-scope constant's, which holds the functions' words (`super::function_words`): Metal
/// refuses a buffer of function pointers.
fn constant_address(body: &Body, parts: &ModuleParts, cx: &Cx<'_>, ptr: Value) -> bool {
    matches!(
        body.value_ty(&parts.consts, cx.params, ptr)
            .and_then(|t| parts.types.get(t)),
        Some(Type::Ptr {
            space: AddrSpace::Constant
        })
    )
}

/// The instruction `v` is where it is a function pointer made of a 32-bit integer: the word an
/// earlier pass passed to a function since inlined ([`Passed`]).
fn made_of_word((body, parts, cx): (&Body, &ModuleParts, &Cx<'_>), v: Value) -> Option<InstId> {
    let Value::Inst(i) = v else {
        return None;
    };
    let inst = body.insts.get(i).filter(|n| is_fn_ptr(parts, n.ty))?;
    let InstKind::Cast {
        op: CastOp::IntToPtr,
        v: x,
    } = inst.kind
    else {
        return None;
    };
    let ty = body.value_ty(&parts.consts, cx.params, x)?;
    (parts.types.int_bits(ty) == Some(32)).then_some(i)
}

/// The instruction `v` is where it is a function pointer loaded from a program-scope constant,
/// which holds the function's word.
fn constants_word((body, parts, cx): (&Body, &ModuleParts, &Cx<'_>), v: Value) -> Option<InstId> {
    let Value::Inst(i) = v else {
        return None;
    };
    let inst = body.insts.get(i).filter(|n| is_fn_ptr(parts, n.ty))?;
    let loaded = matches!(inst.kind, InstKind::Load { ptr, volatile: false, atomic: None, .. }
        if constant_address(body, parts, cx, ptr));
    loaded.then_some(i)
}

/// Push to `out` the operands `kind` carries when it is a carrier of a function pointer: a
/// `phi`, a `select` (its condition aside), a `freeze`, or a no-op cast. Whether it is one.
pub(super) fn carried(kind: &InstKind, out: &mut Vec<Value>) -> bool {
    match kind {
        InstKind::Phi { incoming, .. } => {
            out.extend(incoming.iter().map(|&(x, _)| x));
            true
        }
        InstKind::Select { t, f, .. } => {
            out.extend([*t, *f]);
            true
        }
        InstKind::Freeze(x)
        | InstKind::Cast {
            op: CastOp::Bitcast | CastOp::AddrSpaceCast,
            v: x,
        } => {
            out.push(*x);
            true
        }
        _ => false,
    }
}

/// What a call through a word may call ([`reach`]).
#[derive(Default)]
struct Reach {
    /// The functions whose constant addresses flow into the word.
    funcs: BTreeSet<FuncId>,
    /// Whether a word that may be any function's flows into it too: a table's entry, a pointer
    /// loaded from memory, or one made of an integer.
    any: bool,
    /// Whether a table's entry flows into it.
    table: bool,
}

/// What the word `callee`, a member of `web`, may hold: the carriers' operands back to the
/// constant addresses and the words that may be any function's. `entries` says whether `body` reads
/// an entry of any table, which a word loaded from a thread's memory may then be.
fn reach(
    (body, parts, stubs, cx): (&Body, &ModuleParts, &Stubs, &Cx<'_>),
    (plans, entries): (&BTreeMap<InstId, Plan>, bool),
    callee: Value,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Reach, Error> {
    let mut r = Reach::default();
    let mut stack = vec![callee];
    let mut seen = BTreeSet::new();
    let mut ops = Vec::new();
    while let Some(v) = stack.pop() {
        m.tick(1)?;
        let Value::Inst(i) = v else {
            if let Some((f, _)) = addr_word(parts, stubs, cx, v) {
                hold(m, held, std::mem::size_of::<FuncId>() * 2)?;
                r.funcs.insert(f);
            }
            continue;
        };
        if !seen.insert(i) {
            continue;
        }
        hold(m, held, std::mem::size_of::<InstId>() * 3)?;
        let inst = body
            .insts
            .get(i)
            .ok_or_else(|| invariant("a word out of range"))?;
        ops.clear();
        if carried(&inst.kind, &mut ops) {
            hold(m, held, ops.len() * std::mem::size_of::<Value>())?;
            stack.extend(ops.iter().copied());
            continue;
        }
        r.any = true;
        // A word an earlier pass passed to a function may be a table's entry: no other pointer is
        // made of a 32-bit integer.
        r.table |= match &inst.kind {
            InstKind::Load { ptr, .. } => entries && holds_fn_ptrs(body, parts, cx, *ptr),
            _ => {
                matches!(plans.get(&i), Some(Plan::Lookup { .. } | Plan::Param(_)))
                    || made_of_word((body, parts, cx), v).is_some()
            }
        };
    }
    Ok(r)
}

fn analyze(
    body: &Body,
    parts: &mut ModuleParts,
    stubs: &mut Stubs,
    cx: &Cx<'_>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<Analysis>, Error> {
    let mut plans: BTreeMap<InstId, Plan> = BTreeMap::new();
    let mut calls = false;
    // The function-pointer words (the web).
    let mut web: BTreeSet<InstId> = BTreeSet::new();
    let mut seeds = Vec::new();
    let mut id_ops: Vec<IdOp> = Vec::new();
    // The values a use needs as words: a call's callee that is no constant, a carrier of a
    // function's address, what a function's address is compared with, a pointer made of a word
    // or loaded from a program-scope constant where it is compared, carried, or stored, and one
    // loaded from memory that holds functions where it is compared.
    let mut demand: Vec<InstId> = Vec::new();
    // The calls through a pointer that is no constant: each call, its callee, and its type.
    let mut indirect: Vec<(InstId, InstId, TypeId)> = Vec::new();
    // The parameters of recursive functions that are words in some copy.
    let mut worded: BTreeSet<(FuncId, u32)> = BTreeSet::new();
    // The stores of an entry parameter's table.
    let mut table_stores: Vec<InstId> = Vec::new();
    // The stores of a function's address.
    let mut addr_stores: Vec<InstId> = Vec::new();
    // Each function address's word as an `i32` constant, and each constant converting a
    // function's address to an integer (`ptrtoint`) as its word at that width.
    let mut addrs: BTreeMap<ConstId, ConstId> = BTreeMap::new();
    let mut consts: BTreeMap<ConstId, ConstId> = BTreeMap::new();
    // The instructions whose `ptrtoint` constants are words.
    let mut const_users: Vec<InstId> = Vec::new();
    let mut read: BTreeSet<ConstId> = BTreeSet::new();
    let charge = std::mem::size_of::<(InstId, Plan)>() * 2;
    let mut operands: Vec<Value> = Vec::new();
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        // The functions' addresses among the operands (a call's callee is no operand here).
        operands.clear();
        match &inst.kind {
            InstKind::Call(call) => operands.extend(call.args.iter().copied()),
            kind => kind.for_each_value(|v| operands.push(v)),
        }
        let mut converts = false;
        for &v in &operands {
            let Value::Const(c) = v else {
                continue;
            };
            if let Some((_, w)) = addr_word(parts, stubs, cx, v) {
                if read.insert(c) {
                    hold(m, held, std::mem::size_of::<(ConstId, ConstId)>() * 3)?;
                    let i32t = parts.types.intern(Type::Int(32), m)?;
                    let word = Constant {
                        ty: i32t,
                        value: Const::Int(u64::from(w)),
                    };
                    let word = parts.consts.intern(word, m)?;
                    addrs.insert(c, word);
                }
                continue;
            }
            let Some(k) = parts.consts.get(c) else {
                continue;
            };
            let Const::Expr(ConstExpr::Cast {
                op: CastOp::PtrToInt,
                ops: [a],
            }) = &k.value
            else {
                continue;
            };
            let (a, ty) = (*a, k.ty);
            let Some((_, w)) = addr_word(parts, stubs, cx, Value::Const(a)) else {
                continue;
            };
            converts = true;
            if read.insert(c) {
                let bits = parts.types.int_bits(ty).unwrap_or(64);
                let w = if bits >= 32 {
                    u64::from(w)
                } else {
                    u64::from(w) & ((1u64 << bits) - 1)
                };
                hold(m, held, std::mem::size_of::<(ConstId, ConstId)>() * 3)?;
                let word = parts.consts.intern(
                    Constant {
                        ty,
                        value: Const::Int(w),
                    },
                    m,
                )?;
                consts.insert(c, word);
            }
        }
        if converts {
            hold(m, held, std::mem::size_of::<InstId>())?;
            const_users.push(i);
        }
        let is_addr = |v: Value| addr_word(parts, stubs, cx, v).is_some();
        match &inst.kind {
            InstKind::ICmp {
                pred: IntPredicate::Eq | IntPredicate::Ne,
                a,
                b,
            } => {
                for (x, y) in [(*a, *b), (*b, *a)] {
                    if let (true, Value::Inst(y)) = (is_addr(x), y) {
                        hold(m, held, std::mem::size_of::<InstId>())?;
                        demand.push(y);
                    }
                }
                // Two functions' addresses, or one and null, compare as their words.
                let null = |v: Value| {
                    matches!(v, Value::Const(c)
                        if matches!(parts.consts.get(c).map(|k| &k.value), Some(Const::Null)))
                };
                if (is_addr(*a) && (is_addr(*b) || null(*b))) || (null(*a) && is_addr(*b)) {
                    hold(m, held, charge)?;
                    plans.insert(i, Plan::Cmp);
                }
            }
            InstKind::Store { val, ptr, .. }
                if is_addr(*val) && !is_addr(*ptr) && holds_fn_ptrs(body, parts, cx, *ptr) =>
            {
                hold(m, held, std::mem::size_of::<InstId>())?;
                addr_stores.push(i);
            }
            InstKind::Store { val, .. } if cx.is_table(*val) => {
                hold(m, held, std::mem::size_of::<InstId>())?;
                table_stores.push(i);
            }
            kind if is_ptr(parts, inst.ty) => {
                operands.clear();
                if carried(kind, &mut operands) && operands.iter().any(|&v| is_addr(v)) {
                    hold(m, held, std::mem::size_of::<InstId>())?;
                    demand.push(i);
                }
            }
            _ => {}
        }
        // `operands` are a pointer's carried ones by now, none where it carries none.
        let as_words: &[Value] = match &inst.kind {
            InstKind::ICmp {
                pred: IntPredicate::Eq | IntPredicate::Ne,
                ..
            }
            | InstKind::Cast {
                op: CastOp::PtrToInt,
                ..
            } => &operands,
            InstKind::Store { val, ptr, .. } if holds_fn_ptrs(body, parts, cx, *ptr) => {
                std::slice::from_ref(val)
            }
            _ if is_ptr(parts, inst.ty) => &operands,
            _ => &[],
        };
        for &v in as_words {
            let word =
                made_of_word((body, parts, cx), v).or_else(|| constants_word((body, parts, cx), v));
            if let Some(y) = word {
                hold(m, held, std::mem::size_of::<InstId>())?;
                demand.push(y);
            }
        }
        let InstKind::Call(call) = &inst.kind else {
            continue;
        };
        match &call.callee {
            Callee::Direct(f) => {
                if let Some(&param) = cx.passing.params.get(f) {
                    hold(m, held, std::mem::size_of::<(FuncId, u32)>() * 2)?;
                    worded.insert(param);
                }
            }
            Callee::Air {
                op: AirIntrinsic::FunctionTable(op),
                ..
            } => {
                if !matches!(
                    op,
                    FunctionTable::Size | FunctionTable::IsNull | FunctionTable::GetFunctionPointer
                ) {
                    continue;
                }
                let Some(&table) = call.args.first() else {
                    continue;
                };
                let index = match op {
                    FunctionTable::GetFunctionPointer => Some(
                        *call
                            .args
                            .get(1)
                            .ok_or_else(|| invariant("a table lookup without an index"))?,
                    ),
                    _ => None,
                };
                let Value::Arg(_) = table else {
                    hold(m, held, std::mem::size_of::<IdOp>())?;
                    id_ops.push(IdOp {
                        at: i,
                        op: *op,
                        table,
                        index,
                    });
                    continue;
                };
                if !cx.is_table(table) {
                    continue;
                }
                let plan = match index {
                    None if *op == FunctionTable::Size => Plan::Size(TableRef::Param(table)),
                    None => Plan::IsNull(TableRef::Param(table)),
                    Some(index) => {
                        hold(m, held, charge)?;
                        web.insert(i);
                        seeds.push(i);
                        Plan::Lookup {
                            table: TableRef::Param(table),
                            index,
                        }
                    }
                };
                hold(m, held, charge)?;
                plans.insert(i, plan);
            }
            Callee::Indirect { callee, fn_ty } => {
                if let Some(target) = constant_target(parts, stubs, *callee, *fn_ty) {
                    hold(m, held, charge)?;
                    let enter = cx.enters.get(&target).copied();
                    calls |= enter.is_none();
                    plans.insert(i, Plan::Direct(enter.unwrap_or(target)));
                } else if let Value::Inst(c) = callee {
                    hold(m, held, std::mem::size_of::<(InstId, InstId, TypeId)>())?;
                    indirect.push((i, *c, *fn_ty));
                }
            }
            _ => {}
        }
    }
    if cx.words.any() && super::promote::has_memory(body) {
        demand.extend(function_memory::compared(body, parts, cx.params, m, held)?);
    }
    // What a call of a recursive function passes for a parameter that is a word: a function's
    // is demanded as one, and a table's read as its resource id.
    let mut tables: Vec<Value> = Vec::new();
    let mut passes = !worded.is_empty();
    if passes {
        for inst in body.insts.values() {
            m.tick(1)?;
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            let Callee::Direct(marker) = call.callee else {
                continue;
            };
            let Some((called, first)) = cx.passing.calls.get(&marker) else {
                continue;
            };
            for (at, &v) in (0u32..).zip(call.args.iter().skip(*first)) {
                if !called.iter().any(|&f| worded.contains(&(f, at))) {
                    continue;
                }
                let Value::Inst(y) = v else { continue };
                let made = body.insts.get(y);
                let made = made.ok_or_else(|| invariant("an argument out of range"))?;
                if matches!(
                    made.kind,
                    InstKind::Cast {
                        op: CastOp::IntToPtr,
                        ..
                    }
                ) {
                    continue;
                }
                hold(m, held, std::mem::size_of::<(InstId, Value)>())?;
                match is_fn_ptr(parts, made.ty) {
                    true => demand.push(y),
                    false => tables.push(v),
                }
            }
        }
    }
    // What the function constants bound so far decide of the values a use needs as words, by
    // SCCP's fixpoint over the body as it stands (`sccp::facts`). A call whose callee they make one
    // function's address is a direct call to it. A call whose callee is undefined, computed from
    // an unsupplied constant, is settled: a call of a refused declaration (SCCP deletes it, or the
    // post-check refuses it), and no switch is built over every function its pointer might be. A
    // value they settle is no word.
    let mut settled: BTreeSet<InstId> = BTreeSet::new();
    if !indirect.is_empty() || !demand.is_empty() {
        scoped(m, |m, scratch| {
            let facts = {
                let mut scx = sccp::Context {
                    folder: Folder::new((&parts.types, &parts.data_layout), &mut parts.consts),
                    globals: &parts.globals,
                    fcs: cx.fcs,
                    name: cx.name.clone(),
                };
                sccp::facts(body, &mut scx, m, scratch)?
            };
            demand.retain(|&d| facts.of(Value::Inst(d)) != Fact::Settled);
            for &(call, callee, fn_ty) in &indirect {
                m.tick(1)?;
                let fact = facts.of(Value::Inst(callee));
                let target = match fact {
                    Fact::Const(k) => constant_target(parts, stubs, Value::Const(k), fn_ty),
                    Fact::Settled | Fact::Varies => None,
                };
                match (fact, target) {
                    (Fact::Settled, _) => {
                        hold(m, held, std::mem::size_of::<InstId>() * 3)?;
                        settled.insert(call);
                    }
                    (_, Some(target)) => {
                        hold(m, held, charge)?;
                        let enter = cx.enters.get(&target).copied();
                        calls |= enter.is_none();
                        plans.insert(call, Plan::Direct(enter.unwrap_or(target)));
                    }
                    (_, None) => {
                        hold(m, held, std::mem::size_of::<InstId>())?;
                        demand.push(callee);
                    }
                }
            }
            Ok(())
        })?;
    }
    tables.extend(id_ops.iter().map(|o| o.table));
    hold(m, held, id_ops.len() * std::mem::size_of::<Value>())?;
    let users = match seeds.is_empty() && tables.is_empty() && demand.is_empty() {
        true => None,
        false => {
            let users = Users::of(body, m)?;
            *held = held.saturating_add(users.ledger_bytes());
            Some(users)
        }
    };
    // The tables loaded from memory: each operation on one carried as its resource id reads its
    // words by that id.
    let mut idweb: BTreeMap<InstId, Plan> = BTreeMap::new();
    let mut word = None;
    let mut param_ids = false;
    if let (Some(users), false) = (&users, tables.is_empty()) {
        idweb = ids((body, parts, cx), &tables, users, m, held)?;
        let mut operands = Vec::new();
        for (&v, plan) in &idweb {
            passes |= matches!(plan, Plan::Param(_));
            if let Some(inst) = body.insts.get(v) {
                id_plan((body, parts, cx), inst, &mut operands);
            }
            param_ids |= operands.drain(..).any(|x| cx.is_table(x));
        }
        // An entry parameter's table is stored as its id beside those read as one.
        if !idweb.is_empty() {
            param_ids |= !table_stores.is_empty();
            hold(m, held, charge * table_stores.len())?;
            plans.extend(table_stores.iter().map(|&i| (i, Plan::IdStore)));
        }
        for o in &id_ops {
            let read = match o.table {
                Value::Inst(t) => idweb.contains_key(&t),
                other => word_constant(parts, other),
            };
            if !read {
                continue;
            }
            let table = TableRef::Id(o.table);
            let plan = match (o.op, o.index) {
                (FunctionTable::Size, _) => Plan::Size(table),
                (FunctionTable::IsNull, _) => Plan::IsNull(table),
                (_, Some(index)) => {
                    hold(m, held, charge)?;
                    web.insert(o.at);
                    seeds.push(o.at);
                    Plan::Lookup { table, index }
                }
                (_, None) => return Err(invariant("a table lookup without an index")),
            };
            hold(m, held, charge)?;
            plans.insert(o.at, plan);
            if word.is_none() {
                word = Some(word_decl(parts, m)?);
            }
        }
        for (&v, &plan) in &idweb {
            hold(m, held, charge)?;
            plans.insert(v, plan);
        }
    }
    let mut sites = Vec::new();
    let mut escapes = Escapes::default();
    // The calls that take a word or a table as an argument.
    let mut passing: BTreeSet<InstId> = BTreeSet::new();
    if !seeds.is_empty() || !demand.is_empty() {
        let users = users
            .as_ref()
            .ok_or_else(|| invariant("function-pointer words without their users"))?;
        // The web: the table lookups, and every value connected to a word's use through the
        // carriers and the equality comparisons that is a carrier, a pointer loaded from memory, or
        // one made of an integer. A carrier is followed back to its operands and forward to its
        // carrier users; a comparison of two pointers makes both words when one is.
        let mut work: Vec<InstId> = seeds
            .iter()
            .copied()
            .chain(demand.iter().copied())
            .collect();
        hold(m, held, work.len() * std::mem::size_of::<InstId>())?;
        let mut tried: BTreeSet<InstId> = BTreeSet::new();
        let mut ops = Vec::new();
        while let Some(v) = work.pop() {
            m.tick(1)?;
            if !tried.insert(v) {
                continue;
            }
            hold(m, held, std::mem::size_of::<InstId>() * 3)?;
            let inst = body
                .insts
                .get(v)
                .ok_or_else(|| invariant("a word out of range"))?;
            ops.clear();
            // A lookup is already a member.
            let member = if web.contains(&v) {
                true
            } else if is_ptr(parts, inst.ty) && carried(&inst.kind, &mut ops) {
                hold(m, held, ops.len() * std::mem::size_of::<InstId>() + charge)?;
                work.extend(ops.iter().filter_map(|&x| match x {
                    Value::Inst(x) => Some(x),
                    _ => None,
                }));
                web.insert(v);
                true
            } else if is_fn_ptr(parts, inst.ty) {
                let plan = match &inst.kind {
                    InstKind::Load {
                        ptr,
                        volatile: false,
                        atomic: None,
                        ..
                    } if holds_fn_ptrs(body, parts, cx, *ptr)
                        || constant_address(body, parts, cx, *ptr) =>
                    {
                        Some(Plan::WordLoad)
                    }
                    InstKind::Cast {
                        op: CastOp::IntToPtr,
                        v: x,
                    } => {
                        match body
                            .value_ty(&parts.consts, cx.params, *x)
                            .and_then(|t| parts.types.int_bits(t))
                        {
                            Some(32) => Some(Plan::Forward(*x)),
                            Some(bits) if bits > 32 => Some(Plan::FromInt(CastOp::Trunc)),
                            Some(_) => Some(Plan::FromInt(CastOp::ZExt)),
                            None => None,
                        }
                    }
                    InstKind::Call(call) => match call.callee {
                        Callee::Direct(f) => cx.passing.words.get(&f).copied().map(|word| {
                            passes = true;
                            Plan::Param(word)
                        }),
                        _ => None,
                    },
                    _ => None,
                };
                match plan {
                    Some(plan) => {
                        hold(m, held, charge * 2)?;
                        plans.insert(v, plan);
                        web.insert(v);
                        true
                    }
                    None => false,
                }
            } else {
                false
            };
            if !member {
                continue;
            }
            for &u in users.get(v) {
                let user = body
                    .insts
                    .get(u)
                    .ok_or_else(|| invariant("a user out of range"))?;
                if let InstKind::ICmp {
                    pred: IntPredicate::Eq | IntPredicate::Ne,
                    a,
                    b,
                } = user.kind
                {
                    for x in [a, b] {
                        if let Value::Inst(x) = x {
                            if x != v {
                                hold(m, held, std::mem::size_of::<InstId>())?;
                                work.push(x);
                            }
                        }
                    }
                }
                if carries(parts, user, v) {
                    hold(m, held, std::mem::size_of::<InstId>())?;
                    work.push(u);
                }
            }
        }
        // A carrier any other operand of which is no word (a `phi` or `select` of a word and a
        // pointer from an argument) is no word either, and neither is what it carries on: it
        // stays a pointer, and the words it takes are escapes.
        let mut check: Vec<InstId> = web.iter().copied().collect();
        hold(m, held, check.len() * std::mem::size_of::<InstId>())?;
        while let Some(v) = check.pop() {
            m.tick(1)?;
            if !web.contains(&v) {
                continue;
            }
            let inst = body
                .insts
                .get(v)
                .ok_or_else(|| invariant("a word out of range"))?;
            ops.clear();
            // A lookup, a load, or an integer's pointer is a word whatever its operands.
            if !carried(&inst.kind, &mut ops) {
                continue;
            }
            let fine = ops.iter().all(|&x| match x {
                Value::Inst(i) => web.contains(&i),
                other => {
                    word_constant(parts, other) || addr_word(parts, stubs, cx, other).is_some()
                }
            });
            if !fine {
                web.remove(&v);
                for &u in users.get(v) {
                    if web.contains(&u) {
                        hold(m, held, std::mem::size_of::<InstId>())?;
                        check.push(u);
                    }
                }
            }
        }
        let entry = |c: &Call| {
            matches!(
                c.callee,
                Callee::Air {
                    op: AirIntrinsic::FunctionTable(
                        FunctionTable::GetFunctionPointer | FunctionTable::Word
                    ),
                    ..
                }
            )
        };
        m.tick(u32::try_from(body.insts.len()).unwrap_or(u32::MAX))?;
        let entries =
            (body.insts.values()).any(|i| matches!(&i.kind, InstKind::Call(c) if entry(c)));
        // Every use of every word.
        let mut refusals: BTreeMap<(Option<usize>, TypeId), FuncId> = BTreeMap::new();
        // The refused declaration of each return type a settled call has.
        let mut unfolded: BTreeMap<TypeId, FuncId> = BTreeMap::new();
        let members: Vec<InstId> = web.iter().copied().collect();
        hold(m, held, members.len() * std::mem::size_of::<InstId>())?;
        for &v in &members {
            let inst = body
                .insts
                .get(v)
                .ok_or_else(|| invariant("a word out of range"))?;
            if let std::collections::btree_map::Entry::Vacant(slot) = plans.entry(v) {
                let plan = match &inst.kind {
                    InstKind::Cast { v: x, .. } => Plan::Forward(*x),
                    _ => Plan::Retype,
                };
                hold(m, held, charge)?;
                slot.insert(plan);
            }
            let word = Value::Inst(v);
            for &u in users.get(v) {
                m.tick(1)?;
                if web.contains(&u) {
                    continue;
                }
                let user = body
                    .insts
                    .get(u)
                    .ok_or_else(|| invariant("a user out of range"))?;
                let is_word = |x: Value| match x {
                    Value::Inst(i) => web.contains(&i),
                    Value::Const(c) => {
                        matches!(parts.consts.get(c).map(|k| &k.value), Some(Const::Null))
                            || addr_word(parts, stubs, cx, x).is_some()
                    }
                    Value::Arg(_) => false,
                };
                // Each user is decided by its own operands, whichever word reaches it first.
                let plan = match &user.kind {
                    InstKind::ICmp {
                        pred: IntPredicate::Eq | IntPredicate::Ne,
                        a,
                        b,
                    } if is_word(*a) && is_word(*b) => Some(Plan::Cmp),
                    InstKind::Cast {
                        op: CastOp::PtrToInt,
                        v: x,
                    } => match parts.types.int_bits(user.ty) {
                        Some(32) => Some(Plan::Forward(*x)),
                        Some(bits) if bits > 32 => Some(Plan::Word(CastOp::ZExt)),
                        Some(_) => Some(Plan::Word(CastOp::Trunc)),
                        None => None,
                    },
                    // A word stored to memory a function pointer can live in: its 8 bytes.
                    InstKind::Store { val, ptr, .. }
                        if *val == word && *ptr != word && holds_fn_ptrs(body, parts, cx, *ptr) =>
                    {
                        Some(Plan::WordStore)
                    }
                    // A call through the word: a switch over the functions it may hold.
                    InstKind::Call(call) => {
                        if call.args.contains(&word) {
                            hold(m, held, std::mem::size_of::<InstId>() * 2)?;
                            passing.insert(u);
                        }
                        match call.callee {
                            Callee::Indirect { callee, fn_ty } if callee == word => {
                                if plans.contains_key(&u) {
                                    continue;
                                }
                                if settled.contains(&u) {
                                    let decl = match unfolded.get(&user.ty) {
                                        Some(&d) => d,
                                        None => {
                                            let d = unfolded_decl(parts, stubs, user.ty, m)?;
                                            hold(
                                                m,
                                                held,
                                                std::mem::size_of::<(TypeId, FuncId)>() * 2,
                                            )?;
                                            unfolded.insert(user.ty, d);
                                            d
                                        }
                                    };
                                    Some(Plan::Unfolded(decl))
                                } else {
                                    let of = (body, &*parts, &*stubs, cx);
                                    let r = reach(of, (&plans, entries), word, m, held)?;
                                    let site = site(
                                        (parts, stubs),
                                        cx,
                                        (fn_ty, user.ty),
                                        &r,
                                        &mut refusals,
                                        m,
                                    )?;
                                    Some(match site {
                                        Ok(s) => {
                                            calls |= s.arms.iter().any(|a| {
                                                parts
                                                    .funcs
                                                    .get(a.callee)
                                                    .is_some_and(|f| f.body.is_some())
                                            });
                                            let bytes = s.bytes();
                                            hold(m, held, bytes)?;
                                            sites.push(s);
                                            Plan::Site(sites.len() - 1)
                                        }
                                        Err(none) => Plan::Direct(none),
                                    })
                                }
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                match plan {
                    Some(plan) => {
                        if let std::collections::btree_map::Entry::Vacant(slot) = plans.entry(u) {
                            hold(m, held, charge)?;
                            slot.insert(plan);
                        }
                    }
                    // Decided once every call through a word has its plan.
                    None if passing.contains(&u) => {}
                    None => {
                        let words = |i: InstId| web.contains(&i) || idweb.contains_key(&i);
                        escapes.record((body, &words), (parts, stubs), u, m, held)?
                    }
                }
            }
        }
    }
    // A function's address stored to memory: its word's 8 bytes.
    for &u in &addr_stores {
        if let std::collections::btree_map::Entry::Vacant(slot) = plans.entry(u) {
            hold(m, held, charge)?;
            slot.insert(Plan::WordStore);
        }
    }
    // Whether call `u` takes a word or a table it is given as an argument: a direct call, or one
    // that becomes one.
    let takes = |plans: &BTreeMap<InstId, Plan>, u: InstId, user: &Inst| match &user.kind {
        InstKind::Call(call) => {
            matches!(call.callee, Callee::Direct(_))
                || matches!(
                    plans.get(&u),
                    Some(Plan::Direct(_) | Plan::Site(_) | Plan::Unfolded(_))
                )
        }
        _ => false,
    };
    // Every use of every resource id: a table operation reading it, a member carrying it on, a
    // store of it (the id is the table's representation in memory), or a call that takes it as an
    // argument, else an escape.
    if let Some(users) = &users {
        let mut carried = Vec::new();
        for &v in idweb.keys() {
            for &u in users.get(v) {
                m.tick(1)?;
                let user = body
                    .insts
                    .get(u)
                    .ok_or_else(|| invariant("a user out of range"))?;
                if let InstKind::Store { val, ptr, .. } = &user.kind {
                    if *val == Value::Inst(v) && *ptr != Value::Inst(v) {
                        if let std::collections::btree_map::Entry::Vacant(slot) = plans.entry(u) {
                            hold(m, held, charge)?;
                            slot.insert(Plan::IdStore);
                        }
                        continue;
                    }
                }
                let fine = match plans.get(&u) {
                    Some(
                        Plan::Size(TableRef::Id(t))
                        | Plan::IsNull(TableRef::Id(t))
                        | Plan::Lookup {
                            table: TableRef::Id(t),
                            ..
                        },
                    ) => {
                        // The table operand alone (an entry index is no table).
                        *t == Value::Inst(v)
                            && match &user.kind {
                                InstKind::Call(call) => {
                                    call.args.iter().skip(1).all(|&x| x != Value::Inst(v))
                                }
                                _ => false,
                            }
                    }
                    _ if idweb.contains_key(&u) => {
                        carried.clear();
                        id_plan((body, parts, cx), user, &mut carried);
                        let mut operands = 0usize;
                        user.kind
                            .for_each_value(|x| operands += usize::from(x == Value::Inst(v)));
                        let as_carried = carried.iter().filter(|&&x| x == Value::Inst(v)).count();
                        operands == as_carried
                    }
                    _ if takes(&plans, u, user) => {
                        hold(m, held, std::mem::size_of::<InstId>() * 2)?;
                        passing.insert(u);
                        true
                    }
                    _ => false,
                };
                if !fine {
                    let words = |i: InstId| web.contains(&i) || idweb.contains_key(&i);
                    escapes.record((body, &words), (parts, stubs), u, m, held)?;
                }
            }
        }
    }
    let mut passed: BTreeMap<InstId, Vec<Passed>> = BTreeMap::new();
    for &u in &passing {
        m.tick(1)?;
        let user = body
            .insts
            .get(u)
            .ok_or_else(|| invariant("a user out of range"))?;
        if !takes(&plans, u, user) {
            let words = |i: InstId| web.contains(&i) || idweb.contains_key(&i);
            escapes.record((body, &words), (parts, stubs), u, m, held)?;
            continue;
        }
        let InstKind::Call(call) = &user.kind else {
            return Err(invariant("an argument of no call"));
        };
        // A settled call keeps none of its arguments.
        if matches!(plans.get(&u), Some(Plan::Unfolded(_))) {
            continue;
        }
        let mut taken: Vec<Passed> = Vec::new();
        for &x in &call.args {
            let Value::Inst(value) = x else { continue };
            let table = !web.contains(&value);
            let known = taken.iter().any(|t| t.value == value);
            if known || (table && !idweb.contains_key(&value)) {
                continue;
            }
            hold(m, held, std::mem::size_of::<Passed>())?;
            taken.push(Passed { value, table });
        }
        hold(m, held, std::mem::size_of::<(InstId, Vec<Passed>)>() * 2)?;
        passed.insert(u, taken);
    }
    // A use of an unresolved stub's word (a word operand the rewrite replaces, or a `ptrtoint`
    // of its address) is refused where it survives ([`Escapes`]).
    let word_users = plans
        .iter()
        .filter(|(_, p)| matches!(p, Plan::Retype | Plan::Cmp | Plan::WordStore))
        .map(|(&u, _)| u)
        .chain(const_users.iter().copied())
        .collect::<Vec<_>>();
    hold(m, held, word_users.len() * std::mem::size_of::<InstId>())?;
    for u in word_users {
        m.tick(1)?;
        let user = body
            .insts
            .get(u)
            .ok_or_else(|| invariant("a user out of range"))?;
        let mut stubs_used = Vec::new();
        user.kind.for_each_value(|x| {
            let Value::Const(c) = x else { return };
            let c = match parts.consts.get(c).map(|k| &k.value) {
                Some(Const::Expr(ConstExpr::Cast {
                    op: CastOp::PtrToInt,
                    ops: [a],
                })) => *a,
                _ => c,
            };
            if let Some((f, _)) = addr_word(parts, stubs, cx, Value::Const(c)) {
                if parts.funcs.get(f).is_some_and(|f| f.body.is_none()) {
                    stubs_used.push(f);
                }
            }
        });
        for f in stubs_used {
            escapes.missing((body, parts, stubs), (u, f), m, held)?;
        }
    }
    if plans.is_empty() && consts.is_empty() && escapes.markers.is_empty() {
        return Ok(None);
    }
    let words: BTreeSet<InstId> = web.iter().chain(idweb.keys()).copied().collect();
    hold(m, held, words.len() * std::mem::size_of::<InstId>() * 2)?;
    Ok(Some(Analysis {
        plans,
        sites,
        calls,
        passes,
        words,
        escapes,
        passed,
        word,
        addrs,
        consts,
        param_ids,
    }))
}

/// The switch of a call of type `fn_ty` (returning `ret`) through a word that may hold what
/// `reach` says: its cases, or (`Err`) the refused declaration the call becomes when nothing can
/// answer it.
///
/// The cases are the functions of the call's type the word may hold. A word that may be any
/// function's (a table's entry, a pointer from memory) may hold each function a table can hold
/// (the pipeline's [`Candidate`]s) and each function of the call's type whose address is taken; one
/// made only of constant addresses holds just those. A function of another type reaches the
/// default: calling it through this type is undefined in Metal.
fn site(
    (parts, stubs): (&mut ModuleParts, &mut Stubs),
    cx: &Cx<'_>,
    (fn_ty, ret): (TypeId, TypeId),
    reach: &Reach,
    refusals: &mut BTreeMap<(Option<usize>, TypeId), FuncId>,
    m: &mut Meter,
) -> Result<Result<Site, FuncId>, Error> {
    let mut arms: Vec<(u32, FuncId)> = Vec::new();
    for (k, c) in cx.candidates.iter().enumerate() {
        m.tick(1)?;
        let named = matches!(c.def, Ok(g) if reach.funcs.contains(&g));
        if !reach.any && !named {
            continue;
        }
        let refusal = match &c.def {
            Ok(g) => {
                let gty = parts
                    .funcs
                    .get(*g)
                    .map(|f| f.ty)
                    .ok_or_else(|| invariant("a candidate out of range"))?;
                if gty == fn_ty {
                    arms.push((c.word, *g));
                    continue;
                }
                let types = (&parts.types, &parts.types);
                if isomorphism(types, (gty, fn_ty), |_| None, m)?.is_none() {
                    // Another type: a table entry holding it reaches the default (undefined in
                    // Metal).
                    continue;
                }
                // The call's type up to struct identity: it would need its values converted.
                link::not_implemented(&c.name, "type")
            }
            // Not imported: a surviving call that may call it (its type is the call's, or
            // unknown because its module did not decode) is refused with the reason.
            Err(u) => {
                if let Some((l, ty)) = u.ty {
                    let from = cx
                        .linked
                        .get(l)
                        .and_then(|l| l.code.as_ref().ok())
                        .ok_or_else(|| invariant("a candidate's module out of range"))?;
                    let types = (&from.module.parts().types, &parts.types);
                    if isomorphism(types, (ty, fn_ty), |_| None, m)?.is_none() {
                        continue;
                    }
                }
                u.error.clone()
            }
        };
        let key = (Some(k), fn_ty);
        let decl = match refusals.get(&key) {
            Some(&d) => d,
            None => {
                let d = refused(parts, stubs, (&c.name, fn_ty), refusal, m)?;
                refusals.insert(key, d);
                d
            }
        };
        arms.push((c.word, decl));
    }
    // The functions no table holds: every one of the call's type whose address is taken, or
    // those whose addresses flow into the word. An unresolved stub's arm calls it, which the
    // post-check refuses as a direct call to it.
    let own = cx.words.own(fn_ty);
    if reach.any {
        m.charge(std::mem::size_of_val(own))?;
        arms.extend_from_slice(own);
    }
    for &f in &reach.funcs {
        m.tick(1)?;
        let Some(w) = cx.words.word(f) else {
            continue;
        };
        if arms.iter().any(|&(aw, _)| aw == w) {
            continue;
        }
        let ty = parts
            .funcs
            .get(f)
            .map(|f| f.ty)
            .ok_or_else(|| invariant("an addressed function out of range"))?;
        if ty == fn_ty {
            m.charge(std::mem::size_of::<(u32, FuncId)>())?;
            arms.push((w, f));
        }
    }
    // A table's entry takes this site with no arms too: an entry holds a function handle, and a
    // handle exists only for a function the pipeline links, so where nothing of the call's type is
    // linked every entry's word is null and the switch is unreachable by construction. What runs
    // is the shader's own guards on the table (`is_null_visible_function_table`, `size()`,
    // `f == nullptr`), which is what Metal runs for the same program.
    if !arms.is_empty() || !reach.any || reach.table {
        let zero = match parts.types.get(ret) {
            Some(Type::Void) => None,
            _ => {
                let zero = Constant {
                    ty: ret,
                    value: Const::Null,
                };
                Some(parts.consts.intern(zero, m)?)
            }
        };
        return Ok(Ok(Site::new(arms, cx, zero)));
    }
    // A word that may be any function's with no table behind it, and nothing of its type to call:
    // a pointer from memory or one made of an integer, holding no function of this stage.
    let key = (None, fn_ty);
    let decl = match refusals.get(&key) {
        Some(&d) => d,
        None => {
            let e = Unsupported::not_implemented(Feature::DynamicCall).into();
            let d = refused(parts, stubs, (b"dynamic call", fn_ty), e, m)?;
            refusals.insert(key, d);
            d
        }
    };
    Ok(Err(decl))
}

/// The constants and types the rewrite uses.
struct Words {
    i32t: TypeId,
    i64t: TypeId,
    zero: ConstId,
    size_word: ConstId,
    first_entry: ConstId,
    undef: ConstId,
    poison: ConstId,
    /// The `i32` word numbers a table read by its id takes.
    size_word32: ConstId,
    first_entry32: ConstId,
    /// The `i64` resource ids of a null, `undef`, and `poison` table.
    zero64: ConstId,
    undef64: ConstId,
    poison64: ConstId,
}

impl Words {
    fn new(parts: &mut ModuleParts, m: &mut Meter) -> Result<Words, Error> {
        let i32t = parts.types.intern(Type::Int(32), m)?;
        let i64t = parts.types.intern(Type::Int(64), m)?;
        let mut c = |ty, value| parts.consts.intern(Constant { ty, value }, m);
        Ok(Words {
            i32t,
            i64t,
            zero: c(i32t, Const::Int(0))?,
            size_word: c(i64t, Const::Int(u64::from(SIZE_WORD)))?,
            first_entry: c(i64t, Const::Int(u64::from(FIRST_ENTRY_WORD)))?,
            undef: c(i32t, Const::Undef)?,
            poison: c(i32t, Const::Poison)?,
            size_word32: c(i32t, Const::Int(u64::from(SIZE_WORD)))?,
            first_entry32: c(i32t, Const::Int(u64::from(FIRST_ENTRY_WORD)))?,
            zero64: c(i64t, Const::Int(0))?,
            undef64: c(i64t, Const::Undef)?,
            poison64: c(i64t, Const::Poison)?,
        })
    }
}

struct Emit<'a> {
    body: &'a Body,
    a: &'a Analysis,
    words: Words,
    out: Blocks,
    /// The words and tables the instruction being emitted takes as arguments, each with the pointer
    /// made of it ([`Passed`]).
    given: Vec<(InstId, Value)>,
    /// Each entry parameter's table with its resource id: the address of its words.
    param_ids: Vec<(Value, Value)>,
    renamed: Renamed,
}

impl Emit<'_> {
    /// The output value of operand `v`.
    fn map(&self, v: Value) -> Result<Value, Error> {
        let mut v = v;
        for _ in 0..=self.body.insts.len() {
            match v {
                Value::Inst(i) => match self.a.plans.get(&i) {
                    Some(Plan::Forward(next)) => v = *next,
                    _ => return Ok(self.renamed.value(v)),
                },
                Value::Const(c) => {
                    return Ok(Value::Const(self.a.consts.get(&c).copied().unwrap_or(c)));
                }
                Value::Arg(_) => return Ok(v),
            }
        }
        Err(invariant("forwarded values form a cycle"))
    }

    /// The output value of operand `v` of an instruction that takes no word: a call's argument is
    /// the pointer made of the word, and any other word's operand (only an escape has one) is
    /// `poison` of the word's pointer type ([`Escapes`]).
    fn plain(&self, v: Value) -> Result<Value, Error> {
        let made = self.given.iter().find(|g| Value::Inst(g.0) == v);
        if let Some(&(_, pointer)) = made {
            return Ok(pointer);
        }
        match v {
            Value::Inst(i) if self.a.words.contains(&i) => {
                let ty = self
                    .body
                    .insts
                    .get(i)
                    .map(|w| w.ty)
                    .ok_or_else(|| invariant("a word out of range"))?;
                self.a
                    .escapes
                    .poison
                    .get(&ty)
                    .map(|&c| Value::Const(c))
                    .ok_or_else(|| invariant("a word used by no escape"))
            }
            other => self.map(other),
        }
    }

    /// The output word of function-pointer operand `v`: a word, or null, `undef`, `poison`, or a
    /// function's address (its word).
    fn word(&self, parts: &ModuleParts, v: Value) -> Result<Value, Error> {
        match v {
            Value::Const(c) => Ok(Value::Const(match parts.consts.get(c).map(|k| &k.value) {
                Some(Const::Null) => self.words.zero,
                Some(Const::Undef) => self.words.undef,
                Some(Const::Poison) => self.words.poison,
                Some(Const::FuncAddr(_)) => *self
                    .a
                    .addrs
                    .get(&c)
                    .ok_or_else(|| invariant("a function's address without its word"))?,
                _ => return Err(invariant("a function-pointer constant that is no word")),
            })),
            other => self.map(other),
        }
    }

    /// The output resource id of table operand `v`: an id-web value's, an `i64` an `inttoptr` made
    /// the table of, or the id of null (0), `undef`, or `poison`.
    fn id(&self, parts: &ModuleParts, v: Value) -> Result<Value, Error> {
        let v = self.map(v)?;
        let Value::Const(c) = v else {
            let param = self.param_ids.iter().find(|(table, _)| *table == v);
            return Ok(param.map_or(v, |&(_, id)| id));
        };
        let k = parts
            .consts
            .get(c)
            .ok_or_else(|| invariant("a constant out of range"))?;
        if parts.types.int_bits(k.ty) == Some(64) {
            return Ok(Value::Const(c));
        }
        Ok(Value::Const(match k.value {
            Const::Null => self.words.zero64,
            Const::Undef => self.words.undef64,
            Const::Poison => self.words.poison64,
            _ => return Err(invariant("a table constant that is no resource id")),
        }))
    }

    /// Word `k` of the table whose output resource id is `id` ([`FunctionTable::Word`]); of the
    /// null table's id, the zero each of its words is, which SCCP folds.
    fn table_word(&mut self, id: Value, k: Value, m: &mut Meter) -> Result<Value, Error> {
        if id == Value::Const(self.words.zero64) {
            let zero = Value::Const(self.words.zero);
            let kind = InstKind::bin(BinOp::Add, zero, zero);
            return self.out.push(self.words.i32t, kind, m);
        }
        let decl = self
            .a
            .word
            .ok_or_else(|| invariant("a table read by its id without its declaration"))?;
        let call = InstKind::call(
            Callee::Air {
                decl,
                op: AirIntrinsic::FunctionTable(FunctionTable::Word),
            },
            [id, k],
        );
        self.out.push(self.words.i32t, call, m)
    }

    /// `kind` with its operands mapped by `f`, and its block operands marked as old ones
    /// ([`UNBUILT`]), which [`emit`] replaces once every block is built.
    fn rewrite(
        &self,
        kind: &InstKind,
        f: &dyn Fn(&Self, Value) -> Result<Value, Error>,
    ) -> Result<InstKind, Error> {
        let mut kind = kind.clone();
        kind.try_map_values(|v| f(self, v))?;
        let old = |b: BlockId| BlockId::new(b.raw() | UNBUILT);
        kind.try_map_successors(|b| Ok::<_, Error>(old(b)))?;
        if let InstKind::Phi { incoming, .. } = &mut kind {
            for (_, p) in incoming.iter_mut() {
                *p = old(*p);
            }
        }
        Ok(kind)
    }
}

fn emit(
    body: &Body,
    parts: &mut ModuleParts,
    a: &Analysis,
    cx: &Cx<'_>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Body, Error> {
    // Per old block: its first output block and the one that holds its terminator.
    let mut ends = Vec::new();
    m.reserve_exact(&mut ends, body.blocks.len())?;
    *held = held.saturating_add(std::mem::size_of::<(BlockId, BlockId)>() * body.blocks.len());
    let words = Words::new(parts, m)?;
    let void = parts
        .types
        .lookup(&Type::Void)
        .ok_or_else(|| invariant("a body without a void type"))?;
    let align = Align::from_bytes(4);
    let parts: &ModuleParts = parts;
    let mut e = Emit {
        body,
        a,
        words,
        out: Blocks::default(),
        given: Vec::new(),
        param_ids: Vec::new(),
        renamed: Renamed::new(body, m, held)?,
    };
    let table_ty = |table: Value| -> Result<TypeId, Error> {
        match table {
            Value::Arg(a) => cx
                .params
                .get(a.index())
                .copied()
                .ok_or_else(|| invariant("a table parameter out of range")),
            _ => Err(invariant("a table that is not a parameter")),
        }
    };
    for (_, block) in body.blocks.iter() {
        m.tick(1)?;
        let first = e.out.open(block.name)?;
        if a.param_ids && ends.is_empty() {
            for t in cx.tables {
                let table = Value::Arg(ArgIdx::new(t.arg));
                let cast = InstKind::cast(CastOp::PtrToInt, table);
                let id = e.out.push(e.words.i64t, cast, m)?;
                e.param_ids.push((table, id));
            }
        }
        for i in block.inst_ids() {
            m.tick(1)?;
            let inst = body
                .insts
                .get(i)
                .ok_or_else(|| invariant("instruction out of range"))?;
            let load = |ptr: Value| InstKind::load(ptr, align);
            for &decl in a.escapes.markers.get(&i).into_iter().flatten() {
                let marker = InstKind::call(Callee::Direct(decl), []);
                e.out.push(void, marker, m)?;
            }
            e.given.clear();
            for p in a.passed.get(&i).into_iter().flatten() {
                let ty = body
                    .insts
                    .get(p.value)
                    .map(|w| w.ty)
                    .ok_or_else(|| invariant("a word out of range"))?;
                let v = Value::Inst(p.value);
                let cast = InstKind::cast(
                    CastOp::IntToPtr,
                    match p.table {
                        true => e.id(parts, v)?,
                        false => e.word(parts, v)?,
                    },
                );
                let pointer = e.out.push(ty, cast, m)?;
                e.given.push((p.value, pointer));
            }
            let value = match a.plans.get(&i).copied() {
                None => {
                    let kind = e.rewrite(&inst.kind, &|e, v| e.plain(v))?;
                    e.out.push(inst.ty, kind, m)?
                }
                Some(Plan::Forward(_)) => continue,
                Some(Plan::Retype) => {
                    let kind = e.rewrite(&inst.kind, &|e, v| match (&inst.kind, v) {
                        // A `select`'s condition is no word.
                        (InstKind::Select { c, .. }, v) if v == *c => e.map(v),
                        _ => e.word(parts, v),
                    })?;
                    e.out.push(e.words.i32t, kind, m)?
                }
                Some(Plan::Cmp) => {
                    let kind = e.rewrite(&inst.kind, &|e, v| e.word(parts, v))?;
                    e.out.push(inst.ty, kind, m)?
                }
                Some(Plan::Word(op)) => {
                    let InstKind::Cast { v, .. } = inst.kind else {
                        return Err(invariant("a pointer word that is no cast"));
                    };
                    let v = e.map(v)?;
                    e.out.push(inst.ty, InstKind::cast(op, v), m)?
                }
                Some(Plan::Size(TableRef::Id(table))) => {
                    let id = e.id(parts, table)?;
                    e.table_word(id, Value::Const(e.words.size_word32), m)?
                }
                Some(Plan::IsNull(TableRef::Id(table))) => {
                    let id = e.id(parts, table)?;
                    let w = e.table_word(id, Value::Const(e.words.zero), m)?;
                    let cmp = InstKind::icmp(IntPredicate::Eq, w, Value::Const(e.words.zero));
                    e.out.push(inst.ty, cmp, m)?
                }
                Some(Plan::Lookup {
                    table: TableRef::Id(table),
                    index,
                }) => {
                    let id = e.id(parts, table)?;
                    let k = InstKind::bin(
                        BinOp::Add,
                        e.map(index)?,
                        Value::Const(e.words.first_entry32),
                    );
                    let k = e.out.push(e.words.i32t, k, m)?;
                    e.table_word(id, k, m)?
                }
                Some(Plan::IdLoad) => {
                    let InstKind::Load { ptr, align, .. } = inst.kind else {
                        return Err(invariant("a table load that is no load"));
                    };
                    let kind = InstKind::load(e.plain(ptr)?, align);
                    e.out.push(e.words.i64t, kind, m)?
                }
                Some(Plan::IdRetype) => {
                    let kind = e.rewrite(&inst.kind, &|e, v| match (&inst.kind, v) {
                        // A `select`'s condition is no id.
                        (InstKind::Select { c, .. }, v) if v == *c => e.map(v),
                        _ => e.id(parts, v),
                    })?;
                    e.out.push(e.words.i64t, kind, m)?
                }
                Some(Plan::WordLoad) => {
                    let InstKind::Load { ptr, align, .. } = inst.kind else {
                        return Err(invariant("a function pointer's load that is no load"));
                    };
                    let kind = InstKind::load(e.plain(ptr)?, align);
                    let wide = e.out.push(e.words.i64t, kind, m)?;
                    let cast = InstKind::cast(CastOp::Trunc, wide);
                    e.out.push(e.words.i32t, cast, m)?
                }
                Some(Plan::Param(word)) => {
                    let ty = match is_fn_ptr(parts, inst.ty) {
                        true => e.words.i32t,
                        false => e.words.i64t,
                    };
                    let kind = InstKind::call(Callee::Direct(word), []);
                    e.out.push(ty, kind, m)?
                }
                Some(Plan::FromInt(op)) => {
                    let InstKind::Cast { v, .. } = inst.kind else {
                        return Err(invariant("an integer's pointer that is no cast"));
                    };
                    let v = e.map(v)?;
                    e.out.push(e.words.i32t, InstKind::cast(op, v), m)?
                }
                Some(Plan::WordStore) => {
                    let InstKind::Store {
                        val,
                        ptr,
                        align,
                        volatile,
                        atomic,
                    } = inst.kind
                    else {
                        return Err(invariant("a function pointer's store that is no store"));
                    };
                    let cast = InstKind::cast(CastOp::ZExt, e.word(parts, val)?);
                    let wide = e.out.push(e.words.i64t, cast, m)?;
                    let kind = InstKind::Store {
                        val: wide,
                        ptr: e.plain(ptr)?,
                        align,
                        volatile,
                        atomic,
                    };
                    e.out.push(inst.ty, kind, m)?
                }
                Some(Plan::IdStore) => {
                    let InstKind::Store {
                        val,
                        ptr,
                        align,
                        volatile,
                        atomic,
                    } = inst.kind
                    else {
                        return Err(invariant("a table store that is no store"));
                    };
                    let kind = InstKind::Store {
                        val: e.id(parts, val)?,
                        ptr: e.plain(ptr)?,
                        align,
                        volatile,
                        atomic,
                    };
                    e.out.push(inst.ty, kind, m)?
                }
                Some(Plan::Size(TableRef::Param(table))) => {
                    let ptr = table_ty(table)?;
                    let gep = InstKind::Gep {
                        src_ty: e.words.i32t,
                        base: e.map(table)?,
                        indices: Box::new([Value::Const(e.words.size_word)]),
                        inbounds: true,
                    };
                    let at = e.out.push(ptr, gep, m)?;
                    e.out.push(inst.ty, load(at), m)?
                }
                Some(Plan::IsNull(TableRef::Param(table))) => {
                    let w = e.out.push(e.words.i32t, load(e.map(table)?), m)?;
                    let cmp = InstKind::icmp(IntPredicate::Eq, w, Value::Const(e.words.zero));
                    e.out.push(inst.ty, cmp, m)?
                }
                Some(Plan::Lookup {
                    table: TableRef::Param(table),
                    index,
                }) => {
                    let ptr = table_ty(table)?;
                    let wide = InstKind::cast(CastOp::ZExt, e.map(index)?);
                    let wide = e.out.push(e.words.i64t, wide, m)?;
                    let word = InstKind::bin(BinOp::Add, wide, Value::Const(e.words.first_entry));
                    let word = e.out.push(e.words.i64t, word, m)?;
                    let gep = InstKind::Gep {
                        src_ty: e.words.i32t,
                        base: e.map(table)?,
                        indices: Box::new([word]),
                        inbounds: true,
                    };
                    let at = e.out.push(ptr, gep, m)?;
                    e.out.push(e.words.i32t, load(at), m)?
                }
                Some(Plan::Direct(f)) => {
                    let InstKind::Call(call) = &inst.kind else {
                        return Err(invariant("a devirtualized call that is no call"));
                    };
                    let mut call = call.clone();
                    call.callee = Callee::Direct(f);
                    let kind = e.rewrite(&InstKind::Call(call), &|e, v| e.plain(v))?;
                    e.out.push(inst.ty, kind, m)?
                }
                Some(Plan::Unfolded(decl)) => {
                    let InstKind::Call(call) = &inst.kind else {
                        return Err(invariant("a settled call that is no call"));
                    };
                    let Callee::Indirect { callee, .. } = call.callee else {
                        return Err(invariant("a settled call that is not indirect"));
                    };
                    let kind = InstKind::call(Callee::Direct(decl), [e.map(callee)?]);
                    e.out.push(inst.ty, kind, m)?
                }
                Some(Plan::Site(s)) => {
                    let InstKind::Call(call) = &inst.kind else {
                        return Err(invariant("a table call that is no call"));
                    };
                    let Callee::Indirect { callee, .. } = call.callee else {
                        return Err(invariant("a table call that is not indirect"));
                    };
                    let site = a
                        .sites
                        .get(s)
                        .ok_or_else(|| invariant("a site out of range"))?;
                    let n = u32::try_from(site.arms.len()).map_err(|_| invariant("cases"))?;
                    let arm0 = e.out.current()?.raw() + 1;
                    let default = BlockId::new(arm0 + n);
                    let cont = BlockId::new(arm0 + n + 1);
                    let to = |arm: usize| {
                        u32::try_from(arm)
                            .map(|a| BlockId::new(arm0 + a))
                            .map_err(|_| invariant("cases"))
                    };
                    let cases: Box<[(u64, BlockId)]> = site
                        .cases
                        .iter()
                        .map(|&(w, arm)| Ok((u64::from(w), to(arm)?)))
                        .collect::<Result<_, Error>>()?;
                    let word = e.map(callee)?;
                    let switch = InstKind::Switch {
                        v: word,
                        default,
                        cases,
                        hints: None,
                    };
                    e.out.push(void, switch, m)?;
                    e.out.close(m)?;
                    let returns = inst.ty != void;
                    // The join's PHI, when the call returns: its incoming list is its operand
                    // list, charged once, by `push_inst` as the PHI is pushed. A `void` call has
                    // none.
                    let mut incoming =
                        Vec::with_capacity(if returns { site.arms.len() + 1 } else { 0 });
                    for (a, arm) in site.arms.iter().zip(arm0..) {
                        e.out.open(None)?;
                        let mut direct: Box<Call> = call.clone();
                        direct.callee = Callee::Direct(a.callee);
                        let mut kind = e.rewrite(&InstKind::Call(direct), &|e, v| e.plain(v))?;
                        // A group's marker takes the word before the call's arguments.
                        if let (true, InstKind::Call(c)) = (a.grouped, &mut kind) {
                            let mut args = Vec::with_capacity(c.args.len() + 1);
                            args.push(word);
                            args.extend(c.args.iter().copied());
                            c.args = args.into_boxed_slice();
                        }
                        let r = e.out.push(inst.ty, kind, m)?;
                        e.out.push(
                            void,
                            InstKind::Br {
                                dest: cont,
                                hints: None,
                            },
                            m,
                        )?;
                        e.out.close(m)?;
                        if returns {
                            incoming.push((r, BlockId::new(arm)));
                        }
                    }
                    e.out.open(None)?;
                    e.out.push(
                        void,
                        InstKind::Br {
                            dest: cont,
                            hints: None,
                        },
                        m,
                    )?;
                    e.out.close(m)?;
                    e.out.open(None)?;
                    if !returns {
                        continue;
                    }
                    // The default calls nothing: its result is zero.
                    let zero = site
                        .zero
                        .ok_or_else(|| invariant("a call without a zero"))?;
                    incoming.push((Value::Const(zero), default));
                    let phi = InstKind::Phi {
                        incoming: incoming.into_boxed_slice(),
                        fmf: FastMath::NONE,
                    };
                    e.out.push(inst.ty, phi, m)?
                }
            };
            e.renamed.set(i, value);
        }
        ends.push((first, e.out.close(m)?));
    }
    let end = |b: BlockId| match b.raw() & UNBUILT {
        0 => Ok((b, b)),
        _ => (ends.get(BlockId::new(b.raw() ^ UNBUILT).index()).copied())
            .ok_or_else(|| invariant("block out of range")),
    };
    let blocks = |kind: &mut InstKind| {
        kind.try_map_successors(|b| end(b).map(|(first, _)| first))?;
        if let InstKind::Phi { incoming, .. } = kind {
            for (_, p) in incoming.iter_mut() {
                *p = end(*p)?.1;
            }
        }
        Ok(())
    };
    e.renamed.fill(&mut e.out.body, blocks, m)?;
    Ok(e.out.body)
}
