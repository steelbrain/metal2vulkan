//! Static-initializer evaluation.
//!
//! Metal runs a module's `air.static_init` functions once per pipeline, before any entry, so
//! their results are pipeline constants: predicate globals that gate arguments, integer globals
//! that `air.location_index` names, and copies of function constants into internal globals. This
//! pass interprets them over constants and folds their stores into the stored globals'
//! initializers, which then become constant. It runs after function-constant binding: a bound
//! constant's global already holds its value. Initializers run in `llvm.global_ctors` order; a
//! module linked from several translation units, each with its own initializer, may carry no
//! list. Its order is then unstated, so its initializers are accepted only when they commute: no
//! global one writes is touched by another.
//!
//! The interpreter executes, it does not analyze: each function runs from its entry block along
//! the one path the constants decide, loops included ([`STEP_LIMIT`]), a callee runs in a new frame,
//! and every value is a constant, a pointer (`object + byte offset`, the object a global or what an
//! `alloca` made), or **undefined from an unsupplied function constant** (the SCCP lattice's `Fc`).
//! What it evaluates:
//!
//! - integer arithmetic, comparisons and casts ([`Folder`]), of scalars and of each lane of a
//!   vector ([`Folder::lanewise`]), of which an `undef` lane is zero, and a `bitcast` between vectors
//!   of other lane counts, whose bytes are the same;
//! - `fadd`, `fsub`, `fmul`, `fdiv` and `fneg`, of scalars and of each lane of a vector, as IEEE 754
//!   answers them, an infinity, a NaN and a subnormal included ([`Folder::static_float_binop`]), as
//!   Metal does in safe maths (an Apple M3 Max under macOS 27.0.1, `static_init_float_division.m`),
//!   `fcmp`, and `fptrunc` and `fpext`, rounded to nearest even;
//! - `air.convert`, of a scalar or each lane of a vector: of an integer or `bool` to another integer
//!   (as C++ converts it), to `bool` (`x != 0`) or to a float (rounded to nearest even, as `sitofp`
//!   and `uitofp` are), unless it names `.sat` or a rounding to a float other than `rte` (a compute
//!   pipeline of OpenCL mode honors those), and of a float to an integer
//!   ([`Folder::float_to_int`]);
//! - `select`, of vectors lane by lane too, element and member access, shuffles, GEPs with constant
//!   indices, `alloca` of one object, non-volatile loads and stores, `llvm.memcpy`, `llvm.memmove`
//!   and `llvm.memset` of a constant length; what Metal's compiler makes of plain integer arithmetic,
//!   of scalars and of each lane of a vector: `llvm.{s,u}{max,min}`, `llvm.{s,u}{add,sub}.sat`,
//!   `llvm.fshl`, `llvm.fshr`, `llvm.abs`, `llvm.ctpop` and the byte and bit reversals; and the two
//!   function-constant intrinsics (`air.normalize_function_constant_predicate` maps an undefined
//!   operand to 0).
//!
//! Any other arithmetic (`frem`, a maths function, a conversion with a suffix) has an **opaque**
//! result, which taints what it flows into like an undefined value and leaves the globals it reaches
//! unknown. So have a load, as one value, of several leaves of a global that an initializer wrote one
//! of, and an access, in a block that ran before, of an `alloca`'s object other than a single scalar
//! (one that is, code compiled without optimization keeps a loop's count in, and it is followed). A
//! store of one value over several leaves of a global and a copy or a fill of a global's bytes leave
//! those bytes unknown, and a store into such an object in a block that ran before leaves it so. An
//! initializer the interpreter cannot follow (one that runs past [`STEP_LIMIT`], recursion, a branch
//! on an opaque value, an access of bytes no leaf holds) leaves unknown every global it stores to,
//! where its instructions state which ones those are ([`Code::stored`]). An entry that reads an
//! unknown global is refused (`Unsupported{StaticInitializer}`), and the others are as they were.
//! Metal draws the line there too: it makes no pipeline of a function that reads a program-scope
//! constant its compiler leaves a constructor for (a call of a maths function, a struct copied whole,
//! a table a loop fills, a read across members), and makes the library's others (the conformance case
//! `constants-metal-makes-no-function-with`). An initializer that does anything else (a store outside
//! the constant address space and its own memory, a call to a declaration) refuses the module.
//!
//! A branch on an unsupplied constant takes its false way, a `select` on one is its false arm, and an
//! `and` with zero, an `or` with all ones and a `mul` by zero are that constant whatever the other
//! operand holds, as SCCP's are, and a branch on `undef` is `UndefCondition`. An integer division or
//! remainder by zero, or of the least number by -1, whose value MSL leaves unspecified, is undefined
//! the same way ([`Undefined::Ir`]), naming no constant, each lane of a vector by itself. Metal makes the pipeline and drops its kernel's stores of
//! the quotient and of a value computed from it, and every store of a kernel whose loop a quotient
//! computed from it bounds (an Apple M3 Max under macOS 27.0.1, `static_init_division.m`).
//!
//! Memory is modeled per object as its **leaves** (scalars, pointers, and vectors at byte offsets,
//! flattened from its type), a global's materialized from its initializer when a function first
//! touches it, and an `alloca`'s opaque until they are stored to. An access must name exactly one leaf of its type, or
//! exactly the leaves of an aggregate type, or read or write bytes of known value: a load or
//! store of an integer, a float, or a vector of either whose lanes fill whole bytes, every byte
//! of which lies in such a leaf holding a constant (a wide load over a table's fields, a narrow
//! one inside a field, or a copy of a `float`, `half` or `short2` through an integer of its size),
//! in the module's little-endian byte order. A global every leaf of which an unsupplied constant
//! leaves undefined gets an `undef` initializer and is reported as **derived** from that constant
//! (the lowest index), so that SCCP taints every read of it. One that also holds a leaf with a value
//! keeps it: its undefined leaves are zero, and it is reported derived **in part**, so that SCCP
//! reads it as any constant global and names the constant. So is a value: an `insertelement`,
//! `insertvalue` or `shufflevector` of an undefined operand and of constants, or a load of several
//! leaves, is undefined only in the lanes or members the undefined one fills, and reads zero there
//! ([`SVal::Part`]), as is a quotient in the lanes that zero divides.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::budget::Meter;
use crate::error::{CanonError, DiagName, InputError, InputErrorKind, Location};
use crate::error::{Error, Feature, Unsupported};
use crate::intrinsics::{
    AirIntrinsic, Convert, FunctionConstant, LlvmIntOp, LlvmIntrinsic, NumKind, Rounding,
};
use crate::ir::gep;
use crate::ir::inst::switch_dest;
use crate::ir::layout::Endian;
use crate::ir::ConstId;
use crate::ir::{AddrSpace, Arena, BinOp, BlockId, Body, Callee, CastOp, Const, ConstExpr};
use crate::ir::{Constant, FuncId, Function, Global, GlobalId, Idx, InstId, InstKind};
use crate::ir::{Linkage, ModuleParts, Section, Type, TypeId, TypeLayouts, TypeTable, Value};

use super::fold::{Folder, Parts};
use super::rewrite::invariant;
use super::sccp::{FcState, Undefined};
use super::stored::Code;

/// The most leaves one global may flatten into. A larger global touched by a static initializer
/// is refused as not evaluable (a precision limit, never a semantic one); the ledger bounds the
/// total.
const LEAF_LIMIT: u64 = 1 << 16;

/// The most instructions one module's initializers run here, loops included. An initializer that
/// runs past them is one the interpreter cannot follow.
const STEP_LIMIT: u32 = 1 << 18;

/// Globals whose value is now undefined, whole or in part, each as SCCP sees it: with what leaves it
/// so, an unsupplied function constant (the lowest index) or an operation the IR leaves undefined.
type Derived = Vec<(GlobalId, FcState)>;

/// The new initializer of each written global.
type Inits = Vec<(GlobalId, ConstId)>;

/// What an address the initializers use points into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Object {
    Global(GlobalId),
    /// What an `alloca` made, by the order they ran in.
    Local(u32),
}

/// An interpreted value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SVal {
    C(ConstId),
    /// Undefined: computed from the unsupplied constant with this index, or by an operation the
    /// IR leaves undefined.
    Fc(Undefined),
    /// A constant computed where a lane, member or byte undefined by this was read as zero.
    Part(ConstId, Undefined),
    /// The address `object + offset` (bytes).
    Ptr(Object, u64),
    /// Not evaluated: computed by arithmetic the interpreter does not evaluate, or stored by an
    /// initializer it cannot follow.
    Opaque,
}

impl SVal {
    /// The value as an operation reads it: a constant's undefined parts zero.
    fn read(self) -> SVal {
        match self {
            SVal::Part(c, _) => SVal::C(c),
            v => v,
        }
    }

    /// This value, computed from one undefined by `by` where there is such.
    fn undefined_by(self, by: Option<Undefined>) -> SVal {
        match (self, by) {
            (SVal::C(c), Some(by)) => SVal::Part(c, by),
            (SVal::Part(c, i), Some(by)) => SVal::Part(c, i.min(by)),
            (SVal::Fc(i), Some(by)) => SVal::Fc(i.min(by)),
            (v, _) => v,
        }
    }

    /// What leaves this constant undefined in part.
    fn part(self) -> Option<Undefined> {
        match self {
            SVal::Part(_, by) => Some(by),
            _ => None,
        }
    }
}

/// The leaves of one value or global, read together ([`Eval::together`]).
enum Together {
    /// Undefined whole, or opaque.
    One(SVal),
    /// Each leaf, an undefined one its type's zero, with what left such a leaf undefined.
    Each(Vec<SVal>, Option<Undefined>),
}

/// The outcome of evaluating the static initializers.
pub(super) struct Evaluated {
    /// Globals whose value is now undefined, whole or in part.
    derived: Derived,
    /// Globals holding an opaque value, in ascending order. Their initializers are left as they
    /// were, which is not what they hold: a reader of one is refused ([`Self::known`]).
    pub opaque: Vec<GlobalId>,
}

impl Evaluated {
    /// Add each global whose value is now undefined to `fcs`, whose ledger bytes it charges: SCCP
    /// taints it as the constant that leaves it so, or names that constant where it reads it.
    pub(super) fn derive(
        &mut self,
        fcs: &mut HashMap<GlobalId, FcState>,
        m: &mut Meter,
    ) -> Result<(), Error> {
        for (g, state) in self.derived.drain(..) {
            m.charge(std::mem::size_of::<(GlobalId, FcState)>() * 2)?;
            fcs.insert(g, state);
        }
        Ok(())
    }

    /// Refuse what reaches a global whose value is not known.
    pub(super) fn known(&self, reached: impl Fn(GlobalId) -> bool) -> Result<(), Error> {
        match self.opaque.iter().any(|&g| reached(g)) {
            true => Err(not_evaluable(Location::module())),
            false => Ok(()),
        }
    }
}

/// Whether conversion `c` of an integer names a suffix that a compute pipeline of OpenCL mode
/// honors and no other pipeline does: `.sat`, or a rounding to a float other than to nearest
/// even. Its answer depends on the pipeline, so it is not evaluated here.
fn honored_in_opencl_mode(c: &Convert) -> bool {
    let directed = matches!(
        c.rounding,
        Some(Rounding::Zero | Rounding::Up | Rounding::Down)
    );
    c.saturate || (c.dst_kind == NumKind::Float && directed)
}

/// A static initializer no evaluation gives constant bytes.
pub(super) fn not_evaluable(at: Location) -> Error {
    Unsupported::not_implemented(Feature::StaticInitializer)
        .at(at)
        .into()
}

/// Whether `e` says that an initializer cannot be followed, and not that the module is broken.
fn unfollowed(e: &Error) -> bool {
    matches!(e, Error::Unsupported(u)
        if matches!(u.feature, Feature::StaticInitializer | Feature::Recursion))
}

/// Evaluate the static initializers of `parts` and fold their stores into initializers. `fcs`
/// states every declared function constant. Returns the globals derived from an unsupplied
/// constant, and those left opaque.
pub(super) fn evaluate(
    parts: &mut ModuleParts,
    fcs: &HashMap<GlobalId, FcState>,
    m: &mut Meter,
) -> Result<Evaluated, Error> {
    let (order, listed) = initializers(parts)?;
    if order.is_empty() {
        return Ok(Evaluated {
            derived: Vec::new(),
            opaque: Vec::new(),
        });
    }
    let index = parts.types.intern(Type::Int(32), m)?;
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let charged = parts.types.len() * std::mem::size_of::<Option<crate::ir::Layout>>();
    let mut ev = Eval {
        types: &parts.types,
        layouts: &layouts,
        folder: Folder::new((&parts.types, &parts.data_layout), &mut parts.consts),
        globals: &parts.globals,
        funcs: &parts.funcs,
        symbols: &parts.symbols,
        fcs,
        little: parts.data_layout.endian == Endian::Little,
        mem: BTreeMap::new(),
        locals: 0,
        steps: 0,
        index,
        current: 0,
        part: None,
        again: false,
        held: charged,
    };
    let result = order
        .iter()
        .enumerate()
        .try_for_each(|(i, &f)| {
            ev.current = i;
            match ev.run(f, m) {
                Err(e) if unfollowed(&e) => ev.unfollowed((f, listed), e, m),
                ran => ran,
            }
        })
        .and_then(|()| {
            if listed || ev.commute() {
                ev.fold(m)
            } else {
                Err(not_evaluable(Location::module()))
            }
        });
    let held = ev.held;
    m.release(held);
    let (inits, evaluated) = result?;
    for (g, init) in inits {
        let global = parts
            .globals
            .get_mut(g)
            .ok_or_else(|| invariant("global out of range"))?;
        global.init = Some(init);
        global.constant = true;
        global.externally_initialized = false;
    }
    Ok(evaluated)
}

/// The static initializers in the order Metal runs them, and whether that order is stated:
/// `llvm.global_ctors` order (ascending priority, stable), which must list `air.static_init`
/// functions, each once. One it does not list runs where a listed one calls it: without
/// optimization Apple's compiler writes a function for each constant and lists one that calls them
/// all. One that nothing listed reaches has no stated run, and refuses the module. A lone
/// initializer needs no list. Several initializers without a
/// list come in definition order, unstated: evaluation then accepts them only when no order could
/// change what they compute ([`Eval::commute`]).
fn initializers(parts: &ModuleParts) -> Result<(Vec<FuncId>, bool), Error> {
    let section: Vec<FuncId> = parts
        .funcs
        .iter()
        .filter(|(_, f)| f.section == Some(Section::StaticInit) && f.body.is_some())
        .map(|(id, _)| id)
        .collect();
    if section.is_empty() {
        return Ok((section, true));
    }
    let ctors = parts.globals.values().find(|g| {
        g.linkage == Linkage::Appending
            && parts.symbols.get(g.name) == Some(b"llvm.global_ctors".as_slice())
    });
    let Some(ctors) = ctors else {
        let lone = section.len() == 1;
        return Ok((section, lone));
    };
    let value = |c: ConstId| parts.consts.get(c).map(|k| &k.value);
    let Some(Const::Aggregate(entries)) = ctors.init.and_then(value) else {
        return Err(not_evaluable(Location::module()));
    };
    let mut listed = Vec::with_capacity(entries.len());
    for &e in entries.iter() {
        let Some(Const::Aggregate(fields)) = value(e) else {
            return Err(not_evaluable(Location::module()));
        };
        let (Some(&prio), Some(&func)) = (fields.first(), fields.get(1)) else {
            return Err(not_evaluable(Location::module()));
        };
        let prio = match value(prio) {
            Some(Const::Int(p)) => *p,
            _ => return Err(not_evaluable(Location::module())),
        };
        let mut func = func;
        let f = loop {
            match value(func) {
                Some(Const::FuncAddr(f)) => break *f,
                Some(Const::Expr(ConstExpr::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    ops: [v],
                })) => func = *v,
                _ => return Err(not_evaluable(Location::module())),
            }
        };
        listed.push((prio, f));
    }
    listed.sort_by_key(|&(p, _)| p);
    let mut order: Vec<FuncId> = listed.into_iter().map(|(_, f)| f).collect();
    let mut sorted = order.clone();
    sorted.sort();
    sorted.dedup();
    if sorted.len() != order.len() || !sorted.iter().all(|f| section.contains(f)) {
        return Err(not_evaluable(Location::module()));
    }
    if sorted != section {
        // Every function the listed ones reach, by direct calls.
        let mut next = sorted;
        let mut reached: HashSet<FuncId> = next.iter().copied().collect();
        while let Some(f) = next.pop() {
            let body = parts.funcs.get(f).and_then(|f| f.body.as_ref());
            for inst in body.iter().flat_map(|body| body.insts.values()) {
                if let InstKind::Call(call) = &inst.kind {
                    if let Callee::Direct(callee) = call.callee {
                        if reached.insert(callee) {
                            next.push(callee);
                        }
                    }
                }
            }
        }
        if !section.iter().all(|f| reached.contains(f)) {
            return Err(not_evaluable(Location::module()));
        }
    }
    order.shrink_to_fit();
    Ok((order, true))
}

/// One global's leaves: offset to (leaf type, value).
type Cells = BTreeMap<u64, (TypeId, SVal)>;

/// An object the initializers touched.
struct Touched {
    cells: Cells,
    /// The bytes initializers stored to it: from the first to past the last, none where equal.
    written: (u64, u64),
    /// The run-order index of the first initializer that touched it.
    first: usize,
    /// Whether an initializer other than `first` touched it too.
    shared: bool,
}

struct Eval<'a> {
    types: &'a TypeTable,
    layouts: &'a TypeLayouts,
    folder: Folder<'a>,
    globals: &'a Arena<GlobalId, Global>,
    funcs: &'a Arena<FuncId, Function>,
    symbols: &'a crate::ir::Symbols,
    fcs: &'a HashMap<GlobalId, FcState>,
    /// Whether the module's data layout is little-endian (`e`), the byte order an access of
    /// another type than its leaves reads and writes them in (`read_bytes`, `write_bytes`).
    little: bool,
    /// Every object the initializers touched (read or written).
    mem: BTreeMap<Object, Touched>,
    /// How many `alloca`s ran.
    locals: u32,
    /// How many instructions ran, at most [`STEP_LIMIT`].
    steps: u32,
    /// The type of an address's indices, `i32`.
    index: TypeId,
    /// The run-order index of the initializer running.
    current: usize,
    /// What leaves an operand of the running instruction undefined in part.
    part: Option<Undefined>,
    /// Whether the running instruction's block ran before in its frame.
    again: bool,
    /// Ledger bytes to return when evaluation ends.
    held: usize,
}

/// What executing one instruction did.
enum Step {
    /// Defined the instruction's value (`None` for a store) and moves to the next instruction.
    Next(Option<SVal>),
    /// Moved to another block.
    Jumped,
    /// Calls a defined function with these arguments.
    Call(FuncId, Vec<SVal>, Location),
    /// Returns from the frame.
    Return(Option<SVal>),
}

fn frame_bytes(fr: &Frame<'_>) -> usize {
    fr.vals.len() * std::mem::size_of::<Option<SVal>>() + fr.visited.len()
}

/// One activation of an interpreted function.
struct Frame<'b> {
    func: FuncId,
    body: &'b Body,
    args: Vec<SVal>,
    vals: Vec<Option<SVal>>,
    /// The blocks run, and whether the one running ran before.
    visited: Vec<bool>,
    again: bool,
    block: BlockId,
    /// The next instruction to execute.
    at: InstId,
    /// The call in the caller that receives this frame's return value.
    ret_to: Option<InstId>,
}

impl<'a> Eval<'a> {
    fn charge(&mut self, m: &mut Meter, bytes: usize) -> Result<(), Error> {
        m.charge(bytes)?;
        self.held = self.held.saturating_add(bytes);
        Ok(())
    }

    /// The value of a pure operation the interpreter does not evaluate: undefined where an operand
    /// is in part, whose zero another reading of it need not be.
    fn unevaluated(&self) -> SVal {
        self.part.map_or(SVal::Opaque, SVal::Fc)
    }

    /// Leave every global that initializer `f` stores to opaque, whose run ended in `refusal`: one
    /// of `listed`'s order, so what ran before it stands and what runs after it reads them so.
    /// `refusal` again where `f` does more than store to them, or stores nothing.
    fn unfollowed(
        &mut self,
        (f, listed): (FuncId, bool),
        refusal: Error,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let stored = match listed {
            true => self.code().stored(f, m)?.filter(|s| !s.is_empty()),
            false => None,
        };
        let Some(stored) = stored else {
            return Err(refusal);
        };
        for g in stored {
            let space = self.globals.get(g).map(|g| g.space);
            if space != Some(AddrSpace::Constant) || self.fcs.get(&g).is_some_and(|s| s.decl) {
                return Err(refusal);
            }
            let g = Object::Global(g);
            self.cells(g, &Location::module(), m)?;
            if let Some(touched) = self.mem.get_mut(&g) {
                touched.written = (0, u64::MAX);
                (touched.cells.values_mut()).for_each(|cell| cell.1 = SVal::Opaque);
            }
        }
        Ok(())
    }

    /// The module's functions, as [`Code`] reads them.
    fn code(&self) -> Code<'_> {
        Code {
            types: self.types,
            consts: &*self.folder.consts,
            funcs: self.funcs,
        }
    }

    fn name(&self, f: FuncId) -> DiagName {
        let bytes = self
            .funcs
            .get(f)
            .and_then(|f| self.symbols.get(f.name))
            .unwrap_or(b"?");
        DiagName::new(String::from_utf8_lossy(bytes))
    }

    fn frame<'b>(
        &mut self,
        func: FuncId,
        args: Vec<SVal>,
        ret_to: Option<InstId>,
        m: &mut Meter,
    ) -> Result<Frame<'b>, Error>
    where
        'a: 'b,
    {
        let f = self
            .funcs
            .get(func)
            .ok_or_else(|| invariant("function out of range"))?;
        let Some(body) = f.body.as_ref() else {
            return Err(not_evaluable(Location::function(
                self.name(func),
                None,
                None,
            )));
        };
        let n = body.insts.len();
        let bytes = n * std::mem::size_of::<Option<SVal>>() + body.blocks.len();
        self.charge(m, bytes)?;
        let start = body
            .blocks
            .get(BlockId::new(0))
            .ok_or_else(|| invariant("a body without blocks"))?
            .start;
        Ok(Frame {
            func,
            body,
            args,
            vals: vec![None; n],
            visited: vec![false; body.blocks.len()],
            again: false,
            block: BlockId::new(0),
            at: start,
            ret_to,
        })
    }

    /// Run the static initializer `f` to completion.
    fn run(&mut self, f: FuncId, m: &mut Meter) -> Result<(), Error> {
        let first = self.frame(f, Vec::new(), None, m)?;
        let mut stack = vec![first];
        loop {
            m.tick(1)?;
            let Some(top) = stack.last_mut() else {
                return Ok(());
            };
            self.steps += 1;
            if self.steps > STEP_LIMIT {
                return Err(not_evaluable(Location::module()));
            }
            match self.step(top, m)? {
                Step::Next(v) => {
                    if let Some(slot) = top.vals.get_mut(top.at.index()) {
                        *slot = v;
                    }
                    top.at = InstId::new(top.at.raw() + 1);
                }
                Step::Jumped => {}
                Step::Call(g, args, at) => {
                    let call = top.at;
                    if stack.iter().any(|fr| fr.func == g) {
                        return Err(Unsupported::not_implemented(Feature::Recursion)
                            .at(at)
                            .into());
                    }
                    let callee = self.frame(g, args, Some(call), m)?;
                    stack.push(callee);
                }
                Step::Return(r) => {
                    let ret_to = top.ret_to;
                    if let Some(done) = stack.pop() {
                        let bytes = frame_bytes(&done);
                        m.release(bytes);
                        self.held = self.held.saturating_sub(bytes);
                    }
                    if let (Some(caller), Some(call)) = (stack.last_mut(), ret_to) {
                        if let Some(slot) = caller.vals.get_mut(call.index()) {
                            *slot = r;
                        }
                        caller.at = InstId::new(call.raw() + 1);
                    }
                }
            }
        }
    }

    /// Execute the instruction `fr` is at.
    fn step(&mut self, fr: &mut Frame<'_>, m: &mut Meter) -> Result<Step, Error> {
        let (func, i, body) = (fr.func, fr.at, fr.body);
        let at = Location::function(self.name(func), Some(fr.block.raw()), Some(i.raw()));
        let inst = body
            .insts
            .get(i)
            .ok_or_else(|| invariant("instruction out of range"))?;
        let ty = inst.ty;
        let (args, vals) = (&fr.args, &fr.vals);
        let raw = |v: Value| operand(args, vals, v);
        let val = |v: Value| raw(v).map(SVal::read);
        // A `select` is one operand as it is; every other result is computed from all.
        (self.part, self.again) = (None, fr.again);
        if !matches!(inst.kind, InstKind::Select { .. }) {
            inst.kind.for_each_value(|v| {
                let by = raw(v).ok().and_then(SVal::part);
                self.part = by.into_iter().chain(self.part).min();
            });
        }
        let v = match &inst.kind {
            InstKind::Br { dest, .. } => return self.jump(fr, *dest, &at),
            InstKind::CondBr { c, t, f, .. } => {
                let dest = match self.decide(val(*c)?, &at)? {
                    0 => *f,
                    _ => *t,
                };
                return self.jump(fr, dest, &at);
            }
            InstKind::Switch {
                v, default, cases, ..
            } => {
                let x = self.decide(val(*v)?, &at)?;
                let dest = switch_dest(*default, cases, x);
                return self.jump(fr, dest, &at);
            }
            InstKind::Ret(v) => return Ok(Step::Return(v.map(raw).transpose()?)),
            InstKind::Phi { .. } => return Err(invariant("a PHI no edge led to")),
            InstKind::Call(call) => match call.callee {
                Callee::Direct(g) => {
                    let args = call
                        .args
                        .iter()
                        .map(|&a| raw(a))
                        .collect::<Result<Vec<_>, _>>()?;
                    return Ok(Step::Call(g, args, at));
                }
                Callee::Air {
                    op: AirIntrinsic::FunctionConstant(FunctionConstant::IsDefined),
                    ..
                } => {
                    let g = match call.args.first().map(|&a| val(a)).transpose()? {
                        Some(SVal::C(c)) => self.ptr_of(c, &at)?,
                        Some(SVal::Ptr(g, 0)) => Some((g, 0)),
                        _ => None,
                    };
                    let state = g.and_then(|(g, _)| self.constant(g));
                    let Some(state) = state.filter(|s| s.decl) else {
                        return Err(not_evaluable(at));
                    };
                    SVal::C(self.int(ty, u64::from(state.supplied), m)?)
                }
                Callee::Air {
                    op: AirIntrinsic::FunctionConstant(FunctionConstant::NormalizePredicate(_)),
                    ..
                } => {
                    let x = match call.args.first().map(|&a| val(a)).transpose()? {
                        Some(SVal::C(c)) => Some(c),
                        Some(SVal::Fc(_)) => None,
                        Some(SVal::Opaque) => return Ok(Step::Next(Some(SVal::Opaque))),
                        _ => return Err(not_evaluable(at)),
                    };
                    let c = match self.folder.normalize_predicate_float(ty, x, m)? {
                        Some(c) => Some(c),
                        None => self.folder.normalize_predicate(ty, x, m)?,
                    };
                    SVal::C(c.ok_or_else(|| not_evaluable(at.clone()))?)
                }
                Callee::Llvm {
                    op: LlvmIntrinsic::Int { op, .. } | LlvmIntrinsic::NarrowInt { op, .. },
                    ..
                } => match &call.args[..] {
                    [a, b, by] => {
                        let of = [val(*a)?, val(*b)?, val(*by)?];
                        self.funnel(op, ty, of, &at, m)?
                    }
                    [a, b] => {
                        let (a, b) = (val(*a)?, val(*b)?);
                        self.pure2(a, b, &at, m, |f, x, y, m| {
                            f.lanewise(ty, x, y, m, |f, t, x, y, m| f.int_minmax(op, t, x, y, m))
                        })?
                    }
                    [x] => {
                        let x = val(*x)?;
                        self.pure2(x, x, &at, m, |f, x, _, m| {
                            f.lanewise(ty, x, x, m, |f, t, x, _, m| f.int_unary(op, t, x, m))
                        })?
                    }
                    _ => return Err(not_evaluable(at)),
                },
                Callee::Llvm {
                    op: LlvmIntrinsic::Abs { .. },
                    ..
                } => {
                    let x = match call.args.first() {
                        Some(&x) => val(x)?,
                        None => return Err(not_evaluable(at)),
                    };
                    self.pure2(x, x, &at, m, |f, x, _, m| {
                        f.lanewise(ty, x, x, m, |f, t, x, _, m| f.int_abs(t, x, m))
                    })?
                }
                // An integer or `bool` source, a scalar or each lane of a vector: to `bool` as
                // `x != 0`, to another integer as C++ converts it; to a float rounded to nearest
                // even.
                Callee::Air {
                    op: AirIntrinsic::Convert(c),
                    ..
                } if c.src_kind != NumKind::Float
                    && c.src_fp8.is_none()
                    && !honored_in_opencl_mode(&c) =>
                {
                    let signed = c.src_kind == NumKind::Signed;
                    let x = match call.args.first() {
                        Some(&x) => val(x)?,
                        None => return Err(not_evaluable(at)),
                    };
                    self.pure2(x, x, &at, m, |f, x, _, m| f.convert_int(x, signed, ty, m))?
                }
                // A float to an integer, toward zero as C++ converts it.
                Callee::Air {
                    op: AirIntrinsic::Convert(c),
                    ..
                } if c.src_kind == NumKind::Float
                    && c.src_fp8.is_none()
                    && matches!(c.dst_kind, NumKind::Signed | NumKind::Unsigned)
                    && matches!(c.rounding, None | Some(Rounding::Zero))
                    && !c.saturate =>
                {
                    let signed = c.dst_kind == NumKind::Signed;
                    let x = match call.args.first() {
                        Some(&x) => val(x)?,
                        None => return Err(not_evaluable(at)),
                    };
                    self.pure2(x, x, &at, m, |f, x, _, m| {
                        f.lanewise(ty, x, x, m, |f, t, x, _, m| f.float_to_int(x, signed, t, m))
                    })?
                }
                Callee::Llvm {
                    op:
                        LlvmIntrinsic::Memcpy {
                            volatile: false, ..
                        }
                        | LlvmIntrinsic::Memset {
                            volatile: false, ..
                        },
                    ..
                } => {
                    let [to, from, len, ..] = &call.args[..] else {
                        return Err(not_evaluable(at));
                    };
                    let (to, from) = (val(*to)?, val(*from)?);
                    let fill = matches!(
                        call.callee,
                        Callee::Llvm {
                            op: LlvmIntrinsic::Memset { .. },
                            ..
                        }
                    );
                    let len = match val(*len)? {
                        SVal::C(c) => self.folder.int(c),
                        _ => None,
                    };
                    let len = len.ok_or_else(|| not_evaluable(at.clone()))?;
                    self.fill_or_copy(to, (from, len, fill), &at, m)?;
                    return Ok(Step::Next(None));
                }
                // Any other arithmetic is a pure function of its operands.
                _ if self.code().arithmetic(func, call) => {
                    let args = call.args.iter().map(|&a| val(a));
                    let args = args.collect::<Result<Vec<_>, _>>()?;
                    taint(&args).unwrap_or_else(|| self.unevaluated())
                }
                _ => return Err(not_evaluable(at)),
            },
            InstKind::BinOp { op, a, b, .. } if op.is_float() => {
                let (op, a, b) = (*op, val(*a)?, val(*b)?);
                self.pure2(a, b, &at, m, |f, x, y, m| {
                    f.lanewise(ty, x, y, m, |f, t, x, y, m| {
                        f.static_float_binop(op, t, x, y, m)
                    })
                })?
            }
            InstKind::BinOp { op, a, b, .. } => {
                let (op, a, b) = (*op, val(*a)?, val(*b)?);
                match (a, b) {
                    (SVal::Fc(_), SVal::C(k)) | (SVal::C(k), SVal::Fc(_))
                        if self.folder.absorbs(op, k) =>
                    {
                        SVal::C(k)
                    }
                    (SVal::C(_), SVal::C(d))
                        if matches!(op, BinOp::UDiv | BinOp::SDiv | BinOp::URem | BinOp::SRem)
                            && self.folder.int(d) == Some(0) =>
                    {
                        SVal::Fc(Undefined::Ir)
                    }
                    (SVal::C(x), SVal::C(d))
                        if matches!(op, BinOp::UDiv | BinOp::SDiv | BinOp::URem | BinOp::SRem) =>
                    {
                        self.quotient(op, ty, (x, d), m)?
                    }
                    _ => self.pure2(a, b, &at, m, |f, x, y, m| {
                        f.lanewise(ty, x, y, m, |f, t, x, y, m| f.binop(op, t, x, y, m))
                    })?,
                }
            }
            InstKind::FNeg { v, .. } => {
                let x = val(*v)?;
                self.pure2(x, x, &at, m, |f, x, _, m| {
                    f.lanewise(ty, x, x, m, |f, t, x, _, m| f.static_float_neg(t, x, m))
                })?
            }
            InstKind::ICmp { pred, a, b } => {
                let (p, a, b) = (*pred, val(*a)?, val(*b)?);
                self.pure2(a, b, &at, m, |f, x, y, m| {
                    f.lanewise(ty, x, y, m, |f, t, x, y, m| f.icmp(p, t, x, y, m))
                })?
            }
            InstKind::FCmp { pred, a, b, .. } => {
                let (p, a, b) = (*pred, val(*a)?, val(*b)?);
                self.pure2(a, b, &at, m, |f, x, y, m| {
                    f.lanewise(ty, x, y, m, |f, t, x, y, m| f.static_fcmp(p, t, x, y, m))
                })?
            }
            InstKind::Cast {
                op: op @ (CastOp::SIToFP | CastOp::UIToFP),
                v,
            } => {
                let signed = *op == CastOp::SIToFP;
                let x = val(*v)?;
                self.pure2(x, x, &at, m, |f, x, _, m| {
                    f.lanewise(ty, x, x, m, |f, t, x, _, m| f.int_to_float(x, signed, t, m))
                })?
            }
            InstKind::Cast {
                op: CastOp::FPTrunc | CastOp::FPExt,
                v,
            } => {
                let x = val(*v)?;
                self.pure2(x, x, &at, m, |f, x, _, m| {
                    f.lanewise(ty, x, x, m, |f, t, x, _, m| f.static_float_cast(t, x, m))
                })?
            }
            InstKind::Cast { op, v } => {
                let (op, v) = (*op, val(*v)?);
                let reinterpret = matches!(op, CastOp::Bitcast | CastOp::AddrSpaceCast);
                match v {
                    SVal::Ptr(..) if reinterpret => v,
                    SVal::Fc(i) => SVal::Fc(i),
                    SVal::Opaque => SVal::Opaque,
                    SVal::C(c) => match self.ptr_of(c, &at)? {
                        Some((g, o)) if reinterpret => SVal::Ptr(g, o),
                        _ if op == CastOp::Bitcast && self.lanes(ty) != self.lanes_of(c) => {
                            match self.relaned(c, ty, m)? {
                                Some(c) => SVal::C(c),
                                None => self.unevaluated(),
                            }
                        }
                        _ => self.pure2(v, v, &at, m, |f, x, _, m| {
                            f.lanewise(ty, x, x, m, |f, t, x, _, m| f.cast(op, x, t, m))
                        })?,
                    },
                    SVal::Part(..) | SVal::Ptr(..) => return Err(not_evaluable(at)),
                }
            }
            InstKind::Freeze(v) => match val(*v)? {
                SVal::C(c) => match self.folder.freeze(c, m)? {
                    Some(c) => SVal::C(c),
                    None => self.unevaluated(),
                },
                other => other,
            },
            InstKind::Select { c, t, f, .. } => {
                let (c, t, f) = (raw(*c)?, raw(*t)?, raw(*f)?);
                match c {
                    SVal::Fc(_) => f,
                    SVal::Opaque => SVal::Opaque,
                    SVal::Part(k, _) => match self.folder.int(k) {
                        Some(0) | None => f,
                        Some(_) => t,
                    },
                    SVal::C(k) => match self.folder.int(k) {
                        Some(0) => f,
                        Some(_) => t,
                        None if self.lanes_of(k).is_none() => return Err(not_evaluable(at)),
                        None => match (t, f) {
                            (SVal::C(t), SVal::C(f)) => (self.folder.select(ty, (k, t, f), m)?)
                                .map_or_else(|| self.unevaluated(), SVal::C),
                            _ => taint(&[t, f]).unwrap_or(SVal::Opaque),
                        },
                    },
                    SVal::Ptr(..) => return Err(not_evaluable(at)),
                }
            }
            InstKind::ExtractElement { vec, idx } => {
                let (v, x) = (val(*vec)?, val(*idx)?);
                self.pure2(v, x, &at, m, |f, v, x, m| f.extract_element(v, x, m))?
            }
            InstKind::InsertElement { vec, elt, idx } => {
                let ops = [*vec, *elt, *idx].map(|v| (val(v), self.value_ty(fr, v)));
                self.placed(ops, &at, m, |f, c, m| match c {
                    [v, e, x] => f.insert_element(ty, *v, *e, *x, m),
                    _ => Ok(None),
                })?
            }
            InstKind::ExtractValue { agg, indices } => match val(*agg)? {
                SVal::C(c) => match self.folder.extract_value(c, indices, m)? {
                    Some(c) => SVal::C(c),
                    None => self.unevaluated(),
                },
                SVal::Fc(i) => SVal::Fc(i),
                SVal::Opaque => SVal::Opaque,
                SVal::Part(..) | SVal::Ptr(..) => return Err(not_evaluable(at)),
            },
            InstKind::ShuffleVector { a, b, mask } => {
                let ops = [*a, *b].map(|v| (val(v), self.value_ty(fr, v)));
                self.placed(ops, &at, m, |f, c, m| match c {
                    [a, b] => f.shuffle(ty, *a, *b, mask, m),
                    _ => Ok(None),
                })?
            }
            InstKind::InsertValue {
                agg,
                val: v,
                indices,
            } => {
                let ops = [*agg, *v].map(|v| (val(v), self.value_ty(fr, v)));
                self.placed(ops, &at, m, |f, c, m| match c {
                    [a, v] => f.insert_value(*a, *v, indices, m),
                    _ => Ok(None),
                })?
            }
            InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            } => {
                let base = val(*base)?;
                let idx = indices
                    .iter()
                    .map(|&x| val(x))
                    .collect::<Result<Vec<_>, _>>()?;
                self.gep(*src_ty, base, &idx, &at)?
            }
            InstKind::Alloca { ty, count, .. } => {
                let one = match val(*count)? {
                    SVal::C(c) => self.folder.int(c) == Some(1),
                    _ => false,
                };
                if !one {
                    return Err(not_evaluable(at));
                }
                self.local(*ty, &at, m)?
            }
            InstKind::Load {
                ptr,
                volatile: false,
                atomic: None,
                ..
            } => {
                let p = val(*ptr)?;
                self.load(ty, p, &at, m)?
            }
            InstKind::Store {
                val: v,
                ptr,
                volatile: false,
                atomic: None,
                ..
            } => {
                let vty = self.value_ty(fr, *v);
                let (v, p) = (raw(*v)?, val(*ptr)?);
                self.store(vty, v, p, &at, m)?;
                return Ok(Step::Next(None));
            }
            _ => return Err(not_evaluable(at)),
        };
        Ok(Step::Next(Some(v.undefined_by(self.part))))
    }

    /// The IR type of an operand of `fr`'s function.
    fn value_ty(&self, fr: &Frame<'_>, v: Value) -> Option<TypeId> {
        match v {
            Value::Const(c) => self.folder.consts.ty(c),
            Value::Inst(i) => fr.body.insts.get(i).map(|i| i.ty),
            Value::Arg(a) => match self.types.get(self.funcs.get(fr.func)?.ty)? {
                Type::Function { params, .. } => params.get(a.index()).copied(),
                _ => None,
            },
        }
    }

    /// Move `fr` to `dest`, whose PHIs all read what they name on the way there.
    fn jump(&self, fr: &mut Frame<'_>, dest: BlockId, at: &Location) -> Result<Step, Error> {
        let block = fr
            .body
            .blocks
            .get(dest)
            .ok_or_else(|| invariant("block out of range"))?;
        let mut read = Vec::new();
        for i in block.inst_ids() {
            let Some(InstKind::Phi { incoming, .. }) = fr.body.insts.get(i).map(|i| &i.kind) else {
                break;
            };
            let from = incoming.iter().find(|&&(_, p)| p == fr.block);
            let &(v, _) = from.ok_or_else(|| invariant("a PHI without its edge"))?;
            read.push(operand(&fr.args, &fr.vals, v)?);
        }
        if let Some(left) = fr.visited.get_mut(fr.block.index()) {
            *left = true;
        }
        fr.again = fr.visited.get(dest.index()).copied().unwrap_or(false);
        let first = block.start;
        fr.at = InstId::from_index(first.index() + read.len())
            .ok_or_else(|| not_evaluable(at.clone()))?;
        fr.block = dest;
        for (slot, v) in fr.vals.iter_mut().skip(first.index()).zip(read) {
            *slot = Some(v);
        }
        Ok(Step::Jumped)
    }

    /// The integer a branch condition holds: an undefined one's 0, its false way.
    fn decide(&self, v: SVal, at: &Location) -> Result<u64, Error> {
        match v {
            SVal::Fc(_) => Ok(0),
            SVal::C(c) => match self.folder.int(c) {
                Some(x) => Ok(x),
                None => match self.folder.consts.get(c).map(|k| &k.value) {
                    Some(Const::Undef | Const::Poison) => {
                        Err(Error::InvalidInput(InputError::new(
                            InputErrorKind::Canon(CanonError::UndefCondition),
                            at.clone(),
                        )))
                    }
                    _ => Err(not_evaluable(at.clone())),
                },
            },
            SVal::Part(..) | SVal::Ptr(..) | SVal::Opaque => Err(not_evaluable(at.clone())),
        }
    }

    fn int(&mut self, ty: TypeId, v: u64, m: &mut Meter) -> Result<ConstId, Error> {
        self.folder.consts.intern(
            Constant {
                ty,
                value: Const::Int(v),
            },
            m,
        )
    }

    /// How many lanes a value of type `ty` has: `None` for a scalar.
    fn lanes(&self, ty: TypeId) -> Option<u32> {
        match self.types.get(ty)? {
            Type::Vector { len, .. } => Some(*len),
            _ => None,
        }
    }

    fn lanes_of(&self, c: ConstId) -> Option<u32> {
        self.folder.consts.ty(c).and_then(|t| self.lanes(t))
    }

    /// The `bitcast` of `c` to type `to`, of another number of lanes: the value of the same bytes,
    /// an undefined lane's zero.
    fn relaned(&mut self, c: ConstId, to: TypeId, m: &mut Meter) -> Result<Option<ConstId>, Error> {
        let Some(c) = self.folder.defined(c, m)?.filter(|_| self.little) else {
            return Ok(None);
        };
        let from = self.folder.consts.ty(c);
        let Some((from, (size, lanes, _))) = from.and_then(|t| Some((t, self.byte_lanes(t)?)))
        else {
            return Ok(None);
        };
        let bytes: Option<Vec<u8>> = (0..size.saturating_mul(lanes))
            .map(|k| self.const_byte(from, c, k))
            .collect();
        match bytes {
            Some(bytes) => self.bytes_const(to, &bytes, m),
            None => Ok(None),
        }
    }

    /// A two-operand pure operation: undefined if either operand is, `fold` over constants, of
    /// which an undefined lane that stops it is zero, one of the values it may have.
    fn pure2(
        &mut self,
        a: SVal,
        b: SVal,
        at: &Location,
        m: &mut Meter,
        fold: impl Fn(&mut Folder<'a>, ConstId, ConstId, &mut Meter) -> Result<Option<ConstId>, Error>,
    ) -> Result<SVal, Error> {
        if let Some(t) = taint(&[a, b]) {
            return Ok(t);
        }
        match (a, b) {
            (SVal::C(x), SVal::C(y)) => {
                if let Some(c) = fold(&mut self.folder, x, y, m)? {
                    return Ok(SVal::C(c));
                }
                let of = (self.folder.defined(x, m)?).zip(self.folder.defined(y, m)?);
                let folded = match of.filter(|&of| of != (x, y)) {
                    Some((x, y)) => fold(&mut self.folder, x, y, m)?,
                    None => None,
                };
                Ok(folded.map_or_else(|| self.unevaluated(), SVal::C))
            }
            _ => Err(not_evaluable(at.clone())),
        }
    }

    /// `llvm.fshl` or `llvm.fshr` of type `ty` ([`Folder::funnel`]).
    fn funnel(
        &mut self,
        op: LlvmIntOp,
        ty: TypeId,
        of: [SVal; 3],
        at: &Location,
        m: &mut Meter,
    ) -> Result<SVal, Error> {
        if let Some(t) = taint(&of) {
            return Ok(t);
        }
        let mut read = Vec::with_capacity(of.len());
        for v in of {
            let SVal::C(c) = v else {
                return Err(not_evaluable(at.clone()));
            };
            read.extend(self.folder.defined(c, m)?);
        }
        let folded = match read[..] {
            [a, b, by] => self.folder.funnel(op, ty, [a, b, by], m)?,
            _ => None,
        };
        Ok(folded.map_or_else(|| self.unevaluated(), SVal::C))
    }

    /// An integer quotient or remainder of type `ty`, each lane's own: one with no value (of a
    /// division by zero, or of the least number by -1), whose value MSL leaves unspecified, is
    /// undefined ([`Undefined::Ir`]) and leaves the others theirs.
    fn quotient(
        &mut self,
        op: BinOp,
        ty: TypeId,
        (x, d): (ConstId, ConstId),
        m: &mut Meter,
    ) -> Result<SVal, Error> {
        let (Some(x), Some(d)) = (self.folder.defined(x, m)?, self.folder.defined(d, m)?) else {
            return Ok(self.unevaluated());
        };
        let (held, lost) = (Cell::new(false), Cell::new(false));
        let folded = self.folder.lanewise(ty, x, d, m, |f, t, x, d, m| {
            let of = f.int(x).zip(f.int(d));
            let lane = f.binop(op, t, x, d, m)?;
            match lane {
                None if of.is_some() => {
                    lost.set(true);
                    let value = Const::Null;
                    f.consts.intern(Constant { ty: t, value }, m).map(Some)
                }
                lane => {
                    held.set(true);
                    Ok(lane)
                }
            }
        })?;
        Ok(match (folded, lost.get()) {
            (Some(c), false) => SVal::C(c),
            (Some(c), true) if held.get() => SVal::Part(c, Undefined::Ir),
            (Some(_), true) => SVal::Fc(Undefined::Ir),
            (None, _) => self.unevaluated(),
        })
    }

    /// An operation that only places parts (`insertelement`, `insertvalue`, `shufflevector`) over
    /// `ops`, each with its type: an undefined operand beside constants leaves only the parts it
    /// fills undefined ([`Folder::parts`]).
    fn placed<const N: usize>(
        &mut self,
        ops: [(Result<SVal, Error>, Option<TypeId>); N],
        at: &Location,
        m: &mut Meter,
        fold: impl Fn(&mut Folder<'a>, &[ConstId], &mut Meter) -> Result<Option<ConstId>, Error>,
    ) -> Result<SVal, Error> {
        let mut by = self.part;
        let (mut address, mut opaque, mut undefined) = (false, false, false);
        let mut parts = Vec::with_capacity(N);
        for (v, ty) in ops {
            match v? {
                SVal::C(c) => parts.push(Ok(c)),
                SVal::Fc(i) => {
                    undefined = true;
                    by = by.into_iter().chain([i]).min();
                    parts.push(Err(ty.ok_or_else(|| not_evaluable(at.clone()))?));
                }
                SVal::Opaque => opaque = true,
                SVal::Part(..) | SVal::Ptr(..) => address = true,
            }
        }
        match by {
            _ if opaque => Ok(SVal::Opaque),
            Some(by) if address => Ok(SVal::Fc(by)),
            None if address => Err(not_evaluable(at.clone())),
            Some(by) if undefined => Ok(match self.folder.parts(&parts, m, fold)? {
                Parts::Known(c) => SVal::Part(c, by),
                Parts::Undefined | Parts::Unfolded => SVal::Fc(by),
            }),
            _ => {
                let consts: Vec<ConstId> = parts.into_iter().flatten().collect();
                match fold(&mut self.folder, &consts, m)? {
                    Some(c) => Ok(SVal::C(c)),
                    None => Ok(self.unevaluated()),
                }
            }
        }
    }

    /// The leaves `vals`, each with its type, as one value holds them: undefined whole where every
    /// leaf is, or where an undefined one is an address (whose zero would be read through), opaque
    /// where one is, and otherwise each leaf, an undefined one its type's zero.
    fn together(&mut self, vals: Vec<(TypeId, SVal)>, m: &mut Meter) -> Result<Together, Error> {
        let by = vals
            .iter()
            .filter_map(|&(_, v)| match v {
                SVal::Fc(by) | SVal::Part(_, by) => Some(by),
                _ => None,
            })
            .min();
        let undefined = |&(_, v): &(TypeId, SVal)| matches!(v, SVal::Fc(_));
        let address = |&(t, _): &(TypeId, SVal)| self.types.ptr_space(t).is_some();
        if let Some(by) = by {
            if vals.iter().all(undefined) || vals.iter().any(|v| undefined(v) && address(v)) {
                return Ok(Together::One(SVal::Fc(by)));
            }
        }
        if vals.iter().any(|&(_, v)| v == SVal::Opaque) {
            return Ok(Together::One(SVal::Opaque));
        }
        let mut each = Vec::with_capacity(vals.len());
        for (ty, v) in vals {
            each.push(match v {
                SVal::Fc(_) => {
                    let value = Const::Null;
                    SVal::C(self.folder.consts.intern(Constant { ty, value }, m)?)
                }
                v => v.read(),
            });
        }
        Ok(Together::Each(each, by))
    }

    /// The global and byte offset a pointer constant addresses; `None` for a constant that is
    /// not a pointer into a global (an integer, `null`).
    fn ptr_of(&self, c: ConstId, at: &Location) -> Result<Option<(Object, u64)>, Error> {
        let mut c = c;
        let mut extra = 0u64;
        loop {
            match self.folder.consts.get(c).map(|k| &k.value) {
                Some(Const::GlobalAddr(g)) => return Ok(Some((Object::Global(*g), extra))),
                Some(Const::Expr(ConstExpr::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    ops: [v],
                })) => c = *v,
                Some(Const::Expr(ConstExpr::Gep { src_ty, ops, .. })) => {
                    let (base, idx) = ops.split_first().ok_or_else(|| not_evaluable(at.clone()))?;
                    let off = self.offset(*src_ty, idx.iter().map(|&k| Some(k)), at)?;
                    extra = extra
                        .checked_add(off)
                        .ok_or_else(|| not_evaluable(at.clone()))?;
                    c = *base;
                }
                _ => return Ok(None),
            }
        }
    }

    /// The byte offset of `getelementptr src_ty, _, idx...` (constant indices only, and none that
    /// leads before the base).
    fn offset(
        &self,
        src_ty: TypeId,
        idx: impl Iterator<Item = Option<ConstId>>,
        at: &Location,
    ) -> Result<u64, Error> {
        idx.map(|c| c.map(Value::Const))
            .collect::<Option<Vec<_>>>()
            .and_then(|idx| {
                let tables = (self.types, &*self.folder.consts);
                gep::displacement(tables, self.layouts, src_ty, &idx)
            })
            .and_then(|off| u64::try_from(off).ok())
            .ok_or_else(|| not_evaluable(at.clone()))
    }

    fn gep(&self, src_ty: TypeId, base: SVal, idx: &[SVal], at: &Location) -> Result<SVal, Error> {
        if let Some(t) = taint(idx).or(taint(&[base])) {
            return Ok(t);
        }
        let (g, o) = match base {
            SVal::Ptr(g, o) => (g, o),
            SVal::C(c) => self
                .ptr_of(c, at)?
                .ok_or_else(|| not_evaluable(at.clone()))?,
            SVal::Fc(_) | SVal::Part(..) | SVal::Opaque => return Ok(base),
        };
        let idx = idx.iter().map(|v| match v {
            SVal::C(c) => Some(*c),
            _ => None,
        });
        let off = self.offset(src_ty, idx, at)?;
        Ok(SVal::Ptr(
            g,
            o.checked_add(off)
                .ok_or_else(|| not_evaluable(at.clone()))?,
        ))
    }

    fn pointer(&self, p: SVal, at: &Location) -> Result<(Object, u64), Error> {
        match p {
            SVal::Ptr(g, o) => Ok((g, o)),
            SVal::C(c) => self.ptr_of(c, at)?.ok_or_else(|| not_evaluable(at.clone())),
            SVal::Fc(_) | SVal::Part(..) | SVal::Opaque => Err(not_evaluable(at.clone())),
        }
    }

    /// The function constant whose global `g` is.
    fn constant(&self, g: Object) -> Option<FcState> {
        match g {
            Object::Global(g) => self.fcs.get(&g).copied(),
            Object::Local(_) => None,
        }
    }

    /// Whether the running instruction reads and writes `object` as if nothing were known of it: a
    /// table, a structure or a vector a function keeps, in a block that ran before, where Metal's
    /// compiler does not follow it either. A single scalar is followed there: a loop's count and its
    /// sums, which code compiled without optimization has in memory.
    fn stale(&self, object: Object) -> bool {
        let scalar = |t: &Touched| {
            t.cells.len() == 1 && t.cells.values().all(|&(ty, _)| self.lanes(ty).is_none())
        };
        self.again
            && matches!(object, Object::Local(_))
            && !self.mem.get(&object).is_some_and(scalar)
    }

    /// A new object of type `ty`, what an `alloca` makes: what it holds before a store is opaque.
    fn local(&mut self, ty: TypeId, at: &Location, m: &mut Meter) -> Result<SVal, Error> {
        let mut leaves = Vec::new();
        self.leaves(ty, 0, at, &mut leaves)?;
        self.charge(
            m,
            leaves.len() * 4 * std::mem::size_of::<(u64, (TypeId, SVal))>(),
        )?;
        let made = Object::Local(self.locals);
        self.locals += 1;
        let cells = leaves.into_iter().map(|(o, t)| (o, (t, SVal::Opaque)));
        let touched = Touched {
            cells: cells.collect(),
            written: (0, 0),
            first: self.current,
            shared: false,
        };
        self.mem.insert(made, touched);
        Ok(SVal::Ptr(made, 0))
    }

    /// The leaves of `object`, a global's materialized from its initializer on first touch; records
    /// that the running initializer touched it.
    fn cells(&mut self, object: Object, at: &Location, m: &mut Meter) -> Result<(), Error> {
        let current = self.current;
        if let Some(t) = self.mem.get_mut(&object) {
            t.shared |= t.first != current;
            return Ok(());
        }
        let Object::Global(g) = object else {
            return Err(invariant("an address of no object"));
        };
        let global = self
            .globals
            .get(g)
            .ok_or_else(|| invariant("global out of range"))?;
        if global.externally_initialized {
            return Err(not_evaluable(at.clone()));
        }
        let init = global.init.ok_or_else(|| not_evaluable(at.clone()))?;
        let mut cells = Cells::new();
        let mut work = vec![(global.value_ty, init, 0u64)];
        while let Some((ty, c, off)) = work.pop() {
            m.tick(1)?;
            if leaf(self.types, ty) {
                if cells.len() as u64 >= LEAF_LIMIT {
                    return Err(not_evaluable(at.clone()));
                }
                self.charge(m, 4 * std::mem::size_of::<(u64, (TypeId, SVal))>())?;
                let v = match self.ptr_of(c, at)? {
                    Some((g, o)) if o != 0 => SVal::Ptr(g, o),
                    _ => SVal::C(c),
                };
                cells.insert(off, (ty, v));
                continue;
            }
            let members = self.members(ty, c, at, m)?;
            for (t, k, o) in members {
                work.push((
                    t,
                    k,
                    off.checked_add(o)
                        .ok_or_else(|| not_evaluable(at.clone()))?,
                ));
            }
        }
        self.mem.insert(
            object,
            Touched {
                cells,
                written: (0, 0),
                first: current,
                shared: false,
            },
        );
        Ok(())
    }

    /// The members of aggregate constant `c` of type `ty`, with their byte offsets.
    fn members(
        &mut self,
        ty: TypeId,
        c: ConstId,
        at: &Location,
        m: &mut Meter,
    ) -> Result<Vec<(TypeId, ConstId, u64)>, Error> {
        let err = || not_evaluable(at.clone());
        let (tys, offs): (Vec<TypeId>, Vec<u64>) = match self.types.get(ty) {
            Some(Type::Struct { fields, .. }) => {
                let offs = self.layouts.field_offsets(ty).ok_or_else(err)?;
                (fields.to_vec(), offs.to_vec())
            }
            Some(Type::Array { elem, len }) => {
                if *len > LEAF_LIMIT {
                    return Err(err());
                }
                let s = self.layouts.alloc_size(*elem).ok_or_else(err)?;
                let n = usize::try_from(*len).map_err(|_| err())?;
                self.charge(m, n * 16)?;
                (vec![*elem; n], (0..*len).map(|i| i * s).collect())
            }
            _ => return Err(err()),
        };
        let fill = match self.folder.consts.get(c).map(|k| k.value.clone()) {
            Some(Const::Aggregate(elems)) => {
                if elems.len() != tys.len() {
                    return Err(invariant("an aggregate constant of the wrong arity"));
                }
                return Ok(tys
                    .into_iter()
                    .zip(elems.iter().copied())
                    .zip(offs)
                    .map(|((t, k), o)| (t, k, o))
                    .collect());
            }
            Some(v @ (Const::Null | Const::Undef | Const::Poison)) => v,
            _ => return Err(err()),
        };
        let mut out = Vec::with_capacity(tys.len());
        for (t, o) in tys.into_iter().zip(offs) {
            let k = self.folder.consts.intern(
                Constant {
                    ty: t,
                    value: fill.clone(),
                },
                m,
            )?;
            out.push((t, k, o));
        }
        Ok(out)
    }

    /// The leaves an access of type `ty` at `off` covers: `(offset, leaf type)`.
    fn leaves(
        &self,
        ty: TypeId,
        off: u64,
        at: &Location,
        out: &mut Vec<(u64, TypeId)>,
    ) -> Result<(), Error> {
        let err = || not_evaluable(at.clone());
        let mut work = vec![(ty, off)];
        while let Some((t, o)) = work.pop() {
            if leaf(self.types, t) {
                if out.len() as u64 >= LEAF_LIMIT {
                    return Err(err());
                }
                out.push((o, t));
                continue;
            }
            match self.types.get(t) {
                Some(Type::Struct { fields, .. }) => {
                    let offs = self.layouts.field_offsets(t).ok_or_else(err)?;
                    for (&f, &fo) in fields.iter().zip(offs.iter()).rev() {
                        work.push((f, o.checked_add(fo).ok_or_else(err)?));
                    }
                }
                Some(Type::Array { elem, len }) => {
                    if *len > LEAF_LIMIT {
                        return Err(err());
                    }
                    let s = self.layouts.alloc_size(*elem).ok_or_else(err)?;
                    for k in (0..*len).rev() {
                        work.push((*elem, o.checked_add(k * s).ok_or_else(err)?));
                    }
                }
                _ => return Err(err()),
            }
        }
        out.sort_by_key(|&(o, _)| o);
        Ok(())
    }

    fn load(&mut self, ty: TypeId, p: SVal, at: &Location, m: &mut Meter) -> Result<SVal, Error> {
        let (g, off) = self.pointer(p, at)?;
        if let Some(state) = self.constant(g).filter(|s| s.decl && !s.supplied) {
            return Ok(SVal::Fc(state.index));
        }
        if self.stale(g) {
            return Ok(SVal::Opaque);
        }
        self.cells(g, at, m)?;
        let end = off.saturating_add(self.layouts.store_size(ty).unwrap_or(0));
        let worked_out = self.worked_out(g, (off, end));
        let cells = &self
            .mem
            .get(&g)
            .ok_or_else(|| invariant("cells not materialized"))?
            .cells;
        if let Some(&(t, v)) = cells.get(&off) {
            if t == ty {
                return Ok(v);
            }
        }
        let mut want = Vec::new();
        self.leaves(ty, off, at, &mut want)?;
        let matched = want.len() > 1
            && want
                .iter()
                .all(|(o, t)| cells.get(o).is_some_and(|&(ct, _)| ct == *t));
        if !matched {
            // An access that does not match the leaves: a union read through another member, an
            // integer load over several integer fields of a table (or inside one), or a copy of
            // a float or vector through an integer of its size. It reads bytes of known value as
            // the value they spell and undefined ones beside them as zero (`read_bytes`), and is
            // undefined where every byte is, or where an undefined one is beside bytes it cannot
            // read; anything else is not evaluable.
            if worked_out && self.several(cells, (off, end)) {
                return Ok(SVal::Opaque);
            }
            let (whole, by) = self.overlap_taint(cells, ty, off);
            if let Some(t) = whole {
                return Ok(t);
            }
            let value = match self.read_bytes(cells, ty, off, m)? {
                Some(bytes) => {
                    let value = self.bytes_const(ty, &bytes, m);
                    m.release(bytes.len());
                    value?
                }
                None => None,
            };
            return match (value, by) {
                (Some(c), by) => Ok(SVal::C(c).undefined_by(by)),
                (None, Some(by)) => Ok(SVal::Fc(by)),
                (None, None) => Err(not_evaluable(at.clone())),
            };
        }
        let mut vals = Vec::with_capacity(want.len());
        for (o, _) in &want {
            if let Some(&cell) = cells.get(o) {
                vals.push(cell);
            }
        }
        let (vals, by) = match self.together(vals, m)? {
            Together::One(v) => return Ok(v),
            Together::Each(vals, by) => (vals, by),
        };
        let consts: Vec<ConstId> = vals
            .iter()
            .map(|v| match v {
                SVal::C(c) => Ok(*c),
                _ => Err(not_evaluable(at.clone())),
            })
            .collect::<Result<_, _>>()?;
        let mut next = consts.into_iter();
        Ok(SVal::C(self.build(ty, &mut next, at, m)?).undefined_by(by))
    }

    /// The lanes of a type each of whose bytes in memory is a byte of one lane's value: an
    /// integer of whole bytes, a float, or a vector of either (lane `i` at byte `i · size`, its
    /// elements filling whole bytes). Returns the lane size in bytes, the lane count, and whether
    /// the lanes are floats. `None` for any other type: a pointer (its address is no constant of
    /// known bytes), an integer that does not fill whole bytes (an `i1`'s unused bits), and an
    /// aggregate (its padding).
    fn byte_lanes(&self, t: TypeId) -> Option<(u64, u64, bool)> {
        let scalar = |t: &Type| match *t {
            Type::Int(w) if w % 8 == 0 && (8..=64).contains(&w) => Some((u64::from(w / 8), false)),
            ref t => t.float_bits().map(|b| (u64::from(b / 8), true)),
        };
        match self.types.get(t)? {
            Type::Vector { elem, len } => {
                let (size, float) = scalar(self.types.get(*elem)?)?;
                Some((size, u64::from(*len), float))
            }
            t => scalar(t).map(|(size, float)| (size, 1, float)),
        }
    }

    /// Byte `k` of leaf constant `c` of type `t` in memory, in the module's little-endian order:
    /// byte `b` of a lane holds its bits `8b..8b+8` (a float's are its IEEE 754 encoding), and
    /// lane `i` starts at byte `i · size`. `None` unless `t` has byte lanes (`byte_lanes`) and
    /// the lane is a constant: an `undef` or `poison` lane has no byte to read.
    fn const_byte(&self, t: TypeId, c: ConstId, k: u64) -> Option<u8> {
        let (size, lanes, _) = self.byte_lanes(t)?;
        let (lane, byte) = (k / size, k % size);
        if lane >= lanes {
            return None;
        }
        let bits = |k: ConstId| match self.folder.consts.get(k).map(|k| &k.value)? {
            Const::Int(x) | Const::Float(x) => Some(*x),
            Const::Null => Some(0),
            _ => None,
        };
        let x = match self.folder.consts.get(c).map(|k| &k.value)? {
            Const::Null => 0,
            Const::Aggregate(elems) if elems.len() as u64 == lanes => {
                bits(*elems.get(usize::try_from(lane).ok()?)?)?
            }
            Const::Int(x) | Const::Float(x) if lanes == 1 => *x,
            _ => return None,
        };
        Some((x >> (8 * byte)) as u8)
    }

    /// The constant of type `t` (with byte lanes, `byte_lanes`) whose bytes in memory are
    /// `bytes`, the inverse of `const_byte`. `None` for any other type, or a byte count other
    /// than its lanes'.
    fn bytes_const(
        &mut self,
        t: TypeId,
        bytes: &[u8],
        m: &mut Meter,
    ) -> Result<Option<ConstId>, Error> {
        let Some((size, lanes, float)) = self.byte_lanes(t) else {
            return Ok(None);
        };
        if size.checked_mul(lanes) != u64::try_from(bytes.len()).ok() {
            return Ok(None);
        }
        let (Ok(size), Ok(lanes)) = (usize::try_from(size), usize::try_from(lanes)) else {
            return Ok(None);
        };
        let vector = match self.types.get(t) {
            Some(Type::Vector { elem, .. }) => Some(*elem),
            _ => None,
        };
        let mut elems = Vec::new();
        m.reserve_exact(&mut elems, lanes)?;
        for lane in bytes.chunks_exact(size) {
            let mut word = [0u8; 8];
            if let Some(dst) = word.get_mut(..size) {
                dst.copy_from_slice(lane);
            }
            let x = u64::from_le_bytes(word);
            let value = if float {
                Const::Float(x)
            } else {
                Const::Int(x)
            };
            let ty = vector.unwrap_or(t);
            elems.push(self.folder.consts.intern(Constant { ty, value }, m)?);
        }
        let c = match vector {
            Some(_) => self.folder.consts.intern(
                Constant {
                    ty: t,
                    value: Const::Aggregate(elems.into_boxed_slice()),
                },
                m,
            )?,
            None => match elems.first() {
                Some(&c) => c,
                None => return Ok(None),
            },
        };
        Ok(Some(c))
    }

    /// The bytes of a load of type `ty` (with byte lanes, `byte_lanes`) at byte `off` that no
    /// leaf of type `ty` at `off` holds: a wide load over several fields of a table (an `i64` at
    /// byte 4 of a `{ i64, [8 x i8] }` union), a narrow one inside a field, or a copy of a float or
    /// a vector through an integer of its size (initializers copy `float`, `half` and `short2`
    /// function constants as `i32` and `i16`). Each byte holds the same value whatever type wrote
    /// it (`const_byte`), so the load is exact. `None` (not evaluable) unless the module is
    /// little-endian and every byte the load reads belongs to a leaf with byte lanes holding a
    /// constant or left undefined by an unsupplied constant, whose bytes are zero: a byte of padding,
    /// of a pointer, of an `undef` leaf, past the global, or an `i1`'s unused bits stay unread. The bytes are charged to the meter, and the caller releases them.
    fn read_bytes(
        &self,
        cells: &Cells,
        ty: TypeId,
        off: u64,
        m: &mut Meter,
    ) -> Result<Option<Vec<u8>>, Error> {
        let Some(size) = self.byte_lanes(ty).and(self.layouts.store_size(ty)) else {
            return Ok(None);
        };
        let (true, Some(end), Ok(n)) = (self.little, off.checked_add(size), usize::try_from(size))
        else {
            return Ok(None);
        };
        m.charge(n)?;
        let mut bytes = Vec::with_capacity(n);
        let first = cells.range(..=off).next_back().map_or(off, |(&o, _)| o);
        for (&o, &(t, v)) in cells.range(first..end) {
            let next = off + bytes.len() as u64;
            let cell_end = self.layouts.store_size(t).and_then(|s| o.checked_add(s));
            match cell_end {
                Some(e) if e <= next => continue,
                Some(_) if o <= next => {}
                _ => break,
            }
            let c = match v.read() {
                SVal::C(c) => Some(c),
                SVal::Fc(_) if self.byte_lanes(t).is_some() => None,
                _ => break,
            };
            let stop = cell_end.map_or(next, |e| e.min(end));
            for b in next..stop {
                m.tick(1)?;
                match c.map_or(Some(0), |c| self.const_byte(t, c, b - o)) {
                    Some(x) => bytes.push(x),
                    None => break,
                }
            }
            if off + (bytes.len() as u64) < stop {
                break;
            }
        }
        if bytes.len() == n {
            Ok(Some(bytes))
        } else {
            m.release(n);
            Ok(None)
        }
    }

    /// Store constant `c` of type `ty` (with byte lanes, `byte_lanes`) at byte `off` of `g` over
    /// leaves of other types (an initializer's copy of a `float` or `short2` function constant
    /// through an `i32`): each leaf the store overlaps takes the stored bytes (`const_byte`), keeps
    /// its others, and is rebuilt from its bytes (`bytes_const`), which is how memory holds them.
    /// Exact when every stored byte lands in a leaf with byte lanes and a leaf the store covers
    /// only in part holds a constant; otherwise not evaluable: a byte stored into padding, a
    /// pointer, or beside an `undef` leaf's other bytes would not be held exactly. `by` is what left
    /// `c` undefined in part.
    fn write_bytes(
        &mut self,
        g: Object,
        ty: TypeId,
        (c, by): (ConstId, Option<Undefined>),
        off: u64,
        at: &Location,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let err = || not_evaluable(at.clone());
        let size = self
            .byte_lanes(ty)
            .and(self.layouts.store_size(ty))
            .ok_or_else(err)?;
        let end = off.checked_add(size).ok_or_else(err)?;
        if !self.little {
            return Err(err());
        }
        // Each overlapped leaf's new bytes, computed before any leaf changes.
        let mut images: Vec<(u64, TypeId, Vec<u8>, Option<Undefined>)> = Vec::new();
        let mut charged = 0usize;
        let r = (|| {
            let cells = &self
                .mem
                .get(&g)
                .ok_or_else(|| invariant("cells not materialized"))?
                .cells;
            let first = cells.range(..=off).next_back().map_or(off, |(&o, _)| o);
            let mut next = off;
            for (&o, &(t, v)) in cells.range(first..end) {
                let cell_end = self
                    .layouts
                    .store_size(t)
                    .and_then(|s| o.checked_add(s))
                    .ok_or_else(err)?;
                if cell_end <= off {
                    continue;
                }
                // A stored byte no leaf holds (padding between leaves) would be lost.
                if o > next || self.byte_lanes(t).is_none() {
                    return Err(err());
                }
                let n = usize::try_from(cell_end - o).map_err(|_| err())?;
                m.charge(n)?;
                charged += n;
                let mut image = Vec::with_capacity(n);
                for b in o..cell_end {
                    m.tick(1)?;
                    let byte = if (off..end).contains(&b) {
                        self.const_byte(ty, c, b - off)
                    } else {
                        match v.read() {
                            SVal::C(k) => self.const_byte(t, k, b - o),
                            _ => None,
                        }
                    };
                    image.push(byte.ok_or_else(err)?);
                }
                next = cell_end;
                // A leaf written over whole keeps nothing of what it held.
                let kept = v.part().filter(|_| o < off || cell_end > end);
                images.push((o, t, image, by.into_iter().chain(kept).min()));
            }
            if next < end {
                return Err(err());
            }
            Ok(())
        })();
        let rebuilt = r.and_then(|()| {
            let mut out = Vec::with_capacity(images.len());
            for (o, t, image, by) in &images {
                let k = self.bytes_const(*t, image, m)?.ok_or_else(err)?;
                out.push((*o, SVal::C(k).undefined_by(*by)));
            }
            Ok(out)
        });
        m.release(charged);
        let rebuilt = rebuilt?;
        let entry = self
            .mem
            .get_mut(&g)
            .ok_or_else(|| invariant("cells not materialized"))?;
        for (o, v) in rebuilt {
            if let Some(cell) = entry.cells.get_mut(&o) {
                cell.1 = v;
            }
        }
        Ok(())
    }

    /// Rebuild a constant of type `ty` from its leaves in offset order.
    ///
    /// Nothing caps how deep aggregate types nest, so the walk is post-order over an explicit
    /// stack of partly built aggregates: its host stack use is the same at every depth.
    fn build(
        &mut self,
        ty: TypeId,
        leaves: &mut impl Iterator<Item = ConstId>,
        at: &Location,
        m: &mut Meter,
    ) -> Result<ConstId, Error> {
        /// An aggregate being built: its type, member types, and the members built so far.
        struct Partial {
            ty: TypeId,
            members: Vec<TypeId>,
            elems: Vec<ConstId>,
        }
        let mut stack: Vec<Partial> = Vec::new();
        let mut next = ty;
        loop {
            let mut built = if leaf(self.types, next) {
                Some(leaves.next().ok_or_else(|| invariant("too few leaves"))?)
            } else {
                let members: Vec<TypeId> = match self.types.get(next) {
                    Some(Type::Struct { fields, .. }) => fields.to_vec(),
                    Some(Type::Array { elem, len }) => {
                        vec![*elem; usize::try_from(*len).map_err(|_| not_evaluable(at.clone()))?]
                    }
                    _ => return Err(not_evaluable(at.clone())),
                };
                stack.push(Partial {
                    ty: next,
                    elems: Vec::with_capacity(members.len()),
                    members,
                });
                None
            };
            // Hand each finished value to its parent, finishing parents whose members are all
            // built, until one has a member left to build.
            loop {
                let Some(top) = stack.last_mut() else {
                    return built.ok_or_else(|| invariant("build finished no value"));
                };
                if let Some(c) = built.take() {
                    top.elems.push(c);
                }
                if let Some(&t) = top.members.get(top.elems.len()) {
                    m.tick(1)?;
                    next = t;
                    break;
                }
                let Some(done) = stack.pop() else {
                    return Err(invariant("build stack emptied"));
                };
                built = Some(self.folder.consts.intern(
                    Constant {
                        ty: done.ty,
                        value: Const::Aggregate(done.elems.into_boxed_slice()),
                    },
                    m,
                )?);
            }
        }
    }

    /// The running initializer writes bytes `off` to `end` of `object`: its leaves are materialized. One it may not write
    /// is a function constant, or a global of another space than the constant one.
    fn writes(
        &mut self,
        object: Object,
        (off, end): (u64, u64),
        at: &Location,
        m: &mut Meter,
    ) -> Result<(), Error> {
        if let Object::Global(g) = object {
            let space = self.globals.get(g).map(|g| g.space);
            if space != Some(AddrSpace::Constant) || self.constant(object).is_some_and(|s| s.decl) {
                return Err(not_evaluable(at.clone()));
            }
        }
        self.cells(object, at, m)?;
        if let Some(touched) = self.mem.get_mut(&object) {
            let (first, last) = touched.written;
            touched.written = match first < last {
                true => (first.min(off), last.max(end)),
                false => (off, end),
            };
        }
        Ok(())
    }

    /// Whether an initializer wrote any of bytes `off` to `end` of `object`, a global.
    fn worked_out(&self, object: Object, (off, end): (u64, u64)) -> bool {
        let written = |t: &Touched| t.written.0 < end && off < t.written.1;
        matches!(object, Object::Global(_)) && self.mem.get(&object).is_some_and(written)
    }

    /// Whether bytes `off` to `end` are those of several of `cells`, each whole.
    fn several(&self, cells: &Cells, (off, end): (u64, u64)) -> bool {
        let one = |(&o, cell): (&u64, &(TypeId, SVal))| {
            let size = self.layouts.store_size(cell.0);
            size.and_then(|s| o.checked_add(s)).map(|past| (o, past))
        };
        let first = cells.range(off..end).next().and_then(one);
        let last = cells.range(off..end).next_back().and_then(one);
        first.is_some_and(|(o, past)| o == off && past < end)
            && last.is_some_and(|(_, past)| past == end)
    }

    /// Leave every leaf of `object` that holds a byte from `off` to `end` unknown.
    fn unknown(&mut self, object: Object, (off, end): (u64, u64)) {
        let layouts = self.layouts;
        let Some(touched) = self.mem.get_mut(&object) else {
            return;
        };
        for (&o, cell) in touched.cells.range_mut(..end) {
            if o.saturating_add(layouts.store_size(cell.0).unwrap_or(0)) > off {
                cell.1 = SVal::Opaque;
            }
        }
    }

    /// `llvm.memcpy` or `llvm.memmove` of `len` bytes from address `from`, or `llvm.memset` of
    /// them to the byte `from` (`fill`). Each leaf of an `alloca`'s object within them takes what a
    /// load of its type reads there; one only part of which they cover is not evaluable. Those of a
    /// global, and those a global an initializer writes gives, are unknown.
    fn fill_or_copy(
        &mut self,
        to: SVal,
        (from, len, fill): (SVal, u64, bool),
        at: &Location,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let err = || not_evaluable(at.clone());
        let (object, off) = self.pointer(to, at)?;
        let end = off.checked_add(len).ok_or_else(err)?;
        self.writes(object, (off, end), at, m)?;
        let source = match fill {
            true => None,
            false => Some(self.pointer(from, at)?),
        };
        let worked_out = source.is_some_and(|(source, start)| {
            self.worked_out(source, (start, start.saturating_add(len)))
        });
        if self.again || worked_out || matches!(object, Object::Global(_)) {
            self.unknown(object, (off, end));
            return Ok(());
        }
        let mut covered = Vec::new();
        if let Some(touched) = self.mem.get(&object) {
            for (&o, &(t, _)) in touched.cells.range(..end) {
                let past = self.layouts.store_size(t).and_then(|s| o.checked_add(s));
                let past = past.ok_or_else(err)?;
                if past > off {
                    if o < off || past > end {
                        return Err(err());
                    }
                    covered.push((o, t, past - o));
                }
            }
        }
        let mut read = Vec::with_capacity(covered.len());
        for (o, t, size) in covered {
            m.tick(1)?;
            let v = match (source, from) {
                (Some((source, start)), _) => {
                    let start = start.checked_add(o - off).ok_or_else(err)?;
                    self.load(t, SVal::Ptr(source, start), at, m)?
                }
                (None, SVal::C(byte)) => {
                    let byte = self.folder.int(byte).ok_or_else(err)?;
                    if byte == 0 {
                        let (ty, value) = (t, Const::Null);
                        SVal::C(self.folder.consts.intern(Constant { ty, value }, m)?)
                    } else {
                        let n = usize::try_from(size).map_err(|_| err())?;
                        let c = self.bytes_const(t, &vec![byte as u8; n], m)?;
                        SVal::C(c.ok_or_else(err)?)
                    }
                }
                (None, v) => taint(&[v]).ok_or_else(err)?,
            };
            read.push((o, v));
        }
        let touched = self.mem.get_mut(&object).ok_or_else(err)?;
        for (o, v) in read {
            if let Some(cell) = touched.cells.get_mut(&o) {
                cell.1 = v;
            }
        }
        Ok(())
    }

    fn store(
        &mut self,
        ty: Option<TypeId>,
        v: SVal,
        p: SVal,
        at: &Location,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let ty = ty.ok_or_else(|| not_evaluable(at.clone()))?;
        let (g, off) = self.pointer(p, at)?;
        let size = (self.layouts.store_size(ty)).ok_or_else(|| not_evaluable(at.clone()))?;
        let end = (off.checked_add(size)).ok_or_else(|| not_evaluable(at.clone()))?;
        self.writes(g, (off, end), at, m)?;
        if self.stale(g) {
            self.unknown(g, (0, u64::MAX));
            return Ok(());
        }
        let mut want = Vec::new();
        self.leaves(ty, off, at, &mut want)?;
        let parts: Vec<SVal> = match v {
            _ if want.len() == 1 => vec![v],
            SVal::Fc(_) | SVal::Opaque => vec![v; want.len()],
            SVal::C(c) | SVal::Part(c, _) => {
                let mut out = Vec::with_capacity(want.len());
                let mut work = vec![(ty, c)];
                while let Some((t, k)) = work.pop() {
                    if leaf(self.types, t) {
                        out.push(SVal::C(k).undefined_by(v.part()));
                        continue;
                    }
                    let members = self.members(t, k, at, m)?;
                    work.extend(members.into_iter().rev().map(|(t, k, _)| (t, k)));
                }
                out
            }
            SVal::Ptr(..) => return Err(not_evaluable(at.clone())),
        };
        let layouts = self.layouts;
        let entry = self
            .mem
            .get_mut(&g)
            .ok_or_else(|| invariant("cells not materialized"))?;
        let exact = want
            .iter()
            .all(|(o, t)| entry.cells.get(o).is_some_and(|cell| cell.0 == *t));
        if exact {
            for ((o, _), part) in want.iter().zip(parts) {
                if let Some(cell) = entry.cells.get_mut(o) {
                    cell.1 = part;
                }
            }
            return Ok(());
        }
        // One value over several leaves of a global: only an undefined one is known.
        let several = matches!(g, Object::Global(_))
            && (self.mem.get(&g)).is_some_and(|t| self.several(&t.cells, (off, end)));
        let v = match v {
            SVal::Fc(_) => v,
            _ if several => SVal::Opaque,
            _ => v,
        };
        // A store through another member of a union, or a copy of a float or vector through an
        // integer of its size: a constant's bytes replace those of the leaves they overlap
        // (`write_bytes`), and undefined (or opaque) bytes make every leaf they overlap
        // undefined (or opaque), as do those of a constant undefined in part that no leaf can take
        // byte by byte.
        let v = match v {
            SVal::Fc(_) | SVal::Opaque => v,
            SVal::C(c) => return self.write_bytes(g, ty, (c, None), off, at, m),
            SVal::Part(c, by) => match self.write_bytes(g, ty, (c, Some(by)), off, at, m) {
                Err(Error::Unsupported(_)) => SVal::Fc(by),
                written => return written,
            },
            SVal::Ptr(..) => return Err(not_evaluable(at.clone())),
        };
        let entry = self
            .mem
            .get_mut(&g)
            .ok_or_else(|| invariant("cells not materialized"))?;
        let mut any = false;
        for (&o, cell) in entry.cells.range_mut(..end) {
            let cell_end = o.saturating_add(layouts.store_size(cell.0).unwrap_or(0));
            if cell_end > off {
                cell.1 = v;
                any = true;
            }
        }
        if any {
            Ok(())
        } else {
            Err(not_evaluable(at.clone()))
        }
    }

    /// Of the leaves a mismatched access of type `ty` at `off` overlaps: what it reads where every
    /// one is undefined or one is opaque, and what leaves any of them undefined.
    fn overlap_taint(
        &self,
        cells: &Cells,
        ty: TypeId,
        off: u64,
    ) -> (Option<SVal>, Option<Undefined>) {
        let size = self.layouts.store_size(ty);
        let Some(end) = size.and_then(|s| off.checked_add(s)) else {
            return (None, None);
        };
        let (mut by, mut opaque, mut all) = (None, false, true);
        for (&o, &(t, v)) in cells.range(..end) {
            if o.saturating_add(self.layouts.store_size(t).unwrap_or(0)) <= off {
                continue;
            }
            opaque |= v == SVal::Opaque;
            all &= matches!(v, SVal::Fc(_));
            if let SVal::Fc(i) | SVal::Part(_, i) = v {
                by = by.into_iter().chain([i]).min();
            }
        }
        let whole = match by {
            _ if opaque => Some(SVal::Opaque),
            Some(by) if all => Some(SVal::Fc(by)),
            _ => None,
        };
        (whole, by)
    }

    /// Whether the initializers that ran compute the same in every order: no global one of them
    /// wrote was touched by another. Each initializer then read only initial values or its own
    /// stores, so in any order each would take the path it took here and store what it stored.
    fn commute(&self) -> bool {
        !(self.mem.values()).any(|t| t.written.0 < t.written.1 && t.shared)
    }

    /// The new initializer of every written global, and the globals derived from an unsupplied
    /// constant or left opaque.
    fn fold(&mut self, m: &mut Meter) -> Result<(Inits, Evaluated), Error> {
        let written: Vec<(GlobalId, Vec<(TypeId, SVal)>)> = self
            .mem
            .iter()
            .filter_map(|(&object, t)| match object {
                Object::Global(g) if t.written.0 < t.written.1 => {
                    Some((g, t.cells.values().copied().collect()))
                }
                _ => None,
            })
            .collect();
        let mut inits = Vec::with_capacity(written.len());
        let mut derived = Vec::new();
        let mut opaque = Vec::new();
        for (g, vals) in written {
            let at = Location::module();
            let ty = self
                .globals
                .get(g)
                .ok_or_else(|| invariant("global out of range"))?
                .value_ty;
            let mut derive = |index, partial| {
                let state = FcState {
                    index,
                    supplied: false,
                    decl: false,
                    partial,
                };
                derived.push((g, state));
            };
            let vals = match self.together(vals, m)? {
                Together::One(SVal::Fc(i)) => {
                    let undef = self.folder.consts.intern(
                        Constant {
                            ty,
                            value: Const::Undef,
                        },
                        m,
                    )?;
                    inits.push((g, undef));
                    derive(i, false);
                    continue;
                }
                Together::One(_) => {
                    opaque.push(g);
                    continue;
                }
                Together::Each(vals, by) => {
                    if let Some(i) = by {
                        derive(i, true);
                    }
                    vals
                }
            };
            let mut consts = Vec::with_capacity(vals.len());
            for v in &vals {
                consts.extend(match *v {
                    SVal::C(c) => Some(c),
                    SVal::Ptr(Object::Global(p), off) => self.address(p, off, m)?,
                    _ => None,
                });
            }
            // An address no constant is: of an object gone, or between a global's members.
            if consts.len() < vals.len() {
                opaque.push(g);
                continue;
            }
            let mut next = consts.into_iter();
            inits.push((g, self.build(ty, &mut next, &at, m)?));
        }
        Ok((inits, Evaluated { derived, opaque }))
    }

    /// The address of byte `off` of global `g`, where a member of it starts there.
    fn address(&mut self, g: GlobalId, off: u64, m: &mut Meter) -> Result<Option<ConstId>, Error> {
        let (Some(ty), Some(whole)) = (
            self.global_ptr_ty(g),
            self.globals.get(g).map(|g| g.value_ty),
        ) else {
            return Ok(None);
        };
        let value = Const::GlobalAddr(g);
        let base = self.folder.consts.intern(Constant { ty, value }, m)?;
        let mut ops = vec![base, self.int(self.index, 0, m)?];
        let (mut t, mut left) = (whole, off);
        while left > 0 {
            m.tick(1)?;
            let (k, start, member) = match self.types.get(t) {
                Some(Type::Struct { fields, .. }) => {
                    let Some(starts) = self.layouts.field_offsets(t) else {
                        return Ok(None);
                    };
                    let k = starts.partition_point(|&s| s <= left).saturating_sub(1);
                    match (starts.get(k), fields.get(k)) {
                        (Some(&start), Some(&f)) => (k as u64, start, f),
                        _ => return Ok(None),
                    }
                }
                Some(&Type::Array { elem, len }) => {
                    let size = self.layouts.alloc_size(elem).filter(|&s| s > 0);
                    let Some((k, size)) = size.map(|s| (left / s, s)).filter(|&(k, _)| k < len)
                    else {
                        return Ok(None);
                    };
                    (k, k * size, elem)
                }
                _ => return Ok(None),
            };
            ops.push(self.int(self.index, k, m)?);
            (t, left) = (member, left - start);
        }
        if off == 0 {
            return Ok(Some(base));
        }
        let value = Const::Expr(ConstExpr::Gep {
            src_ty: whole,
            inbounds: true,
            ops: ops.into(),
        });
        self.folder
            .consts
            .intern(Constant { ty, value }, m)
            .map(Some)
    }

    /// The pointer type of global `g`'s address.
    fn global_ptr_ty(&self, g: GlobalId) -> Option<TypeId> {
        let space = self.globals.get(g)?.space;
        self.types.lookup(&Type::Ptr { space })
    }
}

/// What operand `v` of a frame holds.
fn operand(args: &[SVal], vals: &[Option<SVal>], v: Value) -> Result<SVal, Error> {
    match v {
        Value::Const(c) => Ok(SVal::C(c)),
        Value::Arg(a) => {
            (args.get(a.index()).copied()).ok_or_else(|| invariant("argument out of range"))
        }
        Value::Inst(d) => (vals.get(d.index()).copied().flatten())
            .ok_or_else(|| invariant("a use before its definition")),
    }
}

/// Whether memory holds a value of type `ty` as one leaf.
fn leaf(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Some(
            Type::Int(_)
                | Type::Half
                | Type::BFloat
                | Type::Float
                | Type::Double
                | Type::Ptr { .. }
                | Type::Vector { .. }
        )
    )
}

/// The undefined value (lowest index) among `vals`, else an opaque one, if any.
fn taint(vals: &[SVal]) -> Option<SVal> {
    vals.iter()
        .filter_map(|v| match v {
            SVal::Fc(i) => Some(*i),
            _ => None,
        })
        .min()
        .map(SVal::Fc)
        .or_else(|| vals.contains(&SVal::Opaque).then_some(SVal::Opaque))
}
