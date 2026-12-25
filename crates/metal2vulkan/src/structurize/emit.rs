//! P8: emit the structured tree through the typed builder's constructs.
//!
//! Every tree statement maps to exactly one builder operation, so the structured-CFG rules hold by
//! construction of the builder and no block is ever duplicated:
//!
//! | Tree | Builder |
//! |---|---|
//! | `Seq` | the items in order, in the open block |
//! | `Code(b)` | [`CodeEmitter::block`] (the block's instructions, demotion loads/stores included) |
//! | `If(c, a, b)` | `if_` on [`CodeEmitter::cond`]; an empty `b` is the header's edge to the merge, both empty drop the `If` |
//! | `Switch` | `switch_` on [`CodeEmitter::selector`], one arm per target, the default arm last; on the arm's index where several selector values take an arm that runs a tangled instruction ([`arm_index`]) |
//! | `Dispatch(sel, arms)` | `switch_` on the loaded selector: case `i` is `arms[i]`, the last arm is the default (a single arm is inlined); past [`DISPATCH_WAYS`] arms, a switch over runs of them, each its own switch |
//! | `Loop(body)` | `loop_`, whose `exit_sel` is the selector of the `Dispatch` that follows the loop |
//! | `Break` / `Continue` | `break_` / `continue_` of the innermost loop |
//! | `SetSel` / `SetPending` | a store of the constant |
//! | `ClearPending(Y)` | `pending = (pending == Y) ? 0 : pending`, branch-free |
//! | `GuardPending(s)` | `if_(pending == 0, s)` |
//! | `Return(v)` | [`CodeEmitter::on_return`] |
//! | `Unreachable` | `OpUnreachable` |
//!
//! Before anything is emitted, one metered pass over the arena checks what the builder cannot:
//! the tree is P7 output (no `Block`/`Jump`), selector indices are in range, switch literals fit
//! the 32-bit selector (wider ones are `Unsupported{NotImplemented}`), and the construct nesting
//! depth is within `Limit::ConstructNesting`. The builder nests constructs by closure scope, so
//! emission recurses once per nested construct; that cap bounds the stack (a `Seq` inside a `Seq`
//! is walked with an explicit stack and costs nothing).
//!
//! Variables: each structurizer selector `SelVar(i)`, `i < selectors`, is a `u32` `Function`
//! variable, `pending` among them. `pending` is set to `0` (no jump pending) in the entry block
//! before the first statement. Each demoted value and each phi gets a `Function` variable of the
//! type [`CodeEmitter::var_type`] gives its `DemoteTy`; the emitter receives them all through
//! [`CodeEmitter::bind`] and emits the loads and stores itself. In a walk that is not
//! predicated, the demoted values' and the phis' variables are marked `LocalVar::trip_local`,
//! which lets `spirv::carry` end their values at the top of each loop trip.

use crate::air::ir::{BlockId, InstId, ValueId};
use crate::budget::{Growth, Meter, CONSTRUCT_NESTING};
use crate::error::{invariant, Error, Feature, Limit, Unsupported};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopCtx, LoopFn, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::{BResult, BuildError, ControlRule};
use crate::spirv::ids::{DemoteTy, TypeId, Value, VarId};
use crate::spirv::ir::{BinOp, MemAccess, Unrolling};

use super::cfg::SelVar;
use super::tree::{dispatch_switches, Stmt, StmtId, StructTree, Structured, DISPATCH_WAYS};

/// What P8 needs from lowering. `lower::Emitter` implements it from the `Plan`; the value
/// environment is the emitter's own.
pub trait CodeEmitter {
    /// The SPIR-V type of a `Function` variable holding a value demoted as `ty` (the Plan's
    /// lowered representation).
    fn var_type(&mut self, ty: &DemoteTy, m: &mut ModuleBuilder) -> BResult<TypeId>;
    /// Receive the variables P8 allocated, before any block is emitted.
    fn bind(&mut self, vars: &StructVars) -> BResult<()>;
    /// Emit original block `b` without its terminator into the open block: its instructions, the
    /// loads of the demoted values it uses and phi variables it reads (once, at its top), the
    /// stores of the demoted values it defines, and the parallel copy into the incoming variables
    /// of its successors' phis. It may open builder-closed constructs and must leave a block open.
    /// It counts each instruction of `b` it emits on `poll` ([`Poll::count`]), so a long block's
    /// code is charged while it grows.
    fn block(
        &mut self,
        b: BlockId,
        fb: &mut FunctionBuilder<'_>,
        poll: &mut Poll<'_>,
    ) -> BResult<()>;
    /// The `bool` value of branch condition `v`, in the open block.
    fn cond(&mut self, v: ValueId, fb: &mut FunctionBuilder<'_>) -> BResult<Value>;
    /// A 32-bit integer for switch selector `v`, in the open block: for every case literal `l` of
    /// the switch, it equals `l` exactly when `v` does, and it equals no literal otherwise.
    fn selector(&mut self, v: ValueId, fb: &mut FunctionBuilder<'_>) -> BResult<Value>;
    /// Terminate the open block with the entry's return of `v` (predication's `if discarded
    /// { kill }` lives here).
    fn on_return(&mut self, v: Option<ValueId>, fb: &mut FunctionBuilder<'_>) -> BResult<()>;

    /// Whether block `b` holds an instruction whose result depends on which invocations run it
    /// together, and which they may not all reach together.
    fn tangled(&self, _b: BlockId) -> bool {
        false
    }

    // The predicated walk ([`predicate`]). An emitter that does not predicate keeps the defaults,
    // and P8 walks its tree plainly.

    /// Whether the function is walked predicated: some block holds a workgroup synchronization
    /// outside workgroup-uniform control flow.
    fn predicated(&self) -> bool {
        false
    }

    /// The per-invocation `bool` the predicated walk starts `live` from, computed in the
    /// function's entry block: whether the invocation runs the body at all (an object function's
    /// partial threadgroup runs only its first invocations). `None`: every invocation does.
    fn entry_live(&self) -> Option<Value> {
        None
    }

    /// Whether block `b` holds a workgroup synchronization, which every invocation of the
    /// workgroup must execute together.
    fn syncs(&self, _b: BlockId) -> bool {
        false
    }

    /// Whether every invocation of the workgroup executes block `b` together.
    fn uniform_block(&self, _b: BlockId) -> bool {
        false
    }

    /// Whether branch condition or switch selector `v` has one value across the workgroup.
    fn uniform_cond(&self, _v: ValueId) -> bool {
        false
    }

    /// The segments of block `b`, in order: what stands before each of its synchronizations, and
    /// what stands after the last.
    fn segments(&self, _b: BlockId) -> BResult<Vec<Segment>> {
        Err(BuildError::Control(ControlRule::NoCurrentBlock))
    }

    /// Emit segment `s` in the open block, which only live invocations execute. What it binds
    /// dominates the segments after it under the same guard.
    fn segment(
        &mut self,
        _s: &Segment,
        _fb: &mut FunctionBuilder<'_>,
        _poll: &mut Poll<'_>,
    ) -> BResult<()> {
        Err(BuildError::Control(ControlRule::NoCurrentBlock))
    }

    /// Emit the synchronization that ends segment `s`, which every invocation executes, `live` the
    /// invocation's active flag (in a [`CodeEmitter::uniform_block`], where every invocation is
    /// live or none is, every invocation takes part as active). It leaves a block open.
    fn sync(
        &mut self,
        _s: &Segment,
        _live: Value,
        _fb: &mut FunctionBuilder<'_>,
        _poll: &mut Poll<'_>,
    ) -> BResult<()> {
        Err(BuildError::Control(ControlRule::NoCurrentBlock))
    }

    /// What is bound at a point outside a guard, for [`CodeEmitter::unwind`].
    fn mark(&self) -> (usize, usize) {
        (0, 0)
    }

    /// Forget what was bound since `mark`: a guard was closed, and what it bound does not dominate
    /// what follows.
    fn unwind(&mut self, _mark: (usize, usize), _fb: &FunctionBuilder<'_>) {}

    /// Whether `live` holds for some invocation of the workgroup: a workgroup-uniform `bool`,
    /// computed with workgroup barriers in workgroup-uniform control flow.
    fn vote(&mut self, _live: Value, _fb: &mut FunctionBuilder<'_>) -> BResult<Value> {
        Err(BuildError::Control(ControlRule::NoCurrentBlock))
    }

    /// Forget the values bound since the last block opened: the walk continues after a
    /// construct, where they do not dominate.
    fn forget(&mut self) {}
}

/// A stretch of a block without a synchronization ([`CodeEmitter::segments`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub block: BlockId,
    /// Its instructions: from the first up to the second, which is the synchronization that ends
    /// it (`sync`) or one past the block's last.
    pub insts: (InstId, InstId),
    /// The block's first.
    pub first: bool,
    /// A synchronization ends it; else it is the block's last.
    pub sync: bool,
    /// Nothing is emitted for it.
    pub empty: bool,
}

/// The `Function` variables P8 allocates for a [`Structured`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructVars {
    /// `SelVar(i)` is `selectors[i]` (`u32`).
    pub selectors: Vec<VarId>,
    /// The `pending` variable, one of `selectors`.
    pub pending: Option<VarId>,
    /// Each demoted value's variable, in the `Structured`'s order.
    pub demoted: Vec<(ValueId, VarId)>,
    /// Each phi's incoming variable, in the `Structured`'s order.
    pub phis: Vec<(ValueId, VarId)>,
    demoted_index: Vec<(ValueId, VarId)>,
    phi_index: Vec<(ValueId, VarId)>,
}

impl StructVars {
    /// The variable of demoted value `v`.
    pub fn demoted_var(&self, v: ValueId) -> Option<VarId> {
        lookup(&self.demoted_index, v)
    }

    /// The incoming variable of phi `v`.
    pub fn phi_var(&self, v: ValueId) -> Option<VarId> {
        lookup(&self.phi_index, v)
    }

    /// The variable of selector `sel`.
    pub fn selector(&self, sel: SelVar) -> Option<VarId> {
        self.selectors.get(sel.index()).copied()
    }
}

fn lookup(index: &[(ValueId, VarId)], v: ValueId) -> Option<VarId> {
    index
        .binary_search_by_key(&v, |(k, _)| *k)
        .ok()
        .and_then(|i| index.get(i))
        .map(|(_, var)| *var)
}

/// The builder constructs `s` nests its children in when emitted (nesting levels of the
/// recursion).
fn constructs(s: &Stmt) -> u32 {
    match s {
        Stmt::If { .. } | Stmt::Switch { .. } | Stmt::Loop { .. } | Stmt::GuardPending(_) => 1,
        Stmt::Dispatch { arms, .. } => dispatch_switches(arms.len()).0,
        _ => 0,
    }
}

/// The metered pre-pass: P7 output, selector ranges, literal widths, construct nesting depth.
fn check_tree(s: &Structured, meter: &mut Meter) -> Result<(), Error> {
    let tree = &s.tree;
    let sel_ok = |sel: &SelVar| {
        if sel.index() < s.selectors as usize {
            Ok(())
        } else {
            Err(invariant(format!("selector {sel:?} out of range")))
        }
    };
    if let Some(p) = &s.pending {
        sel_ok(p)?;
    }
    let bytes = tree.len().saturating_mul(std::mem::size_of::<u32>());
    meter.charge(bytes)?;
    let result = (|| {
        let mut depth = vec![0u32; tree.len()];
        for (id, st) in tree.stmts().rev() {
            meter.tick(1)?;
            match st {
                Stmt::Block { .. } | Stmt::Jump(_) => {
                    return Err(invariant(format!("{id:?}: P6 statement in a P7 tree")));
                }
                Stmt::SetSel { sel, .. } | Stmt::Dispatch { sel, .. } => sel_ok(sel)?,
                Stmt::SetPending(_) | Stmt::ClearPending(_) | Stmt::GuardPending(_)
                    if s.pending.is_none() =>
                {
                    return Err(invariant(format!(
                        "{id:?}: pending statement without pending"
                    )));
                }
                Stmt::Switch { cases, .. }
                    if cases
                        .iter()
                        .any(|(lits, _)| lits.iter().any(|&l| l > u64::from(u32::MAX))) =>
                {
                    return Err(Error::Unsupported(Unsupported::not_implemented(
                        Feature::WideSwitchLiteral,
                    )));
                }
                _ => {}
            }
            let d = depth.get(id.index()).copied().unwrap_or(0);
            let inner = d.saturating_add(constructs(st));
            if u64::from(inner) > CONSTRUCT_NESTING {
                return Err(Error::LimitExceeded(Limit::ConstructNesting));
            }
            for c in st.children() {
                *depth
                    .get_mut(c.index())
                    .ok_or_else(|| invariant(format!("{c:?} out of range")))? = inner;
            }
        }
        Ok(())
    })();
    meter.release(bytes);
    result
}

/// P8: emit `s` into `fb`, whose entry block is open and empty, through `c`. On success no block
/// is open; the caller finishes the function. The builder's growth past what the caller has
/// charged (its footprint when `emit` is called) is charged to `meter` once the variables are
/// allocated, after each block's code and inside it ([`Poll`]), so an oversized module is refused
/// while it grows, and returned when the walk ends: the caller owns the builder and charges what
/// it holds. A refusal from the pre-pass
/// (`Limit:: ConstructNesting`, `Unsupported`) leaves `fb` untouched; a builder error aborts the
/// function (the builder is not rolled back).
pub fn emit(
    s: &Structured,
    fb: &mut FunctionBuilder<'_>,
    c: &mut impl CodeEmitter,
    meter: &mut Meter,
) -> Result<StructVars, Error> {
    check_tree(s, meter)?;
    let start = fb.module().footprint();
    let vars = allocate(s, fb, c)?;
    // A walk that is not predicated runs each invocation's trips of a loop as the source does, so
    // no trip reads a value an earlier one left in a demoted value's or a phi's variable where
    // the loop holds all of its stores (`spirv::carry`). The predicated walk runs a trip for an
    // invocation that has left the loop, which reads such a value after it.
    if !c.predicated() {
        for (_, v) in vars.demoted.iter().chain(&vars.phis) {
            fb.mark_trip_local(*v)?;
        }
    }
    c.bind(&vars)?;
    let u32_ty = u32_type(fb.module())?;
    let table = s.tree.len().saturating_mul(std::mem::size_of::<bool>());
    meter.charge(table)?;
    let tangled = tangled_stmts(&s.tree, c, meter)?;
    // The builder's growth during this walk, its variables first, is charged as it grows and
    // returned when the walk ends: the builder is the caller's, who charges what it holds.
    let mut cx = Cx {
        tree: &s.tree,
        c,
        vars: &vars,
        u32_ty,
        tangled,
        poll: Poll {
            meter,
            growth: Growth::from_charged(start),
            since: 0,
            fault: None,
        },
    };
    let walked = cx
        .poll
        .charge(fb)
        .map_err(Error::from)
        .and_then(|()| walk(&mut cx, fb, s));
    cx.poll.meter.release(cx.poll.growth.charged() - start);
    cx.poll.meter.release(table);
    if let Some(fault) = cx.poll.fault {
        return Err(fault);
    }
    walked?;
    if let Some(open) = fb.current_block() {
        return Err(BuildError::Control(ControlRule::UnterminatedBlock(open)).into());
    }
    Ok(vars)
}

/// For each statement of `tree`, whether it runs a [`CodeEmitter::tangled`] block, itself or in a
/// statement it contains.
fn tangled_stmts(
    tree: &StructTree,
    c: &impl CodeEmitter,
    meter: &mut Meter,
) -> Result<Vec<bool>, Error> {
    let mut tangled: Vec<bool> = Vec::with_capacity(tree.len());
    // Children stand before their parents.
    for (_, st) in tree.stmts() {
        meter.tick(1)?;
        let own = matches!(st, Stmt::Code(b) if c.tangled(*b));
        let within = |s: StmtId| tangled.get(s.index()).copied().unwrap_or(false);
        let any = own || st.children().any(within);
        tangled.push(any);
    }
    Ok(tangled)
}

/// The walk of `s`'s tree, from the store of `pending`'s initial value.
fn walk<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    s: &Structured,
) -> Result<(), Error> {
    if let Some(p) = cx.vars.pending {
        let zero = cx.konst(fb, 0)?;
        let ptr = fb.var_ptr(p)?;
        fb.store(ptr, zero, MemAccess::default())?;
    }
    if cx.c.predicated() {
        predicate::walk_root(cx, fb)
    } else {
        list(cx, fb, s.tree.root(), None)
            .and_then(|()| cx.poll.charge(fb))
            .map_err(Error::from)
    }
}

fn u32_type(m: &mut ModuleBuilder) -> BResult<TypeId> {
    m.uint_ty(32)
}

/// Allocate every structurizer variable in the entry block.
fn allocate(
    s: &Structured,
    fb: &mut FunctionBuilder<'_>,
    c: &mut impl CodeEmitter,
) -> BResult<StructVars> {
    let u32_ty = u32_type(fb.module())?;
    let selectors = (0..s.selectors)
        .map(|_| fb.local_var(u32_ty, None))
        .collect::<BResult<Vec<_>>>()?;
    let pending = match s.pending {
        Some(p) => Some(
            *selectors
                .get(p.index())
                .ok_or(BuildError::Control(ControlRule::ExitSelector))?,
        ),
        None => None,
    };
    let mut var = |value: ValueId, ty: &DemoteTy| -> BResult<(ValueId, VarId)> {
        let ty = c.var_type(ty, fb.module())?;
        Ok((value, fb.local_var(ty, None)?))
    };
    let demoted = s
        .demoted
        .iter()
        .map(|d| var(d.value, &d.ty))
        .collect::<BResult<Vec<_>>>()?;
    let phis = s
        .phis
        .iter()
        .map(|p| var(p.phi, &p.ty))
        .collect::<BResult<Vec<_>>>()?;
    let sorted = |list: &[(ValueId, VarId)]| {
        let mut v = list.to_vec();
        v.sort_unstable_by_key(|(k, _)| *k);
        v
    };
    Ok(StructVars {
        demoted_index: sorted(&demoted),
        phi_index: sorted(&phis),
        selectors,
        pending,
        demoted,
        phis,
    })
}

/// Emission state threaded through the construct arms.
struct Cx<'e, E> {
    tree: &'e StructTree,
    c: &'e mut E,
    vars: &'e StructVars,
    u32_ty: TypeId,
    /// Of each statement, whether it runs a tangled block ([`tangled_stmts`]).
    tangled: Vec<bool>,
    poll: Poll<'e>,
}

/// The instructions of blocks' code [`Poll::count`] lets pass between two charges.
pub const POLL_INSTRUCTIONS: u32 = 16;

/// The results, blocks and open-block instructions a poll charges ahead of the builder
/// ([`FunctionBuilder::footprint_ahead`]): 256 of each for each instruction [`Poll::count`] lets
/// pass. The value and block tables hold one entry per result and per block of the module, so
/// their doublings are the largest growth the builder makes at once (the value table from 16 to
/// 32 MiB past a million results); charged ahead, each is on the ledger before it is reserved.
/// Code that makes more between two polls doubles a table there, and the next poll charges it.
pub const AHEAD: usize = 256 * POLL_INSTRUCTIONS as usize;

/// The builder's growth during a walk, charged to the attempt's meter at the walk's poll points
/// (once its variables are allocated, after each block's code, and every [`POLL_INSTRUCTIONS`]
/// instructions the emitter writes inside blocks, [`CodeEmitter::block`]) with what the next
/// [`AHEAD`] results, blocks and instructions reserve. The ledger keeps the high-water mark
/// ([`Growth`]): what was charged ahead and not reserved stays charged until the builder grows
/// into it.
pub struct Poll<'m> {
    meter: &'m mut Meter,
    /// The builder bytes charged so far.
    growth: Growth,
    /// The instructions counted since the last charge.
    since: u32,
    /// A meter refusal met inside the walk, which returns a builder error; `emit` reports this
    /// instead.
    fault: Option<Error>,
}

impl Poll<'_> {
    /// Count one instruction of a block's code the emitter wrote, and charge at every
    /// [`POLL_INSTRUCTIONS`]th.
    pub fn count(&mut self, fb: &FunctionBuilder<'_>) -> BResult<()> {
        self.since += 1;
        if self.since < POLL_INSTRUCTIONS {
            return Ok(());
        }
        self.charge(fb)
    }

    /// Charge the builder's growth since the last poll, and what the next [`AHEAD`] results,
    /// blocks and instructions reserve, to the meter.
    fn charge(&mut self, fb: &FunctionBuilder<'_>) -> BResult<()> {
        self.since = 0;
        let footprint = fb.footprint_ahead(AHEAD);
        self.growth.charge_to(footprint, self.meter).map_err(|e| {
            self.fault.get_or_insert(e.into());
            BuildError::Control(ControlRule::NoCurrentBlock)
        })
    }
}

impl<E> Cx<'_, E> {
    fn stmt(&self, id: StmtId) -> BResult<&Stmt> {
        self.tree
            .stmt(id)
            .map_err(|_| BuildError::Control(ControlRule::NoCurrentBlock))
    }

    fn konst(&self, fb: &mut FunctionBuilder<'_>, v: u32) -> BResult<Value> {
        fb.scalar_value(self.u32_ty, u64::from(v))
    }

    fn sel_ptr(&self, fb: &FunctionBuilder<'_>, sel: SelVar) -> BResult<Value> {
        let var = self
            .vars
            .selector(sel)
            .ok_or(BuildError::Control(ControlRule::ExitSelector))?;
        fb.var_ptr(var)
    }

    fn pending_ptr(&self, fb: &FunctionBuilder<'_>) -> BResult<Value> {
        let var = self
            .vars
            .pending
            .ok_or(BuildError::Control(ControlRule::ExitSelector))?;
        fb.var_ptr(var)
    }

    /// `pending == value` in the open block.
    fn pending_is(&self, fb: &mut FunctionBuilder<'_>, value: u32) -> BResult<(Value, Value)> {
        let ptr = self.pending_ptr(fb)?;
        let p = fb.load(ptr, MemAccess::default())?;
        let k = self.konst(fb, value)?;
        Ok((fb.binary(BinOp::IEqual, p, k)?, p))
    }
}

/// Whether `id` emits nothing (an empty `Seq`, possibly nested).
fn is_empty<E>(cx: &Cx<'_, E>, id: StmtId) -> BResult<bool> {
    let mut stack = vec![id];
    while let Some(s) = stack.pop() {
        match cx.stmt(s)? {
            Stmt::Seq(items) => stack.extend(items.iter().copied()),
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// An arm of a construct: emit `id`, then fall through if a block is still open.
fn arm<'a, 'e, E: CodeEmitter>(id: StmtId, lc: Option<&'a LoopCtx>) -> ArmFn<'a, Cx<'e, E>> {
    Box::new(move |fb, cx| {
        list(cx, fb, id, lc)?;
        Ok(ended(fb))
    })
}

/// How an arm without values ended: it falls through where a block is still open.
fn ended(fb: &FunctionBuilder<'_>) -> ArmEnd {
    if fb.current_block().is_some() {
        ArmEnd::FallThrough(Vec::new())
    } else {
        ArmEnd::Exits
    }
}

/// Emit statement `id` (a sequence walked with an explicit stack) into the open block. `lc` is the
/// innermost enclosing loop.
///
/// This is the one frame on the recursion path that every nesting level pays for, so it only
/// walks the sequence; each statement is emitted by an out-of-line function, and only the
/// construct openers recurse (back into `list`, through the builder).
fn list<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    id: StmtId,
    lc: Option<&LoopCtx>,
) -> BResult<()> {
    let root = [id];
    let mut frames: Vec<&[StmtId]> = vec![&root];
    // Borrow the arena for the whole walk; `cx` stays usable for the arms.
    let tree = cx.tree;
    while let Some(frame) = frames.last_mut() {
        let Some((&id, rest)) = frame.split_first() else {
            frames.pop();
            continue;
        };
        *frame = rest;
        let next = frame_next(&frames);
        let st = tree
            .stmt(id)
            .map_err(|_| BuildError::Control(ControlRule::NoCurrentBlock))?;
        match st {
            Stmt::Seq(items) => frames.push(items),
            Stmt::Dispatch { arms, .. } if arms.len() == 1 && fb.current_block().is_some() => {
                // A one-arm dispatch always takes its arm: inline it.
                frames.push(arms);
            }
            _ if fb.current_block().is_none() => {
                // Every path before this statement ended (return, break, a loop without a
                // break): only statements that emit nothing may follow.
                if !matches!(st, Stmt::Unreachable) {
                    return Err(BuildError::Control(ControlRule::NoCurrentBlock));
                }
            }
            Stmt::If { .. } => emit_if(cx, fb, st, lc)?,
            Stmt::Switch { .. } => emit_switch(cx, fb, st, lc)?,
            Stmt::Dispatch { .. } => emit_dispatch(cx, fb, st, lc)?,
            Stmt::Loop { body, unrolling } => emit_loop(cx, fb, *body, *unrolling, next)?,
            Stmt::GuardPending(body) => emit_guard(cx, fb, *body, lc)?,
            _ => simple(cx, fb, st, lc)?,
        }
    }
    Ok(())
}

/// A statement that opens no construct.
#[inline(never)]
fn simple<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    st: &Stmt,
    lc: Option<&LoopCtx>,
) -> BResult<()> {
    match st {
        Stmt::Code(b) => {
            cx.c.block(*b, fb, &mut cx.poll)?;
            cx.poll.charge(fb)?;
        }
        Stmt::SetSel { sel, value } => {
            let ptr = cx.sel_ptr(fb, *sel)?;
            let k = cx.konst(fb, *value)?;
            fb.store(ptr, k, MemAccess::default())?;
        }
        Stmt::Break => lc
            .ok_or(BuildError::Control(ControlRule::NotInnermostLoop))?
            .break_(fb)?,
        Stmt::Continue => lc
            .ok_or(BuildError::Control(ControlRule::NotInnermostLoop))?
            .continue_(fb)?,
        Stmt::SetPending(label) => {
            let ptr = cx.pending_ptr(fb)?;
            let k = cx.konst(fb, label.pending_value())?;
            fb.store(ptr, k, MemAccess::default())?;
        }
        Stmt::ClearPending(label) => {
            let (eq, p) = cx.pending_is(fb, label.pending_value())?;
            let zero = cx.konst(fb, 0)?;
            let cleared = fb.select(eq, zero, p)?;
            let ptr = cx.pending_ptr(fb)?;
            fb.store(ptr, cleared, MemAccess::default())?;
        }
        Stmt::Return(v) => {
            cx.c.on_return(*v, fb)?;
            if let Some(open) = fb.current_block() {
                return Err(BuildError::Control(ControlRule::UnterminatedBlock(open)));
            }
        }
        Stmt::Unreachable => fb.unreachable()?,
        // Constructs and sequences are `list`'s; `Block`/`Jump` never reach P8 (the pre-pass
        // refuses them).
        _ => return Err(BuildError::Control(ControlRule::NoCurrentBlock)),
    }
    Ok(())
}

#[inline(never)]
fn emit_if<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    st: &Stmt,
    lc: Option<&LoopCtx>,
) -> BResult<()> {
    let Stmt::If {
        cond,
        then,
        otherwise,
    } = st
    else {
        return Err(BuildError::Control(ControlRule::NoCurrentBlock));
    };
    let (te, oe) = (is_empty(cx, *then)?, is_empty(cx, *otherwise)?);
    if te && oe {
        return Ok(());
    }
    let c = cx.c.cond(*cond, fb)?;
    let f = if oe { None } else { Some(arm(*otherwise, lc)) };
    fb.if_(cx, c, arm(*then, lc), f)?;
    Ok(())
}

#[inline(never)]
fn emit_switch<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    st: &Stmt,
    lc: Option<&LoopCtx>,
) -> BResult<()> {
    let Stmt::Switch {
        sel,
        default,
        cases,
    } = st
    else {
        return Err(BuildError::Control(ControlRule::NoCurrentBlock));
    };
    let s = cx.c.selector(*sel, fb)?;
    let tangled = |a: StmtId| cx.tangled.get(a.index()).copied().unwrap_or(false);
    let apart = tangled(*default) || (cases.iter()).any(|(lits, a)| lits.len() > 1 && tangled(*a));
    let arms = cases
        .iter()
        .enumerate()
        .map(|(i, (lits, a))| {
            let lits = match apart {
                true => u32::try_from(i).map(|i| vec![i]),
                false => lits.iter().map(|&l| u32::try_from(l)).collect(),
            };
            let lits = lits.map_err(|_| BuildError::Control(ControlRule::CaseLiterals))?;
            Ok((lits, arm(*a, lc)))
        })
        .collect::<BResult<Vec<_>>>()?;
    let s = match apart {
        true => arm_index(cx, fb, s, cases)?,
        false => s,
    };
    fb.switch_(cx, s, arms, arm(*default, lc))?;
    Ok(())
}

/// The index in `cases` of the arm selector value `sel` takes, or their count for the default arm.
///
/// Metal's threads that take one arm of a switch run it together. An `OpSwitch` promises that only
/// for invocations of one selector value: "Invocations with different 'Selector' values executing
/// the same 'case construct' *may* be partitioned into the same tangle"
/// (`SPV_KHR_maximal_reconvergence`, "Divergence"). So where a group operation stands in an arm
/// that several values take, the default arm among them, the switch is on this index, which has
/// one value an arm.
fn arm_index<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    sel: Value,
    cases: &[(Box<[u64]>, StmtId)],
) -> BResult<Value> {
    let number =
        |n: u64| u32::try_from(n).map_err(|_| BuildError::Control(ControlRule::CaseLiterals));
    let mut index = cx.konst(fb, number(cases.len() as u64)?)?;
    for (i, (lits, _)) in cases.iter().enumerate() {
        let mut taken = None;
        for &l in lits {
            let l = cx.konst(fb, number(l)?)?;
            let is = fb.binary(BinOp::IEqual, sel, l)?;
            taken = Some(match taken {
                Some(t) => fb.binary(BinOp::LogicalOr, t, is)?,
                None => is,
            });
            cx.poll.count(fb)?;
        }
        if let Some(taken) = taken {
            let i = cx.konst(fb, number(i as u64)?)?;
            index = fb.select(taken, i, index)?;
        }
    }
    Ok(index)
}

#[inline(never)]
fn emit_dispatch<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    st: &Stmt,
    lc: Option<&LoopCtx>,
) -> BResult<()> {
    let Stmt::Dispatch { sel, arms } = st else {
        return Err(BuildError::Control(ControlRule::NoCurrentBlock));
    };
    let ptr = cx.sel_ptr(fb, *sel)?;
    let s = fb.load(ptr, MemAccess::default())?;
    choose(cx, fb, (s, 0), arms, lc)
}

/// Run the arm of `arms` that `sel - first` numbers, the last one for any other value: a switch
/// of at most [`DISPATCH_WAYS`] ways, over equal runs of the arms where there are more, each
/// run a switch of its own.
fn choose<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    (sel, first): (Value, usize),
    arms: &[StmtId],
    lc: Option<&LoopCtx>,
) -> BResult<()> {
    let literal =
        |n: usize| u32::try_from(n).map_err(|_| BuildError::Control(ControlRule::CaseLiterals));
    let (mut run, mut bits) = (1usize, 0u32);
    while arms.len().div_ceil(run) > DISPATCH_WAYS {
        run *= DISPATCH_WAYS;
        bits += DISPATCH_WAYS.ilog2();
    }
    let key = if bits == 0 {
        sel
    } else {
        let bits = cx.konst(fb, bits)?;
        fb.binary(BinOp::ShiftRightLogical, sel, bits)?
    };
    // `first` is a multiple of `run`: a run starts at a multiple of its own length, which `run`
    // divides.
    let mut cases = Vec::with_capacity(arms.len().div_ceil(run));
    for (n, arms) in arms.chunks(run).enumerate() {
        let body: ArmFn<'_, Cx<'_, E>> = match arms {
            [only] => arm(*only, lc),
            _ => Box::new(move |fb, cx| {
                choose(cx, fb, (sel, first + n * run), arms, lc)?;
                Ok(ended(fb))
            }),
        };
        cases.push((vec![literal(first / run + n)?], body));
    }
    let Some((_, default)) = cases.pop() else {
        return Err(BuildError::Control(ControlRule::CaseLiterals));
    };
    fb.switch_(cx, key, cases, default)?;
    Ok(())
}

/// A loop; `next` is the statement after it, whose exit dispatch names the loop's exit selector
/// (P5, P6 place it right after the loop).
#[inline(never)]
fn emit_loop<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    body: StmtId,
    unrolling: Unrolling,
    next: Option<StmtId>,
) -> BResult<()> {
    let exit_sel = match next.map(|n| cx.tree.stmt(n)) {
        Some(Ok(Stmt::Dispatch { sel, arms })) if arms.len() > 1 => Some(
            cx.vars
                .selector(*sel)
                .ok_or(BuildError::Control(ControlRule::ExitSelector))?,
        ),
        _ => None,
    };
    let f: LoopFn<'_, Cx<'_, E>> = Box::new(move |fb, cx, lc| list(cx, fb, body, Some(lc)));
    fb.loop_(
        cx,
        LoopSpec {
            exit_sel,
            unrolling,
        },
        f,
    )
}

#[inline(never)]
fn emit_guard<E: CodeEmitter>(
    cx: &mut Cx<'_, E>,
    fb: &mut FunctionBuilder<'_>,
    body: StmtId,
    lc: Option<&LoopCtx>,
) -> BResult<()> {
    if is_empty(cx, body)? {
        return Ok(());
    }
    let (none, _) = cx.pending_is(fb, 0)?;
    fb.if_(cx, none, arm(body, lc), None)?;
    Ok(())
}

/// The next statement of the innermost open sequence.
fn frame_next(frames: &[&[StmtId]]) -> Option<StmtId> {
    frames.last().and_then(|f| f.first()).copied()
}

mod predicate;

#[cfg(test)]
mod tests;
