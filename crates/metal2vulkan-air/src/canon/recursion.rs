//! Recursion through visible functions as an explicit call stack.
//!
//! SPIR-V has no recursion. Metal runs a kernel whose visible functions call each other
//! recursively, through visible-function references or through visible-function tables, up to a
//! reach set by the compute pipeline's `maxCallStackDepth` `k` (measured on an M3 Max and an M4).
//! Each recursive part of the entry's call graph becomes a loop over an explicit stack of frames in
//! the thread's memory, in three steps:
//!
//! 1. **Preparation** ([`prepare`], before inlining). The call graph of the defined functions
//!    the entry reaches has an edge for each direct call, each call through a function's constant
//!    address at its own type, and, for each other call through a pointer of function type `T`,
//!    one to each function a table can hold whose type is `T` (a [`Candidate`]) and one to each
//!    function of type `T` whose address a reached body takes as a value (a function pointer passed
//!    as a value may hold it). Its cyclic components, unless the entry is in one, are the recursive
//!    parts. A component's *helpers*, its functions no pipeline links, fold into its linked
//!    functions when there are both, each helper is called in it only directly, and the helpers
//!    call each other in no cycle ([`folds`]): its members are then the linked functions, whose
//!    bodies take the helpers inlined, as Metal inlines a function that is not visible. Otherwise
//!    each of its functions is a member. Each member gets an *enter* marker, a declaration of its
//!    type that every direct call to it, and every call through its constant address, now calls
//!    (devirtualization too, `devirt::Cx::enters`). Each component gets a *dispatch* marker per
//!    type of its members a table can hold, `ret (i32 word, params...)`: devirtualization calls
//!    it for those members' words, one switch case block for all of them, with the word first
//!    (`devirt::Cx::groups`). Inlining takes no marker, so the rounds of inlining and
//!    devirtualization end.
//! 2. **Regions** ([`Recursion::islands`], after the rounds). A marker call outside its
//!    component's copies is a *root*. It gets a *region*: a copy of each member's body is
//!    appended to the entry's body, unreached, as a *head* block (a head marker call, then a
//!    *parameter* marker call per parameter the copy does not take as a value) and the member's
//!    blocks, each `ret` a *return* marker call and `unreachable`. A parameter that holds one
//!    value in every activation takes it ([`Recursion::fixed`]): the root's argument, when every
//!    recursive call passes the parameter on unchanged and the argument is defined outside every
//!    copy, so devirtualization reads a table the root passes as the root's; or a constant every
//!    call that reaches it passes, so a function pointer passed as a value is that function's
//!    constant address, which devirtualization calls through the function's enter marker. A
//!    function pointer or table that differs between activations is passed as its word
//!    ([`Passing`]). The
//!    root call now calls the region's *root* marker. Inlining and devirtualization run over the
//!    copies, and a root they reach there (a call into another component) gets its own region,
//!    until no root is new.
//! 3. **Assembly** ([`Recursion::assemble`]). Each region becomes a machine over a stack of `N`
//!    frames, `[N x {i32, slots...}]` (`N` at least 1), and a depth, both allocated in the entry
//!    block, or over a stack and a depth for each member (*A stack for each member* below):
//!    - The root stores depth 0 and branches to the head of the member it calls (a dispatch: a
//!      switch on the word over the heads); its activation is frame 0's. A head's parameter
//!      markers become PHIs.
//!    - A recursive call (an enter or dispatch marker call in one of the region's copies) checks
//!      for room: with depth `d` and `d + 1 < N`, it stores its call site's number in frame
//!      `d + 1`, stores depth `d + 1`, and branches to the callee's head; with no room it calls
//!      nothing and yields zero. Its result is a PHI at its continuation.
//!    - A return branches to its return type's block. At depth 0 it leaves the machine to the
//!      root's continuation; otherwise it reads the call site's number from the frame, stores
//!      depth `d - 1`, and switches to that call site's continuation.
//!    - A copy's value live across one of its recursive calls (live into a continuation, its
//!      own call's result aside) is stored to its slot of the current frame after its definition
//!      and loaded at each use. A copy's `alloca` is a slot of the frame, and an address computed
//!      from one, or from a value defined outside the copy, by `getelementptr`, `bitcast`, or
//!      `addrspacecast` is computed again at each use, so neither is stored.
//!
//! **Capacity** (Metal's model, measured on an M4 under macOS 27.0.1 with the probes' shapes: a
//! 16-byte frame is refused at 16359, a 272-byte one at 963, a 288-byte pair at 909, a 32-byte
//! non-recursive chain at 8180). Metal reserves `k` times the frames of the pipeline's linked
//! functions, each rounded up to 16 bytes ([`reserved`]), and a recursion holds as many activations
//! as those bytes hold of its own frames: one function's holds `k`, its root's and `k - 1` calls,
//! whatever its frame, whether it recurses directly, through a table, or through a pointer passed
//! to a helper, and whether the kernel calls it or the helper (a function whose depth 0 answers a
//! nonzero word answers depth `k - 1` at `k`, depth 0 at `k` 1, so the root's activation is one of
//! the `k`); three 16-byte functions' hold `3k` (correct to 3 frames at `k`
//! 1). The *linked frames* `L` are each member's frame (its call site's number and its copy's
//! slots, as Metal's: a call's return and what it keeps across the call, packed largest alignment
//! first) and, for each other linked function, 16 bytes when it calls a visible function or through
//! a pointer and 0 for a leaf. A component's stack has `N = ceil(k L / s)` frames ([`frames`]), `s`
//! the smallest of its members' reserved frames: a lone function's `k`, and at least `k` always, so
//! at `k` 1 a lone function's root runs and calls nothing. Past `N` a call is not made and yields
//! zero, where Metal's answer is not a defined one (a recorded near-equivalent,
//! docs/ACCEPTED-DIFFERENCES.md). `k` 0 is taken as 1. Plain Metal and its API validation answer a
//! lone function's depths below `k`, which the lowering does, and depth `k` too where the deepest
//! call answers zero, which a call past the stack yields; Metal's shader validation reaches depth
//! `k` and refuses past 908 for the 16-byte frame. Metal's backend keeps less in some frames than
//! AIR keeps across the call, so a component of unequal frames reaches further than Metal's, never
//! less, on the shapes measured.
//!
//! **A stack for each member.** The frames of one stack hold any member's slots, so members of unequal
//! frames make it many times Metal's: a word beside 64 of them at `k` 4 is 72 frames of 268 bytes,
//! where Metal reserves 1152 bytes. Where they are smaller together, each member has a stack of its
//! own frames instead, of `min(N, ceil(k H / f))` of them, `f` its reserved frame and `H` what `L`
//! would be with every member's frame as large as the largest (Metal reserves as much, 544 bytes and
//! not 288, for such a pair entered at the small one alone): its activations are no more than `N`,
//! and Metal's stack holds no more of them than that. The machine then differs in this:
//!
//! - The root stores depth 0 for the member it calls and all ones, no activation, for the others, and
//!   in that member's frame 0 a number no call site has.
//! - A call asks for room on its callee's stack, one through a table on that of the member the word
//!   names. A member's slots are in the current frame of its own stack.
//! - A return leaves its member's frame before its return type's block, whose switch takes the
//!   call site's number from a PHI: the root's number leads out.
//!
//! **Creation.** Metal refuses a pipeline whose reserved stack, `k L`, passes [`CALL_STACK_BYTES`]
//! ("Compute pipeline exceeds available stack space"): the refusal is
//! `LimitExceeded(CallStackBytes)`, also for linked functions that do not recurse. The stacks are
//! allocas of the thread, like its others: past the 16 KiB of Function storage every device holds, a
//! kernel's are in the runtime's memory (`memory::plan`, in the translator). Selection holds the
//! Function storage of any other function to what the device holds correctly
//! (`ProfileFields::function_storage`, or for a vertex or fragment function Metal's 192 KiB, noted),
//! and refuses a recursion past it as `Unsupported{Recursion}` needing more, since past it a driver
//! can answer wrongly or hang with no error.
//!
//! # Shared functions
//!
//! The functions a large kernel shares ([`super::share`], [`Recursion::shared`]) are one component
//! too, with the entry's own body as the member its root enters, and go through the same regions
//! and the same assembly. Their call graph has no cycle, so the machine differs in this:
//!
//! - The stack has as many frames as the longest chain of calls has activations, and a call never
//!   lacks room. It takes no part in Metal's call stack.
//! - A frame holds one function's values at a time, and two values of a type that never live
//!   together have one field, so a frame is as large as the function that needs most of each
//!   type at once. The values
//!   that live over a call stay in memory for the driver too, since a frame is reached through a
//!   depth only the run knows. (In a variable of its own, each would be a register that every
//!   block of the machine carries, which RADV took gigabytes to compile.)
//! - No function has two activations at once, so its `alloca`s, and the pointers it keeps over a
//!   call, are variables of the entry.
//! - Each function has a return block of its own, whose switch chooses among that function's calls.
//! - Every head leads to one block, the [`Gate`], which goes on into the body of the function
//!   called. The machine is then a loop with one entry, however its calls nest.
//! - A value stored or computed again is taken from where it was last made in the same activation
//!   ([`Segments`]), so a function's long blocks between calls load it once.
//!
//! No switch of the machine has more than [`WAYS`](super::draft::WAYS) ways.

use std::collections::{BTreeMap, BTreeSet};

use crate::budget::{Meter, CALL_STACK_BYTES};
use crate::error::{Error, Feature, Limit, Unsupported};
use crate::ir::{AddrSpace, BinOp, BlockId, Body, Call, Callee, CastOp, Const, ConstId};
use crate::ir::{Constant, FastMath, FuncId, Idx, Inst, InstId, InstKind};
use crate::ir::{IntPredicate, ModuleParts, Type, TypeId, TypeLayouts, Value};

use super::CallStack;
use crate::graph::{Cfg, DomTree, Graph, Sccs};

use super::devirt::{constant_target, declare, is_fn_ptr, FunctionWords};
use super::draft::{int, Draft};
use super::inline;
use super::link::{Candidate, Stubs};
use super::rewrite::{filled, hold, invariant, rebuilt, retarget, scoped, BodyEdit};

/// The frames of a stack at `maxCallStackDepth` `k`, the activations it holds: `k` times `linked`
/// bytes hold that many of the reserved frame `own`, and at least `k` (see the module docs).
fn frames(k: u32, linked: u64, own: u64) -> u64 {
    let k = u64::from(k.max(1));
    k.saturating_mul(linked).div_ceil(own.max(1)).max(k)
}

/// Metal's stack at `maxCallStackDepth` `k` for the linked frames `linked`, refused past
/// [`CALL_STACK_BYTES`] as Metal refuses the pipeline.
fn metal_stack(k: u32, linked: u64) -> Result<u64, Error> {
    let bytes = u64::from(k.max(1)).saturating_mul(linked);
    if bytes > CALL_STACK_BYTES {
        return Err(Error::LimitExceeded(Limit::CallStackBytes));
    }
    Ok(bytes)
}

/// The frame Metal is modelled to reserve for one of `frame` bytes: rounded up to 16, at least 16.
pub(super) fn reserved(frame: u64) -> u64 {
    frame.max(1).div_ceil(16).saturating_mul(16)
}

/// What [`prepare`] found and made, and the regions made since.
pub(super) struct Recursion {
    k: u32,
    /// The linked frames of the linked functions outside every component (see the module docs).
    others: u64,
    comps: Vec<Component>,
    markers: BTreeMap<FuncId, Marker>,
    regions: Vec<Region>,
    /// Each member a table can hold, with its component's dispatch marker of its type
    /// (`devirt::Cx::groups`).
    groups: BTreeMap<FuncId, FuncId>,
    /// Each member, with its enter marker (`devirt::Cx::enters`).
    enters: BTreeMap<FuncId, FuncId>,
    passing: Passing,
}

/// How a function pointer or a function table that differs between a recursion's activations is
/// passed (`devirt::Cx::passing`): devirtualization reads such a parameter of a copy as the word it
/// is carried as (a function's `i32`, a table's `i64` resource ID), a marker of that type in place
/// of the pointer's, and reads what each call passes for it as a word too, which assembly hands on.
#[derive(Debug, Default)]
pub(super) struct Passing {
    /// Each parameter marker whose type a function pointer or a table has, with the marker of its
    /// word.
    pub words: BTreeMap<FuncId, FuncId>,
    /// Each word marker's member and parameter.
    pub params: BTreeMap<FuncId, (FuncId, u32)>,
    /// Each marker that calls a member with arguments: the members it may call, and the position
    /// of the first argument it passes them.
    pub calls: BTreeMap<FuncId, (Vec<FuncId>, usize)>,
}

/// One recursive part of the call graph.
struct Component {
    /// Its functions, ascending.
    members: Vec<FuncId>,
    /// Its members' recursive calls ([`recursive_calls`]).
    calls: Vec<RecursiveCall>,
    /// Per function type, the words of its members a table can hold, with the member.
    words: BTreeMap<TypeId, Vec<(u32, FuncId)>>,
    /// The functions are shared, not recursive (see the module docs): the member that is the
    /// entry's own body, which its root alone calls, and the activations the longest chain of
    /// calls has, that one's included.
    shares: Option<(FuncId, u64)>,
}

/// A call in a member's body that may call a member of its component: its caller, the members
/// it may call, and its arguments to them (the word of a dispatch left out).
struct RecursiveCall {
    caller: FuncId,
    callees: Vec<FuncId>,
    args: Vec<Value>,
}

/// What a parameter of a member holds over a region's activations ([`Recursion::fixed`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    /// Nothing known yet.
    Unknown,
    /// The same value in every activation: a constant, or a value defined outside the copies.
    Value(Value),
    /// Values that may differ.
    Varies,
}

impl Held {
    fn meet(self, other: Held) -> Held {
        match (self, other) {
            (Held::Unknown, x) | (x, Held::Unknown) => x,
            (Held::Value(a), Held::Value(b)) if a == b => Held::Value(a),
            _ => Held::Varies,
        }
    }
}

/// What a marker declaration stands for.
#[derive(Clone, Copy, Debug)]
enum Marker {
    /// A direct call to `member` of component `comp`.
    Enter { comp: usize, member: FuncId },
    /// A call through a table of function type `ty` to a member of component `comp`, the word
    /// first.
    Dispatch { comp: usize, ty: TypeId },
    /// The root call of a region.
    Root { region: usize },
    /// The head of `member`'s copy in a region.
    Head { region: usize, member: FuncId },
    /// Parameter `index` of `member`'s copy in a region, not taken from the root: the word it is
    /// carried as, where `word` ([`Passing`]).
    Param {
        region: usize,
        member: FuncId,
        index: u32,
        word: bool,
    },
    /// A return of `member`'s copy in a region, with its value when it has one.
    Ret { region: usize, member: FuncId },
}

/// One root's machine.
struct Region {
    comp: usize,
    /// What the root called: [`Marker::Enter`] or [`Marker::Dispatch`].
    root: Marker,
}

/// The call graph of the defined functions the entry reaches.
pub(super) struct Calls {
    /// Each node's function: the entry's is the first.
    pub funcs: Vec<FuncId>,
    /// Per node, its callees.
    pub edges: Vec<Vec<u32>>,
    /// The entry and the nodes' functions a call through a pointer may call: what calls one of
    /// these passes is not known.
    pub roots: Vec<FuncId>,
}

impl Calls {
    /// The bytes the lists hold.
    fn bytes(&self) -> usize {
        let edges = self
            .edges
            .iter()
            .map(|e| e.capacity() * std::mem::size_of::<u32>());
        (self.funcs.capacity() + self.roots.capacity()) * std::mem::size_of::<FuncId>()
            + self.edges.capacity() * std::mem::size_of::<Vec<u32>>()
            + edges.sum::<usize>()
    }

    /// Free the graph [`prepare`] charged.
    pub fn release(self, m: &mut Meter) {
        m.release(self.bytes());
    }
}

impl Graph for Calls {
    type Node = u32;

    fn node_count(&self) -> usize {
        self.funcs.len()
    }

    fn entry(&self) -> u32 {
        0
    }

    fn successors(&self, node: u32) -> impl Iterator<Item = u32> + '_ {
        self.edges.get(node as usize).into_iter().flatten().copied()
    }
}

/// A call graph with the calls among `nodes` alone.
struct Among<'a> {
    g: &'a Calls,
    nodes: &'a BTreeSet<u32>,
}

impl Graph for Among<'_> {
    type Node = u32;

    fn node_count(&self) -> usize {
        self.g.node_count()
    }

    fn entry(&self) -> u32 {
        self.g.entry()
    }

    fn successors(&self, node: u32) -> impl Iterator<Item = u32> + '_ {
        let from = self.nodes.contains(&node);
        let calls = self.g.successors(node);
        calls.filter(move |to| from && self.nodes.contains(to))
    }
}

/// The function type of defined or declared function `f`.
fn fn_ty(parts: &ModuleParts, f: FuncId) -> Result<TypeId, Error> {
    parts
        .funcs
        .get(f)
        .map(|f| f.ty)
        .ok_or_else(|| invariant("a function out of range"))
}

/// The return type and parameter types of function type `ty`.
fn signature(parts: &ModuleParts, ty: TypeId) -> Result<(TypeId, Vec<TypeId>), Error> {
    match parts.types.get(ty) {
        Some(Type::Function { ret, params, .. }) => Ok((*ret, params.to_vec())),
        _ => Err(invariant("a function's type is not a function type")),
    }
}

/// The functions constants name.
struct Named {
    /// Per constant: whether it was named.
    seen: Vec<bool>,
    /// The named constants not read yet.
    work: Vec<ConstId>,
    /// The functions the constants read so far hold the address of: of a stub's or a
    /// dynamic-library import's, what a call to it calls ([`Stubs::target`]).
    funcs: Vec<FuncId>,
}

impl Named {
    fn new(parts: &ModuleParts, m: &mut Meter, held: &mut usize) -> Result<Named, Error> {
        Ok(Named {
            seen: filled(m, held, parts.consts.len(), false)?,
            work: Vec::new(),
            funcs: Vec::new(),
        })
    }

    /// Name constant `c`: read once, however often it is named.
    fn name(&mut self, c: ConstId) {
        if let Some(slot) = self.seen.get_mut(c.index()).filter(|s| !**s) {
            *slot = true;
            self.work.push(c);
        }
    }

    /// Read the constants named since the last read, with their elements and operands and what the
    /// constant globals they address hold: each function one holds the address of joins `funcs`.
    fn read(&mut self, parts: &ModuleParts, stubs: &Stubs, m: &mut Meter) -> Result<(), Error> {
        while let Some(c) = self.work.pop() {
            m.tick(1)?;
            let Some(k) = parts.consts.get(c) else {
                return Err(invariant("constant out of range"));
            };
            if let Const::FuncAddr(f) = k.value {
                self.funcs.push(stubs.target(f));
            }
            if let Const::GlobalAddr(g) = k.value {
                let held = (parts.globals.get(g)).filter(|g| g.constant);
                if let Some(init) = held.and_then(|g| g.init) {
                    self.name(init);
                }
            }
            k.value.children().iter().for_each(|&c| self.name(c));
        }
        Ok(())
    }

    /// Charge what the lists take: each constant is listed once at most, each function by one
    /// constant.
    fn charge(&self, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        hold(
            m,
            held,
            self.work.capacity() * std::mem::size_of::<ConstId>()
                + self.funcs.capacity() * std::mem::size_of::<FuncId>(),
        )
    }
}

/// The node of defined function `h` in `g`, made when it has none (`node` holds each function's).
fn graph_node(
    g: &mut Calls,
    node: &mut [Option<u32>],
    h: FuncId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<u32, Error> {
    if let Some(n) = node.get(h.index()).copied().flatten() {
        return Ok(n);
    }
    let n = u32::try_from(g.funcs.len()).map_err(|_| invariant("call graph"))?;
    if let Some(slot) = node.get_mut(h.index()) {
        *slot = Some(n);
    }
    hold(m, held, std::mem::size_of::<(FuncId, Vec<u32>)>())?;
    g.funcs.push(h);
    g.edges.push(Vec::new());
    Ok(n)
}

/// What [`prepare`] found: the recursion, if any, and the words of the functions whose address
/// is taken.
pub(super) struct Prepared {
    /// The recursive parts of the call graph and their markers: `None` when there is no
    /// recursion outside the entry's own cycle (which inlining refuses as before).
    pub recursion: Option<Recursion>,
    /// The word each function a call through a pointer may call is carried as.
    pub words: FunctionWords,
    /// The call graph, charged to the ledger: `None` where a recursive part's calls were changed
    /// to its markers.
    pub calls: Option<Calls>,
}

/// Find the recursive parts of the call graph `entry` reaches and make their markers (step 1 of
/// the module docs), and give each function whose address a reached body takes a word
/// ([`FunctionWords`], the stage's own words starting at `first_own`).
pub(super) fn prepare(
    parts: &mut ModuleParts,
    stubs: &Stubs,
    entry: FuncId,
    (candidates, first_own): (&[Candidate], u32),
    k: u32,
    m: &mut Meter,
) -> Result<Prepared, Error> {
    scoped(m, |m, held| {
        prepare_in(parts, stubs, entry, (candidates, first_own), k, m, held)
    })
}

fn prepare_in(
    parts: &mut ModuleParts,
    stubs: &Stubs,
    entry: FuncId,
    (candidates, first_own): (&[Candidate], u32),
    k: u32,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Prepared, Error> {
    // The functions a table can hold, defined, by type.
    let mut held_by: BTreeMap<TypeId, Vec<(u32, FuncId)>> = BTreeMap::new();
    for c in candidates {
        m.tick(1)?;
        if let Ok(g) = c.def {
            if parts.funcs.get(g).is_some_and(|f| f.body.is_some()) {
                hold(m, held, std::mem::size_of::<(u32, FuncId)>() * 2)?;
                held_by
                    .entry(fn_ty(parts, g)?)
                    .or_default()
                    .push((c.word, g));
            }
        }
    }
    // The call graph, by a worklist from the entry. A call through a pointer that is no constant
    // may call each function of its type whose address a reached body takes as a value
    // (`taken`), so such a function is a node once a call of its type is, and its edges are
    // added once every body is read.
    let mut node: Vec<Option<u32>> = filled(m, held, parts.funcs.len(), None)?;
    let mut g = Calls {
        funcs: vec![entry],
        edges: vec![Vec::new()],
        roots: vec![entry],
    };
    if let Some(slot) = node.get_mut(entry.index()) {
        *slot = Some(0);
    }
    let mut taken: BTreeMap<TypeId, Vec<FuncId>> = BTreeMap::new();
    let mut taken_any: BTreeSet<FuncId> = BTreeSet::new();
    // The stubs no linked function resolves whose address a reached body takes: no node, but a
    // word.
    let mut taken_stubs: BTreeSet<FuncId> = BTreeSet::new();
    let mut indirect: BTreeSet<TypeId> = BTreeSet::new();
    let mut through: Vec<(u32, TypeId)> = Vec::new();
    // The functions called through their constant address.
    let mut pointed: BTreeSet<FuncId> = BTreeSet::new();
    // The functions whose address a body takes as a value (a call's callee is no value).
    let mut named = Named::new(parts, m, held)?;
    let mut next = 0usize;
    while let Some(&f) = g.funcs.get(next) {
        let at = u32::try_from(next).map_err(|_| invariant("call graph"))?;
        let mut out = Vec::new();
        // The taken functions a call through a pointer may now reach, nodes with no edge yet.
        let mut targets = Vec::new();
        let body = parts
            .funcs
            .get(f)
            .and_then(|f| f.body.as_ref())
            .ok_or_else(|| invariant("a reached function without a body"))?;
        for inst in body.insts.values() {
            m.tick(1)?;
            let mut read = Ok(());
            let mut operand = |v: Value| {
                if let (Value::Const(c), true) = (v, read.is_ok()) {
                    named.name(c);
                    read = named.read(parts, stubs, m);
                }
            };
            match &inst.kind {
                InstKind::Call(call) => call.args.iter().copied().for_each(&mut operand),
                kind => kind.for_each_value(&mut operand),
            }
            read?;
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            match call.callee {
                Callee::Direct(h) if parts.funcs.get(h).is_some_and(|h| h.body.is_some()) => {
                    out.push(h);
                }
                Callee::Indirect { callee, fn_ty } => {
                    match constant_target(parts, stubs, callee, fn_ty) {
                        Some(h) => {
                            if pointed.insert(h) {
                                hold(m, held, std::mem::size_of::<FuncId>() * 2)?;
                            }
                            out.push(h);
                        }
                        None => {
                            for &(_, h) in held_by.get(&fn_ty).into_iter().flatten() {
                                out.push(h);
                            }
                            if indirect.insert(fn_ty) {
                                targets.extend(taken.get(&fn_ty).into_iter().flatten().copied());
                            }
                            hold(m, held, std::mem::size_of::<(u32, TypeId)>() * 2)?;
                            through.push((at, fn_ty));
                        }
                    }
                }
                _ => {}
            }
        }
        for h in named.funcs.drain(..) {
            if parts.funcs.get(h).is_none_or(|f| f.body.is_none()) {
                if stubs.get(h).is_some() {
                    hold(m, held, std::mem::size_of::<FuncId>() * 2)?;
                    taken_stubs.insert(h);
                }
                continue;
            }
            if !taken_any.insert(h) {
                continue;
            }
            let ty = fn_ty(parts, h)?;
            hold(m, held, std::mem::size_of::<FuncId>() * 3)?;
            taken.entry(ty).or_default().push(h);
            if indirect.contains(&ty) {
                targets.push(h);
            }
        }
        let mut edges = Vec::with_capacity(out.len());
        hold(m, held, out.len() * std::mem::size_of::<u32>())?;
        for h in out {
            edges.push(graph_node(&mut g, &mut node, h, m, held)?);
        }
        if let Some(slot) = g.edges.get_mut(next) {
            *slot = edges;
        }
        for h in targets {
            graph_node(&mut g, &mut node, h, m, held)?;
        }
        next += 1;
    }
    named.charge(m, held)?;
    // Each call through a pointer that is no constant may call each function of its type whose
    // address is taken.
    for (at, ty) in through {
        for &h in taken.get(&ty).into_iter().flatten() {
            m.tick(1)?;
            let n = node
                .get(h.index())
                .copied()
                .flatten()
                .ok_or_else(|| invariant("a taken function without a node"))?;
            hold(m, held, std::mem::size_of::<u32>())?;
            if let Some(edges) = g.edges.get_mut(at as usize) {
                edges.push(n);
            }
        }
    }
    // The linked functions: the table candidates and the stubs' definitions.
    let linked: BTreeSet<FuncId> = candidates
        .iter()
        .filter_map(|c| c.def.as_ref().ok().copied())
        .chain(stubs.resolved())
        .collect();
    hold(m, held, linked.len() * std::mem::size_of::<FuncId>() * 2)?;
    let addressed: BTreeSet<FuncId> = taken_any.union(&taken_stubs).copied().collect();
    hold(m, held, addressed.len() * std::mem::size_of::<FuncId>() * 2)?;
    let words = FunctionWords::new(parts, candidates, &addressed, first_own, m)?;
    let sccs = Sccs::compute(&g, m)?;
    let ledger = sccs.ledger_bytes();
    let reached = Reached {
        parts,
        stubs,
        linked: &linked,
        taken: &taken_any,
    };
    let found = components(&g, &sccs, (&words, &*parts), &reached, m, held);
    m.release(ledger);
    let (comps, folding) = found?;
    let others = other_linked_frames(parts, stubs, &linked, &comps, m, held)?;
    if comps.is_empty() {
        // Metal reserves the linked functions' frames whether or not they recurse.
        metal_stack(k, others)?;
        pointed.extend(taken_any);
        pointed.extend(held_by.values().flatten().map(|&(_, f)| f));
        let called = (g.funcs.iter().skip(1)).filter(|f| pointed.contains(f));
        g.roots.extend(called);
        m.charge(g.bytes())?;
        return Ok(Prepared {
            recursion: None,
            words,
            calls: Some(g),
        });
    }
    let mut r = Recursion {
        k,
        others,
        comps,
        markers: BTreeMap::new(),
        regions: Vec::new(),
        groups: BTreeMap::new(),
        enters: BTreeMap::new(),
        passing: Passing::default(),
    };
    // The markers: an enter marker per member, a dispatch marker per component and type a table
    // can hold.
    let mut enter = BTreeMap::new();
    for (c, comp) in r.comps.iter().enumerate() {
        for &member in &comp.members {
            let ty = fn_ty(parts, member)?;
            let marker = declare(parts, (b"recursion enter", ty), m)?;
            r.markers.insert(marker, Marker::Enter { comp: c, member });
            r.passing.calls.insert(marker, (vec![member], 0));
            enter.insert(member, marker);
        }
        for (&ty, words) in &comp.words {
            let (ret, params) = signature(parts, ty)?;
            let i32t = parts.types.intern(Type::Int(32), m)?;
            let mut with_word = Vec::with_capacity(params.len() + 1);
            with_word.push(i32t);
            with_word.extend(params);
            let dty = parts.types.function(ret, &with_word, m)?;
            let marker = declare(parts, (b"recursion dispatch", dty), m)?;
            r.markers.insert(marker, Marker::Dispatch { comp: c, ty });
            let called = words.iter().map(|w| w.1).collect();
            r.passing.calls.insert(marker, (called, 1));
            for &(_, member) in words {
                r.groups.insert(member, marker);
            }
        }
        hold(
            m,
            held,
            comp.members.len() * std::mem::size_of::<(FuncId, FuncId, Marker)>() * 6,
        )?;
    }
    // Every direct call to a member, and every call through its constant address, calls its
    // enter marker.
    redirect(parts, stubs, &g.funcs, &enter, m)?;
    // A member of a component whose helpers fold takes them inlined: they are called only
    // directly in it, and in no cycle among themselves, so inlining ends at the enter markers.
    // A call through a member's constant address that inlining exposes (the helper's call
    // through its parameter) calls its enter marker in turn.
    for &f in &folding {
        let inlined = inline::inline(
            &parts.funcs,
            (&parts.types, &parts.symbols),
            &mut parts.consts,
            f,
            m,
        )?;
        if let Some(body) = inlined {
            let func = parts
                .funcs
                .get_mut(f)
                .ok_or_else(|| invariant("a member out of range"))?;
            func.set_body(body, m);
        }
    }
    redirect(parts, stubs, &folding, &enter, m)?;
    r.enters = enter;
    for c in 0..r.comps.len() {
        let calls = recursive_calls(&r, parts, c, &taken, m, held)?;
        if let Some(comp) = r.comps.get_mut(c) {
            comp.calls = calls;
        }
    }
    Ok(Prepared {
        recursion: Some(r),
        words,
        calls: None,
    })
}

/// What [`components`] reads of the module beyond the call graph.
struct Reached<'a> {
    parts: &'a ModuleParts,
    stubs: &'a Stubs,
    /// The linked functions: the table candidates and the stubs' definitions.
    linked: &'a BTreeSet<FuncId>,
    /// The functions whose address a reached body takes as a value.
    taken: &'a BTreeSet<FuncId>,
}

/// The cyclic components of `g` the entry is in none of, and the members whose helpers fold
/// into them ([`folds`]). A component's words are its members' that have one ([`FunctionWords`]:
/// a table can hold it, or its address is taken), by type.
fn components(
    g: &Calls,
    sccs: &Sccs<u32>,
    (words, parts): (&FunctionWords, &ModuleParts),
    reached: &Reached<'_>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<(Vec<Component>, Vec<FuncId>), Error> {
    let mut comps = Vec::new();
    let mut folding = Vec::new();
    for c in 0..u32::try_from(sccs.len()).map_err(|_| invariant("components"))? {
        m.tick(1)?;
        if !sccs.is_cyclic(c) || sccs.members(c).any(|n| n == g.entry()) {
            continue;
        }
        let nodes: BTreeSet<u32> = sccs.members(c).collect();
        hold(
            m,
            held,
            nodes.len() * std::mem::size_of::<(u32, FuncId)>() * 3,
        )?;
        let mut members = Vec::new();
        for &n in &nodes {
            members.push(*g.funcs.get(n as usize).ok_or_else(|| invariant("node"))?);
        }
        members.sort_unstable();
        if folds(g, &nodes, reached, m, held)? {
            members.retain(|f| reached.linked.contains(f));
            folding.extend(members.iter().copied());
        }
        comps.push(Component {
            members,
            calls: Vec::new(),
            words: BTreeMap::new(),
            shares: None,
        });
    }
    for comp in &mut comps {
        for &f in &comp.members {
            m.tick(1)?;
            let Some(w) = words.word(f) else {
                continue;
            };
            hold(m, held, std::mem::size_of::<(TypeId, (u32, FuncId))>() * 2)?;
            comp.words.entry(fn_ty(parts, f)?).or_default().push((w, f));
        }
        // In word order: a table's candidates in the order the pipeline numbers them.
        for words in comp.words.values_mut() {
            words.sort_unstable();
        }
    }
    Ok((comps, folding))
}

/// Whether the helpers of the cyclic component of `nodes`, its functions no pipeline links, fold
/// into its linked functions, which are then its members: there are both, each helper is called in
/// the component only directly (its address is not taken as a value, and no call through a constant
/// address reaches it), and the helpers call each other in no cycle. Metal inlines a function that
/// is not visible into its caller (`apply` into the `prec` that passes its own address to it), so a
/// recursion through one has the linked functions' frames alone.
fn folds(
    g: &Calls,
    nodes: &BTreeSet<u32>,
    reached: &Reached<'_>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let func = |n: u32| {
        g.funcs
            .get(n as usize)
            .copied()
            .ok_or_else(|| invariant("node"))
    };
    let mut helpers = BTreeSet::new();
    let mut helper_funcs = BTreeSet::new();
    let mut linked = false;
    for &n in nodes {
        let f = func(n)?;
        if reached.linked.contains(&f) {
            linked = true;
        } else if reached.taken.contains(&f) {
            return Ok(false);
        } else {
            hold(m, held, std::mem::size_of::<(u32, FuncId)>() * 3)?;
            helpers.insert(n);
            helper_funcs.insert(f);
        }
    }
    if !linked || helpers.is_empty() {
        return Ok(false);
    }
    let parts = reached.parts;
    for &n in nodes {
        let f = func(n)?;
        let body = parts
            .funcs
            .get(f)
            .and_then(|f| f.body.as_ref())
            .ok_or_else(|| invariant("a member without a body"))?;
        for inst in body.insts.values() {
            m.tick(1)?;
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            let Callee::Indirect { callee, fn_ty } = call.callee else {
                continue;
            };
            let h = constant_target(parts, reached.stubs, callee, fn_ty);
            if h.is_some_and(|h| helper_funcs.contains(&h)) {
                return Ok(false);
            }
        }
    }
    let among = Among { g, nodes: &helpers };
    let sccs = Sccs::compute(&among, m)?;
    let mut components = (0u32..).take(sccs.len());
    let cyclic = components.any(|c| sccs.is_cyclic(c));
    m.release(sccs.ledger_bytes());
    Ok(!cyclic)
}

/// Make every direct call to a member, and every call through its constant address, in the
/// bodies of `funcs` call the member's enter marker (`enter`).
pub(super) fn redirect(
    parts: &mut ModuleParts,
    stubs: &Stubs,
    funcs: &[FuncId],
    enter: &BTreeMap<FuncId, FuncId>,
    m: &mut Meter,
) -> Result<(), Error> {
    for &f in funcs {
        let marker = |parts: &ModuleParts, call: &Call| {
            let target = match call.callee {
                Callee::Direct(h) => Some(h),
                Callee::Indirect { callee, fn_ty } => constant_target(parts, stubs, callee, fn_ty),
                _ => None,
            };
            target.and_then(|h| enter.get(&h).copied())
        };
        retarget(parts, f, marker, m)?;
    }
    Ok(())
}

/// The linked frames of the `linked` functions (the table candidates and the stubs'
/// definitions) in none of `comps`: 16 bytes for one that calls a visible function or through a
/// pointer, in its body or the bodies of the functions it calls directly (which Metal inlines),
/// and 0 for a leaf.
fn other_linked_frames(
    parts: &ModuleParts,
    stubs: &Stubs,
    linked: &BTreeSet<FuncId>,
    comps: &[Component],
    m: &mut Meter,
    held: &mut usize,
) -> Result<u64, Error> {
    let mut bytes = 0u64;
    for &f in linked {
        if comps.iter().any(|c| c.members.binary_search(&f).is_ok()) {
            continue;
        }
        if calls_out(parts, stubs, linked, f, m, held)? {
            bytes = bytes.saturating_add(16);
        }
    }
    Ok(bytes)
}

/// Whether defined function `f`, or a function it calls directly that is not `linked` (which
/// Metal inlines), calls a visible function (a stub, or a `linked` function) or through a
/// pointer.
fn calls_out(
    parts: &ModuleParts,
    stubs: &Stubs,
    linked: &BTreeSet<FuncId>,
    f: FuncId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let mut seen = BTreeSet::from([f]);
    let mut work = vec![f];
    while let Some(g) = work.pop() {
        let Some(body) = parts.funcs.get(g).and_then(|g| g.body.as_ref()) else {
            continue;
        };
        for inst in body.insts.values() {
            m.tick(1)?;
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            match call.callee {
                Callee::Indirect { .. } => return Ok(true),
                Callee::Direct(h) if stubs.get(h).is_some() || linked.contains(&h) => {
                    return Ok(true)
                }
                Callee::Direct(h)
                    if parts.funcs.get(h).is_some_and(|h| h.body.is_some()) && seen.insert(h) =>
                {
                    hold(m, held, std::mem::size_of::<FuncId>() * 2)?;
                    work.push(h);
                }
                _ => {}
            }
        }
    }
    Ok(false)
}

/// `v` with no-op `bitcast`s (to their operand's own type) looked through, in `f`'s body.
fn through_noop(parts: &ModuleParts, f: FuncId, body: &Body, v: Value) -> Value {
    let mut v = v;
    for _ in 0..body.insts.len() {
        let Value::Inst(i) = v else { return v };
        let Some(inst) = body.insts.get(i) else {
            return v;
        };
        let InstKind::Cast {
            op: CastOp::Bitcast,
            v: from,
        } = inst.kind
        else {
            return v;
        };
        let params = parts.params(f).unwrap_or_default();
        let from_ty = body.value_ty(&parts.consts, params, from);
        if from_ty != Some(inst.ty) {
            return v;
        }
        v = from;
    }
    v
}

/// The recursive calls of member bodies of component `c`: each call to a member's enter marker,
/// and each call through a pointer of a type some of its members have, which may call each of
/// them a table can hold or whose address is `taken`.
fn recursive_calls(
    r: &Recursion,
    parts: &ModuleParts,
    c: usize,
    taken: &BTreeMap<TypeId, Vec<FuncId>>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Vec<RecursiveCall>, Error> {
    let comp = r.comps.get(c).ok_or_else(|| invariant("component"))?;
    let mut out = Vec::new();
    for &g in &comp.members {
        let body = parts
            .funcs
            .get(g)
            .and_then(|f| f.body.as_ref())
            .ok_or_else(|| invariant("a member without a body"))?;
        for inst in body.insts.values() {
            m.tick(1)?;
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            let callees: Vec<FuncId> = match call.callee {
                Callee::Direct(f) => match r.markers.get(&f) {
                    Some(&Marker::Enter { comp, member }) if comp == c => vec![member],
                    _ => continue,
                },
                Callee::Indirect { fn_ty, .. } => {
                    let words = comp.words.get(&fn_ty).into_iter().flatten().map(|w| w.1);
                    let pointed = taken
                        .get(&fn_ty)
                        .into_iter()
                        .flatten()
                        .copied()
                        .filter(|f| comp.members.binary_search(f).is_ok());
                    let set: BTreeSet<FuncId> = words.chain(pointed).collect();
                    if set.is_empty() {
                        continue;
                    }
                    set.into_iter().collect()
                }
                _ => continue,
            };
            let args: Vec<Value> = call
                .args
                .iter()
                .map(|&a| through_noop(parts, g, body, a))
                .collect();
            hold(
                m,
                held,
                std::mem::size_of::<Value>() * args.len()
                    + std::mem::size_of::<FuncId>() * callees.len()
                    + std::mem::size_of::<RecursiveCall>(),
            )?;
            out.push(RecursiveCall {
                caller: g,
                callees,
                args,
            });
        }
    }
    Ok(out)
}

impl Recursion {
    /// The machine of the functions `shared` of `entry`'s call graph, which has no recursion and
    /// whose longest chain of calls to them has `deep` activations, the entry's included: the
    /// entry's body moves to a function of its own, and the entry calls it and returns. The members
    /// take the other functions they call inlined.
    pub fn shared(
        parts: &mut ModuleParts,
        stubs: &Stubs,
        entry: FuncId,
        (shared, deep): (&[FuncId], u64),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Recursion, Error> {
        let ty = fn_ty(parts, entry)?;
        let (ret, params) = signature(parts, ty)?;
        let whole = {
            let f = (parts.funcs.get(entry)).ok_or_else(|| invariant("entry out of range"))?;
            f.clone()
        };
        let whole = parts.funcs.push(whole, m)?;
        let mut members = shared.to_vec();
        members.push(whole);
        members.sort_unstable();
        hold(m, held, members.len() * std::mem::size_of::<FuncId>() * 8)?;
        let mut r = Recursion {
            k: 1,
            others: 0,
            comps: Vec::new(),
            markers: BTreeMap::new(),
            regions: Vec::new(),
            groups: BTreeMap::new(),
            enters: BTreeMap::new(),
            passing: Passing::default(),
        };
        let mut enter = BTreeMap::new();
        for &member in &members {
            let marker = declare(parts, (b"shared enter", fn_ty(parts, member)?), m)?;
            r.markers.insert(marker, Marker::Enter { comp: 0, member });
            r.passing.calls.insert(marker, (vec![member], 0));
            enter.insert(member, marker);
        }
        // The entry: the call of its own body, then the return.
        let mut body = Body::default();
        let args: Vec<Value> = (0..params.len())
            .map(|i| u32::try_from(i).map(|i| Value::Arg(crate::ir::ArgIdx::new(i))))
            .collect::<Result<_, _>>()
            .map_err(|_| invariant("params"))?;
        let marker = *(enter.get(&whole)).ok_or_else(|| invariant("a member without a marker"))?;
        let start = body.next_inst()?;
        let kind = InstKind::call(Callee::Direct(marker), args);
        let called = body.push_inst(Inst { ty: ret, kind }, m)?;
        let void = parts.types.intern(Type::Void, m)?;
        let kind = InstKind::Ret((ret != void).then_some(Value::Inst(called)));
        body.push_inst(Inst { ty: void, kind }, m)?;
        body.push_block(start, None, m)?;
        (parts.funcs.get_mut(entry))
            .ok_or_else(|| invariant("entry out of range"))?
            .set_body(body, m);
        let defined: Vec<FuncId> = (parts.funcs.iter())
            .filter(|(_, f)| f.body.is_some())
            .map(|(f, _)| f)
            .collect();
        redirect(parts, stubs, &defined, &enter, m)?;
        // Every call of a member is its marker's now, so inlining ends there.
        for &f in &members {
            let inlined = inline::inline(
                &parts.funcs,
                (&parts.types, &parts.symbols),
                &mut parts.consts,
                f,
                m,
            )?;
            if let Some(body) = inlined {
                (parts.funcs.get_mut(f))
                    .ok_or_else(|| invariant("a member out of range"))?
                    .set_body(body, m);
            }
        }
        r.comps.push(Component {
            members,
            calls: Vec::new(),
            words: BTreeMap::new(),
            shares: Some((whole, deep)),
        });
        let calls = recursive_calls(&r, parts, 0, &BTreeMap::new(), m, held)?;
        if let Some(comp) = r.comps.first_mut() {
            comp.calls = calls;
        }
        Ok(r)
    }

    /// The member of region `r`'s component that is the entry's own body, where its functions are
    /// shared and not recursive.
    fn sharing(&self, r: usize) -> Option<FuncId> {
        let region = self.regions.get(r)?;
        self.comps.get(region.comp)?.shares.map(|(whole, _)| whole)
    }

    /// The dispatch markers devirtualization calls for the members a table can hold.
    pub fn groups(&self) -> &BTreeMap<FuncId, FuncId> {
        &self.groups
    }

    /// The enter marker devirtualization calls for a call through a member's constant address.
    pub fn enters(&self) -> &BTreeMap<FuncId, FuncId> {
        &self.enters
    }

    /// How a function pointer or a table that differs between activations is passed.
    pub fn passing(&self) -> &Passing {
        &self.passing
    }

    /// The entry's call stack once a region has one: the `maxCallStackDepth` the stacks are
    /// sized for, at least 1.
    pub fn call_stack(&self) -> Option<CallStack> {
        let recursive = |r: &Region| self.comps.get(r.comp).is_some_and(|c| c.shares.is_none());
        (self.regions.iter().any(recursive)).then_some(CallStack {
            depth: self.k.max(1),
        })
    }

    /// The marker `kind` calls directly, if it calls one.
    fn marker(&self, kind: &InstKind) -> Option<(FuncId, Marker)> {
        let InstKind::Call(call) = kind else {
            return None;
        };
        let Callee::Direct(f) = call.callee else {
            return None;
        };
        self.markers.get(&f).map(|&k| (f, k))
    }

    /// Per block of `body`, the region and member whose copy holds it: the blocks each head
    /// reaches. Copies are unreached and reach no other copy until assembly.
    fn owners(
        &self,
        body: &Body,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Vec<Option<(usize, FuncId)>>, Error> {
        let mut owner = filled(m, held, body.blocks.len(), None)?;
        let mut stack = Vec::new();
        for (b, block) in body.blocks.iter() {
            m.tick(1)?;
            let Some(first) = body.insts.get(block.start) else {
                continue;
            };
            let Some((_, Marker::Head { region, member })) = self.marker(&first.kind) else {
                continue;
            };
            stack.push(b);
            while let Some(x) = stack.pop() {
                match owner.get(x.index()).copied().flatten() {
                    Some(o) if o == (region, member) => continue,
                    Some(_) => return Err(invariant("two copies reach one block")),
                    None => {}
                }
                if let Some(slot) = owner.get_mut(x.index()) {
                    *slot = Some((region, member));
                }
                for s in body.successors(x) {
                    m.tick(1)?;
                    stack.push(s);
                }
            }
        }
        Ok(owner)
    }

    /// `body` without the blocks neither the entry nor a copy's head reaches: what followed the
    /// call of a function that never returns. A call there would be one more root, in each copy it
    /// gets again, and the PHIs of a copy would name blocks the copy does not hold.
    pub fn reached(&self, body: Body, m: &mut Meter) -> Result<Body, Error> {
        let kept = scoped(m, |m, held| {
            let owner = self.owners(&body, m, held)?;
            let mut edit = BodyEdit::keep_all(&body, m, held)?;
            for (keep, owner) in edit.keep.iter_mut().zip(&owner) {
                *keep = owner.is_some();
            }
            let mut stack = vec![BlockId::new(0)];
            while let Some(b) = stack.pop() {
                m.tick(1)?;
                if let Some(keep) = edit.keep.get_mut(b.index()).filter(|keep| !**keep) {
                    *keep = true;
                    stack.extend(body.successors(b));
                }
            }
            if edit.keep.iter().all(|&keep| keep) {
                return Ok(None);
            }
            let runs = |b: BlockId| edit.keep.get(b.index()).copied().unwrap_or(false);
            let mut phis = BTreeMap::new();
            for b in body.blocks.ids().filter(|&b| runs(b)) {
                for (i, inst) in body.block_insts(b) {
                    m.tick(1)?;
                    let InstKind::Phi { incoming, fmf } = &inst.kind else {
                        break;
                    };
                    if incoming.iter().any(|&(_, from)| !runs(from)) {
                        let live = incoming.iter().copied().filter(|&(_, from)| runs(from));
                        let (incoming, fmf) = (live.collect(), *fmf);
                        let kind = InstKind::Phi { incoming, fmf };
                        let size = std::mem::size_of::<(InstId, InstKind)>();
                        hold(m, held, size + kind.heap_bytes())?;
                        phis.insert(i, kind);
                    }
                }
            }
            edit.rewrite = phis;
            rebuilt(&body, &edit, &|c| c, m).map(Some)
        })?;
        Ok(match kept {
            Some(kept) => {
                body.release(m);
                kept
            }
            None => body,
        })
    }

    /// Give each root of `body` a region and append its copies (step 2 of the module docs):
    /// `None` when no root is new.
    pub fn islands(
        &mut self,
        body: &Body,
        parts: &mut ModuleParts,
        (entry_params, emap): (&[TypeId], &[ConstId]),
        m: &mut Meter,
    ) -> Result<Option<Body>, Error> {
        scoped(m, |m, held| {
            self.islands_in(body, parts, (entry_params, emap), m, held)
        })
    }

    fn islands_in(
        &mut self,
        body: &Body,
        parts: &mut ModuleParts,
        (entry_params, emap): (&[TypeId], &[ConstId]),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<Body>, Error> {
        let owner = self.owners(body, m, held)?;
        let mut roots = Vec::new();
        for (b, block) in body.blocks.iter() {
            for i in block.inst_ids() {
                m.tick(1)?;
                let Some(inst) = body.insts.get(i) else {
                    continue;
                };
                let comp = match self.marker(&inst.kind) {
                    Some((_, Marker::Enter { comp, .. } | Marker::Dispatch { comp, .. })) => comp,
                    _ => continue,
                };
                let inside = owner
                    .get(b.index())
                    .copied()
                    .flatten()
                    .and_then(|(region, _)| self.regions.get(region))
                    .is_some_and(|r| r.comp == comp);
                if !inside {
                    roots.push(i);
                }
            }
        }
        if roots.is_empty() {
            return Ok(None);
        }
        // The body, then each root's copies.
        let mut out = Body::default();
        for inst in body.insts.values() {
            out.push_inst(inst.clone(), m)?;
        }
        for block in body.blocks.values() {
            out.blocks.push(*block, m)?;
        }
        for i in roots {
            let (marker, kind) = self
                .marker(&body.insts.get(i).ok_or_else(|| invariant("root"))?.kind)
                .ok_or_else(|| invariant("a root that is no marker call"))?;
            let comp = match kind {
                Marker::Enter { comp, .. } | Marker::Dispatch { comp, .. } => comp,
                _ => return Err(invariant("a root that is no recursive call")),
            };
            let region = self.regions.len();
            self.regions.push(Region { comp, root: kind });
            let ty = fn_ty(parts, marker)?;
            let root = declare(parts, (b"recursion root", ty), m)?;
            self.markers.insert(root, Marker::Root { region });
            if let Some(called) = self.passing.calls.get(&marker).cloned() {
                self.passing.calls.insert(root, called);
            }
            let args: Vec<Value> = match out.insts.get(i).map(|i| &i.kind) {
                Some(InstKind::Call(call)) => match kind {
                    Marker::Dispatch { .. } => call.args.iter().skip(1).copied().collect(),
                    _ => call.args.to_vec(),
                },
                _ => return Err(invariant("a root that is no call")),
            };
            if let Some(InstKind::Call(call)) = out.insts.get_mut(i).map(|i| &mut i.kind) {
                call.callee = Callee::Direct(root);
            }
            // A root argument defined outside every copy holds in every activation.
            let available = |v: Value| match v {
                Value::Inst(x) => {
                    let b = body.block_of(x);
                    b.is_some_and(|b| owner.get(b.index()).copied().flatten().is_none())
                }
                Value::Arg(_) | Value::Const(_) => true,
            };
            let c = self.comps.get(comp).ok_or_else(|| invariant("component"))?;
            let members = c.members.clone();
            let entered = match kind {
                Marker::Dispatch { ty, .. } => c
                    .words
                    .get(&ty)
                    .into_iter()
                    .flatten()
                    .map(|w| w.1)
                    .collect(),
                Marker::Enter { member, .. } => vec![member],
                _ => return Err(invariant("a root that is no recursive call")),
            };
            let root = (
                entered.as_slice(),
                args.as_slice(),
                &available as &dyn Fn(Value) -> bool,
            );
            let fixed = self.fixed(parts, comp, root, emap, m, held)?;
            for member in members {
                self.copy(&mut out, parts, (region, member), (&fixed, entry_params), m)?;
            }
        }
        Ok(Some(out))
    }

    /// The parameters of component `comp`'s members that hold one value in every activation of
    /// a region whose root enters the members `entered` with `args` (`available` says which of
    /// them every activation can read), with that value: one of the root's, or a constant every
    /// call that reaches the parameter passes. It is the greatest fixpoint over the component's
    /// recursive calls: a call passes a constant (as the entry's erased body has it, through
    /// `emap`), its caller's own parameter, which holds what that one does, or anything else, which
    /// varies.
    fn fixed(
        &self,
        parts: &ModuleParts,
        comp: usize,
        (entered, args, available): (&[FuncId], &[Value], &dyn Fn(Value) -> bool),
        emap: &[ConstId],
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<BTreeMap<(FuncId, u32), Value>, Error> {
        let c = self.comps.get(comp).ok_or_else(|| invariant("component"))?;
        let arity = |f: FuncId| -> Result<u32, Error> {
            let (_, params) = signature(parts, fn_ty(parts, f)?)?;
            u32::try_from(params.len()).map_err(|_| invariant("params"))
        };
        let mut state: BTreeMap<(FuncId, u32), Held> = BTreeMap::new();
        for &f in &c.members {
            for i in 0..arity(f)? {
                state.insert((f, i), Held::Unknown);
            }
        }
        hold(
            m,
            held,
            state.len() * std::mem::size_of::<((FuncId, u32), Held)>() * 2,
        )?;
        for &f in entered {
            for i in 0..arity(f)? {
                m.tick(1)?;
                let given = match args.get(i as usize) {
                    Some(&a) if available(a) => Held::Value(a),
                    _ => Held::Varies,
                };
                if let Some(h) = state.get_mut(&(f, i)) {
                    *h = h.meet(given);
                }
            }
        }
        loop {
            let mut changed = false;
            for call in &c.calls {
                for &f in &call.callees {
                    for i in 0..arity(f)? {
                        m.tick(1)?;
                        let passed = match call.args.get(i as usize) {
                            Some(&Value::Const(k)) => {
                                Held::Value(Value::Const(emap.get(k.index()).copied().unwrap_or(k)))
                            }
                            Some(&Value::Arg(a)) => state
                                .get(&(call.caller, a.raw()))
                                .copied()
                                .unwrap_or(Held::Varies),
                            _ => Held::Varies,
                        };
                        if let Some(h) = state.get_mut(&(f, i)) {
                            let met = h.meet(passed);
                            if met != *h {
                                *h = met;
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Ok(state
            .into_iter()
            .filter_map(|(at, h)| match h {
                Held::Value(v) => Some((at, v)),
                Held::Unknown | Held::Varies => None,
            })
            .collect())
    }

    /// Append to `out` the copy of `member` in `region`, which takes each parameter `fixed`
    /// gives ([`Recursion::fixed`]) as that value.
    fn copy(
        &mut self,
        out: &mut Body,
        parts: &mut ModuleParts,
        (region, member): (usize, FuncId),
        (fixed, entry_params): (&BTreeMap<(FuncId, u32), Value>, &[TypeId]),
        m: &mut Meter,
    ) -> Result<(), Error> {
        let ty = fn_ty(parts, member)?;
        let (ret, params) = signature(parts, ty)?;
        let void = parts.types.intern(Type::Void, m)?;
        let unit = parts.types.function(void, &[], m)?;
        let head = declare(parts, (b"recursion head", unit), m)?;
        self.markers.insert(head, Marker::Head { region, member });
        let returned: &[TypeId] = if ret == void { &[] } else { &[ret] };
        let ret_ty = parts.types.function(void, returned, m)?;
        let ret_marker = declare(parts, (b"recursion return", ret_ty), m)?;
        self.markers
            .insert(ret_marker, Marker::Ret { region, member });
        let i32t = parts.types.intern(Type::Int(32), m)?;
        let i64t = parts.types.intern(Type::Int(64), m)?;
        let words = [
            (AddrSpace::Thread, parts.types.function(i32t, &[], m)?),
            (AddrSpace::Device, parts.types.function(i64t, &[], m)?),
        ];
        // The value of each parameter that holds one in every activation.
        let mut given = Vec::with_capacity(params.len());
        for (j, &pty) in params.iter().enumerate() {
            let index = u32::try_from(j).map_err(|_| invariant("params"))?;
            given.push(
                fixed
                    .get(&(member, index))
                    .copied()
                    .filter(|&a| out.value_ty(&parts.consts, entry_params, a) == Some(pty)),
            );
        }
        // The head block: the head marker, each parameter the root does not give, then a branch
        // to the copy's entry.
        let first_inst = out.next_inst()?;
        let first_block = u32::try_from(out.blocks.len()).map_err(|_| invariant("ids"))?;
        out.push_inst(
            Inst {
                ty: void,
                kind: InstKind::call(Callee::Direct(head), []),
            },
            m,
        )?;
        let mut param_values = Vec::with_capacity(params.len());
        for (j, (&pty, given)) in params.iter().zip(given).enumerate() {
            let index = u32::try_from(j).map_err(|_| invariant("params"))?;
            match given {
                Some(a) => param_values.push(a),
                None => {
                    let pty_fn = parts.types.function(pty, &[], m)?;
                    let marker = declare(parts, (b"recursion parameter", pty_fn), m)?;
                    let param = |word| Marker::Param {
                        region,
                        member,
                        index,
                        word,
                    };
                    self.markers.insert(marker, param(false));
                    let word = match parts.types.get(pty) {
                        Some(Type::Ptr { space }) => words.iter().find(|(s, _)| s == space),
                        _ => None,
                    };
                    if let Some(&(_, ty)) = word {
                        let word = declare(parts, (b"recursion parameter word", ty), m)?;
                        self.markers.insert(word, param(true));
                        self.passing.words.insert(marker, word);
                        self.passing.params.insert(word, (member, index));
                    }
                    let v = out.push_inst(
                        Inst {
                            ty: pty,
                            kind: InstKind::call(Callee::Direct(marker), []),
                        },
                        m,
                    )?;
                    param_values.push(Value::Inst(v));
                }
            }
        }
        let src = parts
            .funcs
            .get(member)
            .and_then(|f| f.body.as_ref())
            .ok_or_else(|| invariant("a member without a body"))?;
        let block0 = first_block + 1;
        out.push_inst(
            Inst {
                ty: void,
                kind: InstKind::Br {
                    dest: BlockId::new(block0),
                    hints: None,
                },
            },
            m,
        )?;
        out.push_block(first_inst, None, m)?;
        // The member's blocks. Each `ret` is two instructions, so ids are laid out first.
        let mut new_id = Vec::with_capacity(src.insts.len());
        let mut next = u32::try_from(out.insts.len()).map_err(|_| invariant("ids"))?;
        for inst in src.insts.values() {
            m.tick(1)?;
            new_id.push(next);
            next += if matches!(inst.kind, InstKind::Ret(_)) {
                2
            } else {
                1
            };
        }
        m.charge(new_id.len() * std::mem::size_of::<u32>())?;
        let map = |v: Value| -> Result<Value, Error> {
            Ok(match v {
                Value::Arg(a) => *param_values
                    .get(a.index())
                    .ok_or_else(|| invariant("a parameter out of range"))?,
                Value::Inst(i) => Value::Inst(InstId::new(
                    *new_id
                        .get(i.index())
                        .ok_or_else(|| invariant("an instruction out of range"))?,
                )),
                Value::Const(_) => v,
            })
        };
        let shift = |b: BlockId| BlockId::new(b.raw() + block0);
        for block in src.blocks.values() {
            let start = out.next_inst()?;
            for i in block.inst_ids() {
                let inst = src.insts.get(i).ok_or_else(|| invariant("instruction"))?;
                let mut kind = inst.kind.clone();
                kind.try_map_values(map)?;
                if let InstKind::Phi { incoming, .. } = &mut kind {
                    for (_, b) in incoming.iter_mut() {
                        *b = shift(*b);
                    }
                }
                kind.try_map_successors(|b| Ok::<_, Error>(shift(b)))?;
                if let InstKind::Ret(v) = kind {
                    let args: Box<[Value]> = v.into_iter().collect();
                    out.push_inst(
                        Inst {
                            ty: void,
                            kind: InstKind::call(Callee::Direct(ret_marker), args),
                        },
                        m,
                    )?;
                    out.push_inst(
                        Inst {
                            ty: void,
                            kind: InstKind::Unreachable,
                        },
                        m,
                    )?;
                } else {
                    out.push_inst(Inst { ty: inst.ty, kind }, m)?;
                }
            }
            out.push_block(start, block.name, m)?;
        }
        m.release(new_id.len() * std::mem::size_of::<u32>());
        Ok(())
    }
}

/// A region's stack: of one member's activations, or of every one's.
#[derive(Clone)]
struct Stack {
    /// The activations it holds ([`frames`]), at least 1.
    frames: u64,
    /// The frame's fields after the call site's number: the copy's allocas and stored values.
    fields: Vec<TypeId>,
    /// `[frames x {i32, fields...}]`.
    ty: TypeId,
}

/// What assembly keeps of one region: its stacks and the places its copies' markers name.
struct Machine {
    /// Its stacks: one, or each member's.
    stacks: Vec<Stack>,
    /// The position of each member's stack where each has one.
    of: BTreeMap<FuncId, usize>,
    /// The fields of each type, which shared functions take for their values: a frame holds one
    /// function's at a time.
    shared: BTreeMap<TypeId, Vec<u32>>,
    /// The variables of shared functions, which have one activation at a time: their allocas and
    /// the pointers they store.
    cells: Vec<TypeId>,
    /// Each member's head block.
    heads: BTreeMap<FuncId, BlockId>,
    /// Each parameter marker call, by member and position.
    params: BTreeMap<(FuncId, u32), InstId>,
    /// The recursive call sites, numbered by position.
    calls: Vec<InstId>,
}

impl Machine {
    /// The position of `member`'s stack.
    fn stack_of(&self, member: FuncId) -> usize {
        self.of.get(&member).copied().unwrap_or(0)
    }

    fn stack(&mut self, at: usize) -> Result<&mut Stack, Error> {
        (self.stacks.get_mut(at)).ok_or_else(|| invariant("a member without a stack"))
    }

    /// The fields of the frames of `member`'s stack.
    fn fields(&mut self, member: FuncId) -> Result<&mut Vec<TypeId>, Error> {
        let at = self.stack_of(member);
        Ok(&mut self.stack(at)?.fields)
    }

    /// The number by which a member with a stack of its own returns to the root: no call site's.
    fn root_number(&self) -> u64 {
        self.calls.len() as u64
    }
}

/// How a copy's value is reached at a use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    /// Stored to frame field `field` after its definition, loaded at each use.
    Slot(u32),
    /// An `alloca` of the copy: frame field `field`'s address.
    Alloca(u32),
    /// A pointer a shared function stores to variable `cell`, loaded at each use.
    Cell(u32),
    /// An `alloca` of a shared function: variable `cell`'s address.
    Var(u32),
    /// An address computed again at each use from an `alloca` of the copy or a value defined
    /// outside it.
    Remat,
}

/// The scalar types and constants assembly emits with.
struct Words {
    void: TypeId,
    i1: TypeId,
    i32: TypeId,
    i64: TypeId,
    ptr: TypeId,
    zero: Value,
    one: Value,
}

impl Words {
    fn new(parts: &mut ModuleParts, m: &mut Meter) -> Result<Words, Error> {
        let void = parts.types.intern(Type::Void, m)?;
        let i1 = parts.types.intern(Type::Int(1), m)?;
        let i32 = parts.types.intern(Type::Int(32), m)?;
        let i64 = parts.types.intern(Type::Int(64), m)?;
        let ptr = parts.types.intern(
            Type::Ptr {
                space: AddrSpace::Thread,
            },
            m,
        )?;
        let zero = int(parts, i32, 0, m)?;
        let one = int(parts, i32, 1, m)?;
        Ok(Words {
            void,
            i1,
            i32,
            i64,
            ptr,
            zero,
            one,
        })
    }
}

/// The zero of type `ty` (the result of a call past the stack's capacity, or of a read through a
/// null pointer).
pub(super) fn zero_of(parts: &mut ModuleParts, ty: TypeId, m: &mut Meter) -> Result<Value, Error> {
    let c = parts.consts.intern(
        Constant {
            ty,
            value: Const::Null,
        },
        m,
    )?;
    Ok(Value::Const(c))
}

/// The bytes of a frame of a call site's number (an `i32`) and the slots `slots`: as the frame's
/// struct lays them out, in their order, and packed as Metal's frame is, the largest alignment
/// first, so that only the end is padded, to the largest alignment. A `[3 x [2 x <4 x i32>]]` array
/// kept beside a word is 112 bytes packed, as Metal reserves it, and 128 in order.
fn frame_bytes(parts: &ModuleParts, slots: &[TypeId], m: &mut Meter) -> Result<(u64, u64), Error> {
    let before = m.ledger();
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m);
    let bytes = layouts.and_then(|l| {
        let mut fields = Vec::with_capacity(slots.len() + 1);
        fields.push((4u64, 4u64));
        for &t in slots {
            let a = l
                .abi_align(t)
                .ok_or_else(|| invariant("a frame slot without a size"))?;
            let size = l
                .alloc_size(t)
                .ok_or_else(|| invariant("a frame slot without a size"))?;
            fields.push((a.max(1), size));
        }
        let end = |fields: &[(u64, u64)]| {
            let (mut end, mut align) = (0u64, 1u64);
            for &(a, size) in fields {
                end = end.div_ceil(a).saturating_mul(a).saturating_add(size);
                align = align.max(a);
            }
            end.div_ceil(align).saturating_mul(align)
        };
        let ordered = end(&fields);
        fields.sort_by_key(|f| std::cmp::Reverse(f.0));
        Ok((ordered, end(&fields)))
    });
    let spent = usize::try_from(m.ledger().saturating_sub(before)).unwrap_or(usize::MAX);
    m.release(spent);
    bytes
}

impl Recursion {
    /// Make each region its machine (step 3 of the module docs). `body` is returned when there
    /// is no region.
    pub fn assemble(
        &self,
        body: Body,
        parts: &mut ModuleParts,
        functions: (&Stubs, &FunctionWords),
        m: &mut Meter,
    ) -> Result<Body, Error> {
        if self.regions.is_empty() {
            return Ok(body);
        }
        let out = scoped(m, |m, held| {
            self.assemble_in(&body, parts, functions, m, held)
        });
        body.release(m);
        out
    }

    /// Give the stacks of `mc` their frames, `own` the members' reserved frames and `linked` the
    /// pipeline's linked frames: each member its own stack where those are smaller together than one of
    /// frames that hold any member's fields, and that one otherwise. Returns how far each member's
    /// fields go up in it.
    fn stacks(
        &self,
        parts: &ModuleParts,
        mc: &mut Machine,
        own: &[u64],
        linked: u64,
        m: &mut Meter,
    ) -> Result<BTreeMap<FuncId, u32>, Error> {
        let smallest = own.iter().copied().min().unwrap_or(0);
        let largest = own.iter().copied().max().unwrap_or(0);
        // What Metal reserves with every member's frame as large as the largest.
        let most = (own.iter()).fold(linked, |sum, &b| sum.saturating_add(largest - b));
        let every = frames(self.k, linked, smallest);
        let (mut apart, mut fields) = (0u64, Vec::new());
        let mut shifts = BTreeMap::new();
        for ((&member, &at), &own) in mc.of.iter().zip(own) {
            let stack = (mc.stacks.get_mut(at)).ok_or_else(|| invariant("a member's stack"))?;
            stack.frames = frames(self.k, most, own).min(every);
            let (bytes, _) = frame_bytes(parts, &stack.fields, m)?;
            apart = apart.saturating_add(stack.frames.saturating_mul(bytes));
            shifts.insert(member, position(&fields).map_or(0, |last| last + 1));
            fields.extend(stack.fields.iter().copied());
        }
        let (bytes, _) = frame_bytes(parts, &fields, m)?;
        if apart < every.saturating_mul(bytes) {
            return Ok(BTreeMap::new());
        }
        mc.of.clear();
        mc.stacks = vec![Stack {
            frames: every,
            fields,
            ty: TypeId::new(0),
        }];
        Ok(shifts)
    }

    fn assemble_in(
        &self,
        body: &Body,
        parts: &mut ModuleParts,
        functions: (&Stubs, &FunctionWords),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Body, Error> {
        let owner = self.owners(body, m, held)?;
        let mut inst_block: Vec<BlockId> = filled(m, held, body.insts.len(), BlockId::new(0))?;
        for (b, block) in body.blocks.iter() {
            for i in block.inst_ids() {
                if let Some(slot) = inst_block.get_mut(i.index()) {
                    *slot = b;
                }
            }
        }
        let island = |i: InstId| {
            inst_block
                .get(i.index())
                .and_then(|b| owner.get(b.index()).copied().flatten())
        };
        // The places each region's markers name.
        let mut machines: Vec<Machine> = Vec::with_capacity(self.regions.len());
        for region in &self.regions {
            let comp = (self.comps.get(region.comp)).ok_or_else(|| invariant("component"))?;
            let of: BTreeMap<FuncId, usize> = match comp.shares {
                Some(_) => BTreeMap::new(),
                None => comp.members.iter().copied().zip(0..).collect(),
            };
            let stack = Stack {
                frames: 0,
                fields: Vec::new(),
                ty: TypeId::new(0),
            };
            machines.push(Machine {
                stacks: vec![stack; of.len().max(1)],
                of,
                shared: BTreeMap::new(),
                cells: Vec::new(),
                heads: BTreeMap::new(),
                params: BTreeMap::new(),
                calls: Vec::new(),
            });
        }
        for (b, block) in body.blocks.iter() {
            for i in block.inst_ids() {
                m.tick(1)?;
                let Some(inst) = body.insts.get(i) else {
                    continue;
                };
                match self.marker(&inst.kind).map(|(_, k)| k) {
                    Some(Marker::Head { region, member }) => {
                        if let Some(mc) = machines.get_mut(region) {
                            mc.heads.insert(member, b);
                        }
                    }
                    Some(Marker::Param {
                        region,
                        member,
                        index,
                        ..
                    }) => {
                        if let Some(mc) = machines.get_mut(region) {
                            mc.params.insert((member, index), i);
                        }
                    }
                    Some(Marker::Enter { comp, .. } | Marker::Dispatch { comp, .. }) => {
                        let (region, _) = island(i).ok_or_else(|| invariant("a root left"))?;
                        let mc = machines
                            .get_mut(region)
                            .ok_or_else(|| invariant("region"))?;
                        if self.regions.get(region).map(|r| r.comp) != Some(comp) {
                            return Err(invariant("a root left"));
                        }
                        mc.calls.push(i);
                    }
                    _ => {}
                }
            }
        }
        // How each copy's values are reached, and its frame.
        let mut reach: BTreeMap<InstId, Reach> = BTreeMap::new();
        let mut copies: BTreeMap<(usize, FuncId), Vec<BlockId>> = BTreeMap::new();
        for (b, o) in owner.iter().enumerate() {
            if let Some(o) = o {
                let b = BlockId::from_index(b).ok_or_else(|| invariant("block"))?;
                copies.entry(*o).or_default().push(b);
            }
        }
        // Each member's own frame, Metal's for it: its call site's number and its copy's slots,
        // reserved (the largest over its copies).
        let mut own: BTreeMap<FuncId, u64> = BTreeMap::new();
        for (&(region, member), blocks) in &copies {
            let mc = machines
                .get_mut(region)
                .ok_or_else(|| invariant("region"))?;
            let start = mc.fields(member)?.len();
            self.analyze(body, parts, blocks, mc, &mut reach, &island, m, held)?;
            let slots = (mc.fields(member)?.get(start..)).ok_or_else(|| invariant("fields"))?;
            let bytes = reserved(frame_bytes(parts, slots, m)?.1);
            let r = own.entry(member).or_default();
            *r = (*r).max(bytes);
        }
        let recursive = (0..self.regions.len()).any(|r| self.sharing(r).is_none());
        let linked = own.values().fold(self.others, |s, &b| s.saturating_add(b));
        if recursive {
            metal_stack(self.k, linked)?;
        }
        let w = Words::new(parts, m)?;
        // Of each region, how far a member's fields go up in the frame of a stack it shares.
        let mut shifts: Vec<BTreeMap<FuncId, u32>> = Vec::with_capacity(machines.len());
        for (mc, region) in machines.iter_mut().zip(&self.regions) {
            let comp = (self.comps.get(region.comp)).ok_or_else(|| invariant("component"))?;
            let own_of = |f: &FuncId| {
                (own.get(f).copied()).ok_or_else(|| invariant("a component without a copy"))
            };
            shifts.push(match comp.shares {
                Some((_, deep)) => {
                    mc.stack(0)?.frames = deep;
                    BTreeMap::new()
                }
                None => {
                    let own: Result<Vec<u64>, Error> = comp.members.iter().map(own_of).collect();
                    self.stacks(parts, mc, &own?, linked, m)?
                }
            });
            for stack in &mut mc.stacks {
                let mut fields = Vec::with_capacity(stack.fields.len() + 1);
                fields.push(w.i32);
                fields.extend(stack.fields.iter().copied());
                let frame = parts.types.intern(
                    Type::Struct {
                        fields: fields.into_boxed_slice(),
                        packed: false,
                        name: None,
                    },
                    m,
                )?;
                let array = Type::Array {
                    elem: frame,
                    len: stack.frames,
                };
                stack.ty = parts.types.intern(array, m)?;
            }
        }
        for (x, reach) in &mut reach {
            let shift = island(*x).and_then(|(r, member)| shifts.get(r)?.get(&member));
            if let (Some(shift), Reach::Slot(f) | Reach::Alloca(f)) = (shift, reach) {
                *f += shift;
            }
        }
        let given = (machines.as_slice(), &reach, owner.as_slice(), &w, functions);
        self.emit(body, parts, given, m, held)
    }
}

impl Recursion {
    /// The liveness of one copy, the blocks `blocks` of `mc`'s region: its allocas, the
    /// addresses computed again at each use, and the values a recursive call separates from a
    /// use, which `reach` gets as frame fields of `mc`.
    fn analyze(
        &self,
        body: &Body,
        parts: &mut ModuleParts,
        blocks: &[BlockId],
        mc: &mut Machine,
        reach: &mut BTreeMap<InstId, Reach>,
        island: &dyn Fn(InstId) -> Option<(usize, FuncId)>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let first = blocks.first().ok_or_else(|| invariant("an empty copy"))?;
        let copy = body
            .blocks
            .get(*first)
            .and_then(|b| island(b.start))
            .ok_or_else(|| invariant("a copy's block"))?;
        let mine = |v: Value| match v {
            Value::Inst(x) if island(x) == Some(copy) => Some(x),
            _ => None,
        };
        let calls: BTreeSet<InstId> = mc.calls.iter().copied().collect();
        let shares = self.sharing(copy.0).is_some();
        // Allocas and addresses: a chain of `getelementptr`, `bitcast`, and `addrspacecast`
        // pointers down to an alloca of the copy or a value outside it.
        let mut remat: BTreeMap<InstId, bool> = BTreeMap::new();
        for &b in blocks {
            for x in body.blocks.get(b).into_iter().flat_map(|b| b.inst_ids()) {
                m.tick(1)?;
                if remat.contains_key(&x) {
                    continue;
                }
                let mut chain = Vec::new();
                let mut at = Value::Inst(x);
                let found = loop {
                    let Some(c) = mine(at) else { break true };
                    if let Some(&r) = remat.get(&c) {
                        break r;
                    }
                    let inst = body.insts.get(c).ok_or_else(|| invariant("instruction"))?;
                    chain.push(c);
                    let ptr = matches!(parts.types.get(inst.ty), Some(Type::Ptr { .. }));
                    match &inst.kind {
                        InstKind::Alloca { .. } => break true,
                        InstKind::Gep { base, .. } if ptr => at = *base,
                        InstKind::Cast {
                            op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                            v,
                        } if ptr => at = *v,
                        _ => break false,
                    }
                    if chain.len() > body.insts.len() {
                        return Err(invariant("an address chain without an end"));
                    }
                };
                hold(
                    m,
                    held,
                    chain.len() * std::mem::size_of::<(InstId, bool)>() * 2,
                )?;
                for c in chain {
                    remat.insert(c, found);
                }
            }
        }
        // The copy's values a use may need: its other non-`void` results, densely numbered.
        let mut index: BTreeMap<InstId, u32> = BTreeMap::new();
        let mut values: Vec<InstId> = Vec::new();
        for &b in blocks {
            for x in body.blocks.get(b).into_iter().flat_map(|b| b.inst_ids()) {
                let inst = body.insts.get(x).ok_or_else(|| invariant("instruction"))?;
                if let InstKind::Alloca { ty, count, .. } = &inst.kind {
                    let n = match count {
                        Value::Const(c) => match parts.consts.get(*c).map(|k| &k.value) {
                            Some(Const::Int(n)) => *n,
                            _ => return Err(dynamic_alloca()),
                        },
                        _ => return Err(dynamic_alloca()),
                    };
                    let field = if n == 1 {
                        *ty
                    } else {
                        parts.types.intern(Type::Array { elem: *ty, len: n }, m)?
                    };
                    reach.insert(
                        x,
                        if shares {
                            mc.cells.push(field);
                            Reach::Var(position(&mc.cells)?)
                        } else {
                            let fields = mc.fields(copy.1)?;
                            fields.push(field);
                            Reach::Alloca(position(fields)? + 1)
                        },
                    );
                    continue;
                }
                if remat.get(&x) == Some(&true) {
                    reach.insert(x, Reach::Remat);
                    continue;
                }
                if matches!(parts.types.get(inst.ty), Some(Type::Void)) {
                    continue;
                }
                let n = u32::try_from(values.len()).map_err(|_| invariant("values"))?;
                index.insert(x, n);
                values.push(x);
            }
        }
        let bytes = values.len() * std::mem::size_of::<(InstId, u32)>() * 3;
        hold(m, held, bytes)?;
        // The values a use at an operand in segment `s` needs, noted in `out`: the value, or an
        // address's indices.
        let effective = |v: Value, s: usize, out: &mut Vec<(u32, usize)>| {
            let mut v = v;
            for _ in 0..=body.insts.len() {
                let Some(x) = mine(v) else { return };
                if let Some(&n) = index.get(&x) {
                    out.push((n, s));
                    return;
                }
                match body.insts.get(x).map(|i| &i.kind) {
                    Some(InstKind::Gep { base, indices, .. }) => {
                        for &i in indices.iter() {
                            if let Some(n) = mine(i).and_then(|i| index.get(&i)) {
                                out.push((*n, s));
                            }
                        }
                        v = *base;
                    }
                    Some(InstKind::Cast { v: from, .. }) => v = *from,
                    _ => return,
                }
            }
        };
        // Segments: each block cut after each recursive call.
        struct Seg {
            block: BlockId,
            /// Ends with a recursive call: its one successor is the next segment.
            call: bool,
        }
        let mut segs: Vec<Seg> = Vec::new();
        let mut first_seg: BTreeMap<BlockId, usize> = BTreeMap::new();
        let mut last_seg: BTreeMap<BlockId, usize> = BTreeMap::new();
        let mut def_seg: Vec<usize> = filled(m, held, values.len(), usize::MAX)?;
        // Each value a use needs, with the use's segment.
        let mut uses: Vec<(u32, usize)> = Vec::new();
        let mut phi_uses: Vec<(BlockId, Value)> = Vec::new();
        for &b in blocks {
            let block = body.blocks.get(b).ok_or_else(|| invariant("block"))?;
            first_seg.insert(b, segs.len());
            segs.push(Seg {
                block: b,
                call: false,
            });
            let mut carried: Option<InstId> = None;
            for x in block.inst_ids() {
                m.tick(1)?;
                let inst = body.insts.get(x).ok_or_else(|| invariant("instruction"))?;
                let s = segs.len() - 1;
                if let Some(c) = carried.take() {
                    if let Some(&n) = index.get(&c) {
                        if let Some(d) = def_seg.get_mut(n as usize) {
                            *d = s;
                        }
                    }
                }
                if let InstKind::Phi { incoming, .. } = &inst.kind {
                    for &(v, p) in incoming.iter() {
                        phi_uses.push((p, v));
                    }
                } else {
                    inst.kind.for_each_value(|v| effective(v, s, &mut uses));
                }
                if calls.contains(&x) {
                    let seg = segs.get_mut(s).ok_or_else(|| invariant("segment"))?;
                    seg.call = true;
                    carried = Some(x);
                    segs.push(Seg {
                        block: b,
                        call: false,
                    });
                } else if let Some(&n) = index.get(&x) {
                    if let Some(d) = def_seg.get_mut(n as usize) {
                        *d = s;
                    }
                }
            }
            if carried.is_some() {
                // A block's terminator follows each of its calls.
                return Err(invariant("a recursive call ends its block"));
            }
            last_seg.insert(b, segs.len() - 1);
        }
        for (p, v) in phi_uses {
            let s = *last_seg
                .get(&p)
                .ok_or_else(|| invariant("a phi's predecessor"))?;
            effective(v, s, &mut uses);
        }
        // A use in its value's own segment follows the definition.
        uses.retain(|&(n, s)| def_seg.get(n as usize) != Some(&s));
        uses.sort_unstable();
        uses.dedup();
        hold(m, held, segs.len().saturating_mul(64))?;
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); segs.len()];
        let mut edge = |from: usize, to: usize| {
            if let Some(p) = preds.get_mut(to) {
                p.push(from);
            }
        };
        for (s, seg) in segs.iter().enumerate() {
            m.tick(1)?;
            if seg.call {
                edge(s, s + 1);
                continue;
            }
            for b in body.successors(seg.block) {
                if let Some(&to) = first_seg.get(&b) {
                    edge(s, to);
                }
            }
        }
        // Per type, the segments each of a shared function's fields holds a value over, one bit a
        // segment.
        let mut taken: BTreeMap<TypeId, Vec<Vec<u64>>> = BTreeMap::new();
        // The values live into a continuation, stored in the frame: those a walk from a use back
        // to the definition takes over a recursive call.
        let mut walked: Vec<u32> = filled(m, held, segs.len(), u32::MAX)?;
        let mut work: Vec<usize> = Vec::new();
        let mut over: Vec<u64> = filled(m, held, segs.len().div_ceil(64), 0)?;
        let mut uses = uses.into_iter().peekable();
        for ((n, &x), &def) in (0u32..).zip(&values).zip(&def_seg) {
            work.clear();
            while let Some((_, s)) = uses.next_if(|&(v, _)| v == n) {
                work.push(s);
            }
            // Of a shared function, every segment the value lives in, for its field.
            over.fill(0);
            let mut lives = |s: usize| {
                if let Some(word) = over.get_mut(s / 64) {
                    *word |= 1 << (s % 64);
                }
            };
            lives(def);
            let mut stored = false;
            while let Some(s) = work.pop() {
                m.tick(1)?;
                match walked.get_mut(s) {
                    Some(w) if *w != n => *w = n,
                    _ => continue,
                }
                lives(s);
                let from = preds.get(s).into_iter().flatten().copied();
                stored |= from.clone().any(|p| segs.get(p).is_some_and(|p| p.call));
                if stored && !shares {
                    break;
                }
                work.extend(from.filter(|&p| p != def));
            }
            if !stored {
                continue;
            }
            let ty = body
                .insts
                .get(x)
                .map(|i| i.ty)
                .ok_or_else(|| invariant("value"))?;
            if shares && matches!(parts.types.get(ty), Some(Type::Ptr { .. })) {
                mc.cells.push(ty);
                reach.insert(x, Reach::Cell(position(&mc.cells)?));
                continue;
            }
            let field = |mc: &mut Machine| {
                let fields = mc.fields(copy.1)?;
                fields.push(ty);
                position(fields).map(|n| n + 1)
            };
            if !shares {
                let f = field(mc)?;
                reach.insert(x, Reach::Slot(f));
                continue;
            }
            // The first field of the type that holds no value where this one lives.
            let fields = taken.entry(ty).or_default();
            m.tick(u32::try_from(fields.len() * over.len()).unwrap_or(u32::MAX))?;
            let free = |held: &Vec<u64>| held.iter().zip(&over).all(|(a, b)| a & b == 0);
            let nth = fields.iter().position(free).unwrap_or(fields.len());
            match fields.get_mut(nth) {
                Some(held) => held.iter_mut().zip(&over).for_each(|(a, b)| *a |= b),
                None => {
                    hold(m, held, std::mem::size_of_val(over.as_slice()))?;
                    fields.push(over.clone());
                }
            }
            let f = match mc.shared.get(&ty).and_then(|f| f.get(nth)) {
                Some(&f) => f,
                None => {
                    let f = field(mc)?;
                    hold(m, held, std::mem::size_of::<(TypeId, u32)>() * 2)?;
                    mc.shared.entry(ty).or_default().push(f);
                    f
                }
            };
            reach.insert(x, Reach::Slot(f));
        }
        Ok(())
    }
}

/// The position of the last of `list`.
fn position(list: &[TypeId]) -> Result<u32, Error> {
    (u32::try_from(list.len()).ok())
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(|| invariant("fields"))
}

/// The refusal of an `alloca` of a dynamic count in a recursive function's copy.
fn dynamic_alloca() -> Error {
    Unsupported::not_implemented(Feature::Recursion).into()
}

/// A region's return blocks for one return type.
#[derive(Clone, Copy)]
struct Rets {
    /// Every return of the type branches here; its PHI (for a non-`void` type) is the value.
    ret: BlockId,
    value: Option<Value>,
    /// Of several members: the PHI of the number of the call each return is of.
    number: Option<Value>,
    /// The block that leads to each call site's continuation, by its number: one stack's at depth
    /// above 0.
    pop: BlockId,
    /// The pop's switch, whose cases are filled last, or of a shared function the number it
    /// returns by: none of the entry's own body, which its root alone calls.
    switch: Option<u32>,
    /// At depth 0, or by the root's number of several members: the root's continuation, filled last.
    /// None of a shared function, whose every caller is in the machine.
    exit: Option<BlockId>,
}

/// Which [`Rets`] a return takes: its region's, of its type, and a shared function's own.
type RetsOf = (usize, TypeId, Option<FuncId>);

/// The variables of one of a region's stacks.
#[derive(Clone, Copy)]
struct At {
    /// The last frame an activation is on: of several members' stacks, all ones for none.
    depth: Value,
    stack: Value,
}

/// What assembly read of the body: each region's machine, how each copy's values are reached, the
/// copy each block is in, the constants it emits with, and the functions' words.
type Given<'a> = (
    &'a [Machine],
    &'a BTreeMap<InstId, Reach>,
    &'a [Option<(usize, FuncId)>],
    &'a Words,
    (&'a Stubs, &'a FunctionWords),
);

/// An argument of a call of a member: its value, and the word it is carried as where a member the
/// call may enter takes its word.
#[derive(Clone, Copy)]
struct Arg {
    value: Value,
    word: Option<Value>,
}

/// The assembly's emission state.
struct Asm<'a> {
    rec: &'a Recursion,
    body: &'a Body,
    machines: &'a [Machine],
    reach: &'a BTreeMap<InstId, Reach>,
    owner: &'a [Option<(usize, FuncId)>],
    w: &'a Words,
    functions: (&'a Stubs, &'a FunctionWords),
    d: Draft,
    /// Old values the machine replaced.
    replace: BTreeMap<u32, Value>,
    /// Per old block, the draft block holding its terminator.
    tail: Vec<BlockId>,
    /// Per region, each of its stacks, with the depth it is at.
    stacks: Vec<Vec<At>>,
    /// Per region, its shared functions' variables: none of a recursion's.
    cells: Vec<Vec<Value>>,
    unreach: Vec<BlockId>,
    rets: BTreeMap<RetsOf, Rets>,
    /// Per number a shared function returns by, its return block and where a number of none goes.
    returning: BTreeMap<u32, (BlockId, BlockId)>,
    /// Per region of more than one shared function, the gate their heads lead to.
    gates: BTreeMap<usize, Gate>,
    /// Each parameter marker's PHI.
    param_phis: BTreeMap<InstId, u32>,
    /// Each parameter marker's PHI's incoming edges, and each return PHI's.
    params: BTreeMap<InstId, Vec<(Value, BlockId)>>,
    returns: BTreeMap<u32, Vec<(Value, BlockId)>>,
    /// Each pop switch's cases.
    cases: BTreeMap<u32, Vec<(u64, BlockId)>>,
    /// Each region's root continuation and its type.
    roots: BTreeMap<usize, (BlockId, TypeId)>,
    /// Per old block, the PHI operands of its successors it computes before its terminator:
    /// `(phi, incoming position, value)`.
    edges: BTreeMap<BlockId, Vec<(InstId, usize, Value)>>,
    segments: Segments,
    doms: &'a DomTree<u32>,
    /// The segment being emitted.
    seg: u32,
    /// Where each value that is stored or computed again has been made, by segment.
    made: BTreeMap<InstId, Vec<(u32, Value)>>,
}

/// The one way into the bodies of a region's shared functions: every call of one leads here, from
/// its function's head, and here it goes on into its body. A body that is called from loops, or
/// from another body, would else be entered beside it, so that the calls' loops had an entry for
/// each function and nested as deep as the calls do.
struct Gate {
    block: BlockId,
    /// The PHI of the function to enter, by position in `ways`.
    to: u32,
    /// Each function's head's last block, and the first of its body.
    ways: Vec<(BlockId, BlockId)>,
    /// Each way's number.
    numbers: Vec<Value>,
    /// Where a number of none goes.
    unreach: BlockId,
    /// Each parameter's PHI, with the way it comes by, its value there, and the zero the PHI
    /// takes from every other.
    params: Vec<(u32, usize, Value, Value)>,
}

/// The copies' blocks cut after each call of a member, and what dominates what among them: a call's
/// continuation is reached from the machine, so nothing before it dominates it.
struct Segments {
    /// Per old block, its first segment: 0, the machine, for a block of no copy.
    first: Vec<u32>,
    /// Per segment, its successors.
    next: Vec<Vec<u32>>,
}

impl Graph for Segments {
    type Node = u32;

    fn node_count(&self) -> usize {
        self.next.len()
    }

    fn entry(&self) -> u32 {
        0
    }

    fn successors(&self, node: u32) -> impl Iterator<Item = u32> + '_ {
        self.next.get(node as usize).into_iter().flatten().copied()
    }
}

/// The places a value was made that a use looks through, the latest first: a bound of the search,
/// past which the use makes the value again.
const MADE_SEARCHED: usize = 32;

impl Recursion {
    /// The segments of `body`'s copies.
    fn segments(
        &self,
        body: &Body,
        owner: &[Option<(usize, FuncId)>],
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Segments, Error> {
        let mut first = filled(m, held, body.blocks.len(), 0u32)?;
        let mut last = filled(m, held, body.blocks.len(), 0u32)?;
        let mut next: Vec<Vec<u32>> = vec![Vec::new()];
        let mut entered = Vec::new();
        for (b, block) in body.blocks.iter() {
            if owner.get(b.index()).copied().flatten().is_none() {
                continue;
            }
            let mut add = |next: &mut Vec<Vec<u32>>, m: &mut Meter| -> Result<u32, Error> {
                let s = u32::try_from(next.len()).map_err(|_| invariant("segments"))?;
                hold(m, held, std::mem::size_of::<(Vec<u32>, [u32; 4])>())?;
                next.push(Vec::new());
                Ok(s)
            };
            let s = add(&mut next, m)?;
            let mut end = s;
            for (k, x) in block.inst_ids().enumerate() {
                m.tick(1)?;
                match body.insts.get(x).and_then(|i| self.marker(&i.kind)) {
                    Some((_, Marker::Head { .. })) if k == 0 => entered.push(s),
                    Some((_, Marker::Enter { .. } | Marker::Dispatch { .. })) => {
                        end = add(&mut next, m)?;
                        entered.push(end);
                    }
                    _ => {}
                }
            }
            for (list, s) in [(&mut first, s), (&mut last, end)] {
                if let Some(slot) = list.get_mut(b.index()) {
                    *slot = s;
                }
            }
        }
        for (b, _) in body.blocks.iter() {
            let from = last.get(b.index()).copied().unwrap_or(0);
            if from == 0 {
                continue;
            }
            for to in body.successors(b) {
                m.tick(1)?;
                let to = first.get(to.index()).copied().unwrap_or(0);
                if let Some(next) = next.get_mut(from as usize).filter(|_| to != 0) {
                    hold(m, held, std::mem::size_of::<u32>())?;
                    next.push(to);
                }
            }
        }
        if let Some(machine) = next.first_mut() {
            *machine = entered;
        }
        Ok(Segments { first, next })
    }

    fn emit(
        &self,
        body: &Body,
        parts: &mut ModuleParts,
        given: Given<'_>,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Body, Error> {
        let segments = self.segments(body, given.2, m, held)?;
        let cfg = Cfg::build(&segments, m)?;
        let doms = DomTree::compute(&cfg, m)?;
        m.release(cfg.ledger_bytes());
        drop(cfg);
        let ledger = doms.ledger_bytes();
        let out = self.emit_in(body, parts, given, (segments, &doms), m, held);
        m.release(ledger);
        out
    }

    fn emit_in(
        &self,
        body: &Body,
        parts: &mut ModuleParts,
        (machines, reach, owner, w, functions): Given<'_>,
        (segments, doms): (Segments, &DomTree<u32>),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Body, Error> {
        let mut insts = Vec::new();
        m.reserve_exact(&mut insts, body.insts.len())?;
        *held += body.insts.len() * std::mem::size_of::<Inst>();
        for inst in body.insts.values() {
            hold(m, held, inst.kind.heap_bytes())?;
            insts.push(inst.clone());
        }
        let mut a = Asm {
            rec: self,
            body,
            machines,
            reach,
            owner,
            w,
            functions,
            d: Draft {
                insts,
                blocks: Vec::new(),
                names: Vec::new(),
            },
            replace: BTreeMap::new(),
            tail: Vec::new(),
            stacks: Vec::new(),
            cells: Vec::new(),
            unreach: Vec::new(),
            rets: BTreeMap::new(),
            returning: BTreeMap::new(),
            gates: BTreeMap::new(),
            param_phis: BTreeMap::new(),
            params: BTreeMap::new(),
            returns: BTreeMap::new(),
            cases: BTreeMap::new(),
            roots: BTreeMap::new(),
            edges: BTreeMap::new(),
            segments,
            doms,
            seg: 0,
            made: BTreeMap::new(),
        };
        for (b, block) in body.blocks.iter() {
            let id = a.d.block(m, held)?;
            if let Some(n) = a.d.names.get_mut(id.index()) {
                *n = block.name;
            }
            a.tail.push(b);
        }
        // Each region's depths and stacks, allocated first in the entry block, and its blocks.
        let mut allocas = Vec::new();
        for (r, mc) in machines.iter().enumerate() {
            let mut alloca = |ty| {
                let kind = InstKind::alloca(ty, w.one, None);
                a.d.make(w.ptr, kind, m, held)
            };
            let comp = self
                .regions
                .get(r)
                .and_then(|g| self.comps.get(g.comp))
                .ok_or_else(|| invariant("component"))?;
            let var = |id: u32| Value::Inst(InstId::new(id));
            let mut cells = Vec::new();
            for &ty in &mc.cells {
                let cell = alloca(ty)?;
                allocas.push(cell);
                cells.push(var(cell));
            }
            let mut stacks = Vec::new();
            for stack in &mc.stacks {
                let (depth, stack) = (alloca(w.i32)?, alloca(stack.ty)?);
                allocas.push(depth);
                allocas.push(stack);
                stacks.push(At {
                    depth: var(depth),
                    stack: var(stack),
                });
            }
            a.stacks.push(stacks);
            a.cells.push(cells);
            let unreach = a.d.block(m, held)?;
            a.d.push(unreach, w.void, InstKind::Unreachable, m, held)?;
            a.unreach.push(unreach);
            if comp.shares.is_some() {
                let block = a.d.block(m, held)?;
                let phi = InstKind::Phi {
                    incoming: Box::new([]),
                    fmf: FastMath::NONE,
                };
                let gate = Gate {
                    block,
                    to: a.d.make(w.i32, phi, m, held)?,
                    ways: Vec::new(),
                    numbers: Vec::new(),
                    unreach,
                    params: Vec::new(),
                };
                a.gates.insert(r, gate);
                for &member in &comp.members {
                    let ty = signature(parts, fn_ty(parts, member)?)?.0;
                    let rets = a.shared_rets(parts, r, (member, ty), m, held)?;
                    a.rets.insert((r, ty, Some(member)), rets);
                }
                continue;
            }
            let mut types = BTreeSet::new();
            for &member in &comp.members {
                types.insert(signature(parts, fn_ty(parts, member)?)?.0);
            }
            for ty in types {
                let rets = a.rets_block(parts, r, ty, m, held)?;
                a.rets.insert((r, ty, None), rets);
            }
        }
        // Each copy's PHI operands that its predecessor computes.
        for (b, block) in body.blocks.iter() {
            if owner.get(b.index()).copied().flatten().is_none() {
                continue;
            }
            for x in block.inst_ids() {
                let Some(InstKind::Phi { incoming, .. }) = body.insts.get(x).map(|i| &i.kind)
                else {
                    continue;
                };
                for (k, &(v, p)) in incoming.iter().enumerate() {
                    if a.needs(v, owner.get(b.index()).copied().flatten()) {
                        hold(m, held, std::mem::size_of::<(InstId, usize, Value)>())?;
                        a.edges.entry(p).or_default().push((x, k, v));
                    }
                }
            }
        }
        for (b, _) in body.blocks.iter() {
            a.block(parts, b, &allocas, m, held)?;
        }
        a.finish(parts, m, held)
    }
}

impl Asm<'_> {
    /// Region `r`'s return blocks for type `ty`.
    fn rets_block(
        &mut self,
        parts: &mut ModuleParts,
        r: usize,
        ty: TypeId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Rets, Error> {
        if self.several(r)? {
            return self.numbered_rets(r, ty, m, held);
        }
        let w = self.w;
        let ret = self.d.block(m, held)?;
        let pop = self.d.block(m, held)?;
        let exit = self.d.block(m, held)?;
        let value = self.returned(ret, ty, m, held)?;
        let depth = self.at(r, 0)?.depth;
        let d = self
            .d
            .push(ret, w.i32, InstKind::load(depth, None), m, held)?;
        let top = self.d.push(
            ret,
            w.i1,
            InstKind::icmp(IntPredicate::Eq, d, w.zero),
            m,
            held,
        )?;
        self.d.push(
            ret,
            w.void,
            InstKind::CondBr {
                c: top,
                t: exit,
                f: pop,
                hints: None,
            },
            m,
            held,
        )?;
        let id = self.pop(parts, (r, 0, d), pop, m, held)?;
        let unreach = *self.unreach.get(r).ok_or_else(|| invariant("region"))?;
        let switch = self.d.push(
            pop,
            w.void,
            InstKind::Switch {
                v: id,
                default: unreach,
                cases: Box::new([]),
                hints: None,
            },
            m,
            held,
        )?;
        let Value::Inst(switch) = switch else {
            return Err(invariant("a switch that is no instruction"));
        };
        Ok(Rets {
            ret,
            value,
            number: None,
            pop,
            switch: Some(switch.raw()),
            exit: Some(exit),
        })
    }

    /// In return block `ret`, the PHI of what the returns of type `ty` answer: none of `void`.
    fn returned(
        &mut self,
        ret: BlockId,
        ty: TypeId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<Value>, Error> {
        if ty == self.w.void {
            return Ok(None);
        }
        let phi = InstKind::Phi {
            incoming: Box::new([]),
            fmf: FastMath::NONE,
        };
        self.d.push(ret, ty, phi, m, held).map(Some)
    }

    /// Whether region `r` has a stack for each of several members.
    fn several(&self, r: usize) -> Result<bool, Error> {
        let mc = self.machines.get(r).ok_or_else(|| invariant("region"))?;
        Ok(mc.stacks.len() > 1)
    }

    /// The return block of type `ty` in region `r` of several members: each return leaves its own
    /// member's frame and brings the number of the call it is of, and the root's leads out.
    fn numbered_rets(
        &mut self,
        r: usize,
        ty: TypeId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Rets, Error> {
        let w = self.w;
        let ret = self.d.block(m, held)?;
        let exit = self.d.block(m, held)?;
        let value = self.returned(ret, ty, m, held)?;
        let phi = InstKind::Phi {
            incoming: Box::new([]),
            fmf: FastMath::NONE,
        };
        let number = self.d.push(ret, w.i32, phi, m, held)?;
        let switch = InstKind::Switch {
            v: number,
            default: *self.unreach.get(r).ok_or_else(|| invariant("region"))?,
            cases: Box::new([]),
            hints: None,
        };
        let Value::Inst(switch) = self.d.push(ret, w.void, switch, m, held)? else {
            return Err(invariant("a switch that is no instruction"));
        };
        let root = (self.machines.get(r)).ok_or_else(|| invariant("region"))?;
        let ways = self.cases.entry(switch.raw()).or_default();
        ways.push((root.root_number(), exit));
        Ok(Rets {
            ret,
            value,
            number: Some(number),
            pop: ret,
            switch: Some(switch.raw()),
            exit: Some(exit),
        })
    }

    /// The variables of stack `s` of region `r`.
    fn at(&self, r: usize, s: usize) -> Result<At, Error> {
        (self.stacks.get(r).and_then(|stacks| stacks.get(s)).copied())
            .ok_or_else(|| invariant("a region's stack"))
    }

    /// The position of the stack of region `r`'s `member`.
    fn stack_of(&self, r: usize, member: FuncId) -> Result<usize, Error> {
        let mc = self.machines.get(r).ok_or_else(|| invariant("region"))?;
        Ok(mc.stack_of(member))
    }

    /// In `b`, leave frame `d` of stack `s` of region `r` for the one below: the number of the call it
    /// returns from.
    fn pop(
        &mut self,
        parts: &mut ModuleParts,
        (r, s, d): (usize, usize, Value),
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Value, Error> {
        let w = self.w;
        let depth = self.at(r, s)?.depth;
        let at = self.field(parts, (r, s, d), 0, b, m, held)?;
        let id = self.d.push(b, w.i32, InstKind::load(at, None), m, held)?;
        let kind = InstKind::bin(BinOp::Sub, d, w.one);
        let below = self.d.push(b, w.i32, kind, m, held)?;
        let kind = InstKind::store(below, depth, None);
        self.d.push(b, w.void, kind, m, held)?;
        Ok(id)
    }

    /// The return block of shared function `member`, which returns a `ty`, in region `r`: a switch
    /// on the number of the call it returns from; of the entry's own body, the way out.
    fn shared_rets(
        &mut self,
        parts: &mut ModuleParts,
        r: usize,
        (member, ty): (FuncId, TypeId),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Rets, Error> {
        let w = self.w;
        let ret = self.d.block(m, held)?;
        let value = self.returned(ret, ty, m, held)?;
        if self.rec.sharing(r) == Some(member) {
            return Ok(Rets {
                ret,
                value,
                number: None,
                pop: ret,
                switch: None,
                exit: Some(ret),
            });
        }
        let depth = self.at(r, 0)?.depth;
        let d = (self.d).push(ret, w.i32, InstKind::load(depth, None), m, held)?;
        let v = self.pop(parts, (r, 0, d), ret, m, held)?;
        let Value::Inst(switch) = v else {
            return Err(invariant("a load that is no instruction"));
        };
        let unreach = *self.unreach.get(r).ok_or_else(|| invariant("region"))?;
        self.returning.insert(switch.raw(), (ret, unreach));
        Ok(Rets {
            ret,
            value,
            number: None,
            pop: ret,
            switch: Some(switch.raw()),
            exit: None,
        })
    }

    /// The address of field `f` of frame `d` of stack `s` of region `r`, computed in `b`.
    fn field(
        &mut self,
        parts: &mut ModuleParts,
        (r, s, d): (usize, usize, Value),
        f: u32,
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Value, Error> {
        let ty = self
            .machines
            .get(r)
            .and_then(|mc| mc.stacks.get(s))
            .map(|stack| stack.ty)
            .ok_or_else(|| invariant("region"))?;
        let stack = self.at(r, s)?.stack;
        let f = int(parts, self.w.i32, u64::from(f), m)?;
        self.d.push(
            b,
            self.w.ptr,
            InstKind::Gep {
                src_ty: ty,
                base: stack,
                indices: Box::new([self.w.zero, d, f]),
                inbounds: true,
            },
            m,
            held,
        )
    }

    /// The address of field `f` of the current frame of region `r`'s `member`, computed in `b`.
    fn current(
        &mut self,
        parts: &mut ModuleParts,
        (r, member): (usize, FuncId),
        f: u32,
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Value, Error> {
        let s = self.stack_of(r, member)?;
        let depth = self.at(r, s)?.depth;
        let d = self
            .d
            .push(b, self.w.i32, InstKind::load(depth, None), m, held)?;
        self.field(parts, (r, s, d), f, b, m, held)
    }

    /// Variable `n` of region `r`'s shared functions.
    fn cell(&self, r: usize, n: u32) -> Result<Value, Error> {
        (self.cells.get(r).and_then(|c| c.get(n as usize)).copied())
            .ok_or_else(|| invariant("a shared function's variable"))
    }

    /// Whether operand `v` of an instruction of copy `copy` is reached otherwise than as itself.
    fn needs(&self, v: Value, copy: Option<(usize, FuncId)>) -> bool {
        match v {
            Value::Inst(x) => copy.is_some() && self.reach.contains_key(&x),
            _ => false,
        }
    }

    /// Operand `v` of an instruction of copy `copy`, as it is reached in block `b`.
    fn fix(
        &mut self,
        parts: &mut ModuleParts,
        v: Value,
        copy: Option<(usize, FuncId)>,
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Value, Error> {
        let (Value::Inst(x), Some((r, member))) = (v, copy) else {
            return Ok(v);
        };
        let body = self.body;
        let reach = self.reach.get(&x).copied();
        if reach.is_some() {
            if let Some(made) = self.made_before(x, m)? {
                return Ok(made);
            }
        }
        let made = match reach {
            None => return Ok(v),
            Some(slot @ (Reach::Slot(f) | Reach::Cell(f))) => {
                let ty = body
                    .insts
                    .get(x)
                    .map(|i| i.ty)
                    .ok_or_else(|| invariant("value"))?;
                let at = match slot {
                    Reach::Cell(_) => self.cell(r, f)?,
                    _ => self.current(parts, (r, member), f, b, m, held)?,
                };
                self.d.push(b, ty, InstKind::load(at, None), m, held)
            }
            Some(Reach::Alloca(f)) => self.current(parts, (r, member), f, b, m, held),
            Some(Reach::Var(f)) => return self.cell(r, f),
            Some(Reach::Remat) => {
                // The chain down to an alloca or a value outside the copy, then up again.
                let mut chain = vec![x];
                let mut at = x;
                let bottom = loop {
                    let base = match body.insts.get(at).map(|i| &i.kind) {
                        Some(InstKind::Gep { base, .. }) => *base,
                        Some(InstKind::Cast { v, .. }) => *v,
                        _ => return Err(invariant("an address that is no chain")),
                    };
                    match base {
                        Value::Inst(y) => match self.reach.get(&y).copied() {
                            Some(Reach::Remat) => {
                                if let Some(made) = self.made_before(y, m)? {
                                    break made;
                                }
                                chain.push(y);
                                at = y;
                            }
                            Some(Reach::Alloca(f)) => {
                                break self.current(parts, (r, member), f, b, m, held)?;
                            }
                            Some(Reach::Var(f)) => break self.cell(r, f)?,
                            _ => break base,
                        },
                        _ => break base,
                    }
                    if chain.len() > body.insts.len() {
                        return Err(invariant("an address chain without an end"));
                    }
                };
                let mut v = bottom;
                for &y in chain.iter().rev() {
                    let inst = body.insts.get(y).ok_or_else(|| invariant("value"))?;
                    let ty = inst.ty;
                    let kind = match &inst.kind {
                        InstKind::Gep {
                            src_ty,
                            indices,
                            inbounds,
                            ..
                        } => {
                            let (src_ty, inbounds) = (*src_ty, *inbounds);
                            let indices = indices.to_vec();
                            let mut fixed = Vec::with_capacity(indices.len());
                            for i in indices {
                                fixed.push(self.fix(parts, i, copy, b, m, held)?);
                            }
                            InstKind::Gep {
                                src_ty,
                                base: v,
                                indices: fixed.into_boxed_slice(),
                                inbounds,
                            }
                        }
                        InstKind::Cast { op, .. } => InstKind::cast(*op, v),
                        _ => return Err(invariant("an address that is no chain")),
                    };
                    v = self.d.push(b, ty, kind, m, held)?;
                    if y != x {
                        self.note(y, v, m, held)?;
                    }
                }
                Ok(v)
            }
        }?;
        self.note(x, made, m, held)?;
        Ok(made)
    }

    /// What a segment that dominates the one being emitted made of `x`, a value of a copy that is
    /// stored or computed again: a value defined once, so what was made of it holds wherever it
    /// dominates.
    fn made_before(&self, x: InstId, m: &mut Meter) -> Result<Option<Value>, Error> {
        for &(s, v) in (self.made.get(&x).into_iter().flatten().rev()).take(MADE_SEARCHED) {
            m.tick(1)?;
            if self.doms.dominates(s, self.seg) {
                return Ok(Some(v));
            }
        }
        Ok(None)
    }

    /// Note that the segment being emitted made `v` of `x`.
    fn note(&mut self, x: InstId, v: Value, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        hold(m, held, std::mem::size_of::<(InstId, u32, Value)>() * 2)?;
        self.made.entry(x).or_default().push((self.seg, v));
        Ok(())
    }

    /// Store value `v` (instruction `x` of copy `copy`) to its frame field, in block `b`.
    fn keep(
        &mut self,
        parts: &mut ModuleParts,
        (x, v): (InstId, Value),
        copy: Option<(usize, FuncId)>,
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let (Some(reach), Some((r, member))) = (self.reach.get(&x).copied(), copy) else {
            return Ok(());
        };
        let at = match reach {
            Reach::Slot(f) => self.current(parts, (r, member), f, b, m, held)?,
            Reach::Cell(f) => self.cell(r, f)?,
            _ => return Ok(()),
        };
        self.d
            .push(b, self.w.void, InstKind::store(v, at, None), m, held)?;
        self.note(x, v, m, held)
    }

    /// The way of region `r`'s function whose head `cur` ends, through the region's gate where it
    /// has one, into its body, whose first block this returns: its parameters' values, `pending`,
    /// become the gate's.
    fn through_gate(
        &mut self,
        parts: &mut ModuleParts,
        r: usize,
        pending: &mut [(InstId, Value)],
        cur: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<BlockId, Error> {
        let Some(gate) = self.gates.get_mut(&r) else {
            return Ok(cur);
        };
        let start = self.d.block(m, held)?;
        let way = gate.ways.len();
        hold(m, held, std::mem::size_of::<(BlockId, BlockId)>() * 2)?;
        gate.ways.push((cur, start));
        gate.numbers.push(int(parts, self.w.i32, way as u64, m)?);
        for (x, v) in pending {
            let ty = (self.body.insts.get(*x))
                .map(|i| i.ty)
                .ok_or_else(|| invariant("a parameter"))?;
            let zero = zero_of(parts, ty, m)?;
            let phi = InstKind::Phi {
                incoming: Box::new([]),
                fmf: FastMath::NONE,
            };
            let phi = self.d.make(ty, phi, m, held)?;
            hold(
                m,
                held,
                std::mem::size_of::<(u32, usize, Value, Value)>() * 2,
            )?;
            gate.params.push((phi, way, *v, zero));
            *v = Value::Inst(InstId::new(phi));
            self.replace.insert(x.raw(), *v);
        }
        let kind = InstKind::Br {
            dest: gate.block,
            hints: None,
        };
        self.d.push(cur, self.w.void, kind, m, held)?;
        Ok(start)
    }

    /// Emit old block `b`.
    fn block(
        &mut self,
        parts: &mut ModuleParts,
        b: BlockId,
        allocas: &[u32],
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let body = self.body;
        let block = *body.blocks.get(b).ok_or_else(|| invariant("block"))?;
        let copy = self.owner.get(b.index()).copied().flatten();
        let mut cur = b;
        if b.index() == 0 {
            for &x in allocas {
                self.d.place(cur, x, m, held)?;
            }
        }
        self.seg = self.segments.first.get(b.index()).copied().unwrap_or(0);
        // The region of the shared function whose head this block is.
        let mut entered: Option<usize> = None;
        // Stores of PHI results wait for the block's other PHIs.
        let mut pending: Vec<(InstId, Value)> = Vec::new();
        let ids: Vec<InstId> = block.inst_ids().collect();
        let mut k = 0usize;
        while let Some(&x) = ids.get(k) {
            k += 1;
            m.tick(1)?;
            let inst = body.insts.get(x).ok_or_else(|| invariant("instruction"))?;
            let marker = self.rec.marker(&inst.kind).map(|(_, kind)| kind);
            let phi_like = matches!(inst.kind, InstKind::Phi { .. })
                || matches!(marker, Some(Marker::Head { .. } | Marker::Param { .. }));
            if !phi_like {
                if let Some(r) = entered.take() {
                    cur = self.through_gate(parts, r, &mut pending, cur, m, held)?;
                }
                for (y, v) in pending.drain(..) {
                    self.keep(parts, (y, v), copy, cur, m, held)?;
                }
            }
            match marker {
                Some(Marker::Head { region, .. }) => {
                    entered = self.rec.sharing(region).map(|_| region);
                }
                Some(Marker::Param { .. }) => {
                    let phi = self.d.push(
                        cur,
                        inst.ty,
                        InstKind::Phi {
                            incoming: Box::new([]),
                            fmf: FastMath::NONE,
                        },
                        m,
                        held,
                    )?;
                    self.replace.insert(x.raw(), phi);
                    if let Value::Inst(phi) = phi {
                        self.param_phis.insert(x, phi.raw());
                    }
                    self.params.entry(x).or_default();
                    pending.push((x, phi));
                }
                Some(Marker::Ret { region, member }) => {
                    let InstKind::Call(call) = &inst.kind else {
                        return Err(invariant("a return that is no call"));
                    };
                    let arg = call.args.first().copied();
                    let ret = signature(parts, fn_ty(parts, member)?)?.0;
                    let own = self.rec.sharing(region).map(|_| member);
                    let rets = *self
                        .rets
                        .get(&(region, ret, own))
                        .ok_or_else(|| invariant("a return type"))?;
                    let v = match arg {
                        Some(v) => Some(self.fix(parts, v, copy, cur, m, held)?),
                        None => None,
                    };
                    if let Some(Value::Inst(number)) = rets.number {
                        let s = self.stack_of(region, member)?;
                        let load = InstKind::load(self.at(region, s)?.depth, None);
                        let d = self.d.push(cur, self.w.i32, load, m, held)?;
                        let of = self.pop(parts, (region, s, d), cur, m, held)?;
                        (self.returns.entry(number.raw()).or_default()).push((of, cur));
                    }
                    self.d.push(
                        cur,
                        self.w.void,
                        InstKind::Br {
                            dest: rets.ret,
                            hints: None,
                        },
                        m,
                        held,
                    )?;
                    if let (Some(v), Some(Value::Inst(phi))) = (v, rets.value) {
                        self.returns.entry(phi.raw()).or_default().push((v, cur));
                    }
                    let rest: Vec<&InstKind> = ids
                        .get(k..)
                        .into_iter()
                        .flatten()
                        .filter_map(|&y| body.insts.get(y).map(|i| &i.kind))
                        .collect();
                    if !matches!(rest.as_slice(), [InstKind::Unreachable]) {
                        return Err(invariant("a return not followed by unreachable"));
                    }
                    break;
                }
                Some(Marker::Enter { .. } | Marker::Dispatch { .. }) => {
                    cur = self.recursive_call(parts, x, copy, cur, m, held)?;
                }
                Some(Marker::Root { region }) => {
                    cur = self.root_call(parts, x, region, copy, cur, m, held)?;
                }
                None => {
                    if copy.is_some()
                        && matches!(
                            self.reach.get(&x),
                            Some(Reach::Alloca(_) | Reach::Var(_) | Reach::Remat)
                        )
                    {
                        continue;
                    }
                    if let InstKind::Phi { .. } = inst.kind {
                        // Its operands' fixes are computed in its predecessors (`edges`).
                        self.d.place(cur, x.raw(), m, held)?;
                        pending.push((x, Value::Inst(x)));
                        continue;
                    }
                    let mut kind = inst.kind.clone();
                    let mut operands = Vec::new();
                    kind.for_each_value(|v| operands.push(v));
                    let mut fixed = Vec::with_capacity(operands.len());
                    for v in operands {
                        fixed.push(self.fix(parts, v, copy, cur, m, held)?);
                    }
                    let mut it = fixed.into_iter();
                    kind.for_each_value_mut(|v| {
                        if let Some(f) = it.next() {
                            *v = f;
                        }
                    });
                    if kind.is_terminator() {
                        self.edge_values(parts, b, copy, cur, m, held)?;
                    }
                    if let Some(slot) = self.d.insts.get_mut(x.index()) {
                        slot.kind = kind;
                    }
                    self.d.place(cur, x.raw(), m, held)?;
                    if !matches!(parts.types.get(inst.ty), Some(Type::Void)) {
                        self.keep(parts, (x, Value::Inst(x)), copy, cur, m, held)?;
                    }
                }
            }
        }
        for (y, v) in pending {
            self.keep(parts, (y, v), copy, cur, m, held)?;
        }
        if let Some(t) = self.tail.get_mut(b.index()) {
            *t = cur;
        }
        Ok(())
    }

    /// Compute, in `cur`, the operands old block `b`'s successors' PHIs take from it, each value
    /// once: two edges from `b` into one block (two cases of a switch) carry one value to its PHIs.
    fn edge_values(
        &mut self,
        parts: &mut ModuleParts,
        b: BlockId,
        copy: Option<(usize, FuncId)>,
        cur: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let Some(list) = self.edges.remove(&b) else {
            return Ok(());
        };
        hold(m, held, list.len() * std::mem::size_of::<(Value, Value)>())?;
        let mut made: BTreeMap<Value, Value> = BTreeMap::new();
        for (phi, k, v) in list {
            let fixed = match made.get(&v) {
                Some(&fixed) => fixed,
                None => self.fix(parts, v, copy, cur, m, held)?,
            };
            made.insert(v, fixed);
            if let Some(InstKind::Phi { incoming, .. }) =
                self.d.insts.get_mut(phi.index()).map(|i| &mut i.kind)
            {
                if let Some(slot) = incoming.get_mut(k) {
                    slot.0 = fixed;
                }
            }
        }
        Ok(())
    }

    /// The heads a call of `marker` (a member, or a dispatch's members by word) enters in region
    /// `r`: each with its word (0 for a member) and the position of its first argument.
    fn targets(&self, r: usize, marker: Marker) -> Result<(Vec<(u64, FuncId)>, usize), Error> {
        let comp = self
            .rec
            .regions
            .get(r)
            .and_then(|g| self.rec.comps.get(g.comp))
            .ok_or_else(|| invariant("component"))?;
        Ok(match marker {
            Marker::Enter { member, .. } => (vec![(0, member)], 0),
            Marker::Dispatch { ty, .. } => (
                comp.words
                    .get(&ty)
                    .into_iter()
                    .flatten()
                    .map(|&(w, f)| (u64::from(w), f))
                    .collect(),
                1,
            ),
            _ => return Err(invariant("a call that is no recursive call")),
        })
    }

    /// Whether a member that a call of `marker` may enter in region `r` takes the word of the
    /// call's argument `at` ([`Passing`]).
    fn takes_word(&self, r: usize, marker: Marker, at: usize) -> Result<bool, Error> {
        let (targets, skip) = self.targets(r, marker)?;
        let mc = (self.machines.get(r)).ok_or_else(|| invariant("region"))?;
        let Some(index) = at.checked_sub(skip) else {
            return Ok(false);
        };
        let index = u32::try_from(index).map_err(|_| invariant("params"))?;
        let word = |f: FuncId| (mc.params.get(&(f, index))).is_some_and(|&p| self.is_word(p));
        Ok(targets.iter().any(|&(_, f)| word(f)))
    }

    /// Whether parameter marker call `param` is of a word.
    fn is_word(&self, param: InstId) -> bool {
        let marker = (self.body.insts.get(param)).and_then(|i| self.rec.marker(&i.kind));
        matches!(marker, Some((_, Marker::Param { word: true, .. })))
    }

    /// The arguments `raw` of a call of `marker` into region `r`, in copy `copy`, which block `b`
    /// ends at.
    fn args(
        &mut self,
        parts: &mut ModuleParts,
        (r, marker, raw): (usize, Marker, &[Value]),
        copy: Option<(usize, FuncId)>,
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Vec<Arg>, Error> {
        hold(m, held, std::mem::size_of_val(raw) * 3)?;
        let mut args = Vec::with_capacity(raw.len());
        for (at, &v) in raw.iter().enumerate() {
            let word = match self.takes_word(r, marker, at)? {
                true => {
                    let w = self.word(parts, v, b, m, held)?;
                    Some(self.fix(parts, w, copy, b, m, held)?)
                }
                false => None,
            };
            let value = self.fix(parts, v, copy, b, m, held)?;
            args.push(Arg { value, word });
        }
        Ok(args)
    }

    /// The word function pointer or table `v` is carried as: a function's or no function's, the
    /// resource ID of a table the entry is given (the address of its words) or of none, or the
    /// integer devirtualization made the pointer of. Any other is a pointer it does not know: made
    /// of a program's integer, or merged with one that is.
    fn word(
        &mut self,
        parts: &mut ModuleParts,
        v: Value,
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Value, Error> {
        match v {
            Value::Const(c) => {
                let k = (parts.consts.get(c)).ok_or_else(|| invariant("a constant"))?;
                let of_function = is_fn_ptr(parts, k.ty);
                let ty = if of_function { self.w.i32 } else { self.w.i64 };
                let word = match k.value {
                    Const::FuncAddr(f) => {
                        let (stubs, words) = self.functions;
                        let f = stubs.target(f);
                        if let Some(e) = stubs.refusal(f) {
                            return Err(e);
                        }
                        words.word(f)
                    }
                    Const::Null | Const::Undef | Const::Poison => Some(0),
                    _ => None,
                };
                if let Some(w) = word {
                    return int(parts, ty, u64::from(w), m);
                }
            }
            Value::Inst(i) => {
                if let Some(InstKind::Cast {
                    op: CastOp::IntToPtr,
                    v,
                }) = self.body.insts.get(i).map(|i| &i.kind)
                {
                    return Ok(*v);
                }
            }
            Value::Arg(_) => {
                let kind = InstKind::cast(CastOp::PtrToInt, v);
                return self.d.push(b, self.w.i64, kind, m, held);
            }
        }
        Err(Unsupported::not_implemented(Feature::DynamicCall).into())
    }

    /// Branch from `b` into region `r`'s heads for a call of `marker` with `args`.
    fn enter(
        &mut self,
        r: usize,
        marker: Marker,
        args: &[Arg],
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let (targets, skip) = self.targets(r, marker)?;
        let machines = self.machines;
        let mc = machines.get(r).ok_or_else(|| invariant("region"))?;
        let head = |f: FuncId| {
            mc.heads
                .get(&f)
                .copied()
                .ok_or_else(|| invariant("a member without a head"))
        };
        let kind = match marker {
            Marker::Enter { member, .. } => InstKind::Br {
                dest: head(member)?,
                hints: None,
            },
            _ => {
                let word = (args.first())
                    .ok_or_else(|| invariant("a dispatch without a word"))?
                    .value;
                let mut cases = Vec::with_capacity(targets.len());
                for &(w, f) in &targets {
                    cases.push((w, head(f)?));
                }
                InstKind::Switch {
                    v: word,
                    default: *self.unreach.get(r).ok_or_else(|| invariant("region"))?,
                    cases: cases.into_boxed_slice(),
                    hints: None,
                }
            }
        };
        // One incoming edge per case to a member's head, for each parameter it does not take
        // from the root.
        let mut edges = Vec::new();
        for &(_, f) in &targets {
            for (&(_, j), &param) in mc.params.range((f, 0)..=(f, u32::MAX)) {
                let arg = args
                    .get(j as usize + skip)
                    .ok_or_else(|| invariant("an argument out of range"))?;
                let v = match self.is_word(param) {
                    true => (arg.word).ok_or_else(|| invariant("an argument without its word"))?,
                    false => arg.value,
                };
                edges.push((param, v));
            }
        }
        for (param, v) in edges {
            hold(m, held, std::mem::size_of::<(Value, BlockId)>())?;
            self.params.entry(param).or_default().push((v, b));
        }
        self.d.push(b, self.w.void, kind, m, held)?;
        Ok(())
    }

    /// The recursive call `x` of copy `copy`, which `cur` ends at: its push, its no-room path,
    /// and its continuation, which this returns.
    fn recursive_call(
        &mut self,
        parts: &mut ModuleParts,
        x: InstId,
        copy: Option<(usize, FuncId)>,
        cur: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<BlockId, Error> {
        let (r, _) = copy.ok_or_else(|| invariant("a recursive call outside a copy"))?;
        let body = self.body;
        let inst = body.insts.get(x).ok_or_else(|| invariant("instruction"))?;
        let (_, marker) = self
            .rec
            .marker(&inst.kind)
            .ok_or_else(|| invariant("a recursive call that is no marker call"))?;
        let InstKind::Call(call) = &inst.kind else {
            return Err(invariant("a recursive call that is no call"));
        };
        let ty = inst.ty;
        let args = self.args(parts, (r, marker, &call.args), copy, cur, m, held)?;
        if self.rec.sharing(r).is_some() {
            return self.shared_call(parts, (x, ty), (r, copy, cur), (marker, &args), m, held);
        }
        let machines = self.machines;
        let mc = machines.get(r).ok_or_else(|| invariant("region"))?;
        let number = mc
            .calls
            .iter()
            .position(|&c| c == x)
            .ok_or_else(|| invariant("an unnumbered call"))?;
        let w = self.w;
        let (over, cont);
        if self.several(r)? {
            over = self.d.block(m, held)?;
            cont = self.d.block(m, held)?;
            self.seg += 1;
            let of = (number as u64, Some(over));
            self.enter_own(parts, (r, marker), &args, of, cur, m, held)?;
        } else {
            let next = self.below(r, 0, cur, m, held)?;
            let room = self.room(parts, (r, 0), next, cur, m, held)?;
            let push = self.d.block(m, held)?;
            over = self.d.block(m, held)?;
            cont = self.d.block(m, held)?;
            self.seg += 1;
            let kind = InstKind::CondBr {
                c: room,
                t: push,
                f: over,
                hints: None,
            };
            self.d.push(cur, w.void, kind, m, held)?;
            self.push(parts, (r, 0, next), number as u64, push, m, held)?;
            self.enter(r, marker, &args, push, m, held)?;
        }
        self.d.push(
            over,
            w.void,
            InstKind::Br {
                dest: cont,
                hints: None,
            },
            m,
            held,
        )?;
        let rets = *self
            .rets
            .get(&(r, ty, None))
            .ok_or_else(|| invariant("a call's return type"))?;
        if let Some(value) = rets.value {
            let zero = zero_of(parts, ty, m)?;
            let phi = self.d.push(
                cont,
                ty,
                InstKind::Phi {
                    incoming: Box::new([(value, rets.pop), (zero, over)]),
                    fmf: FastMath::NONE,
                },
                m,
                held,
            )?;
            self.replace.insert(x.raw(), phi);
            self.keep(parts, (x, phi), copy, cont, m, held)?;
        }
        let switch = (rets.switch).ok_or_else(|| invariant("a recursion without a switch"))?;
        self.cases
            .entry(switch)
            .or_default()
            .push((number as u64, cont));
        Ok(cont)
    }

    /// In `b`, the frame after the current one of stack `s` of region `r`.
    fn below(
        &mut self,
        r: usize,
        s: usize,
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Value, Error> {
        let load = InstKind::load(self.at(r, s)?.depth, None);
        let d = self.d.push(b, self.w.i32, load, m, held)?;
        let next = InstKind::bin(BinOp::Add, d, self.w.one);
        self.d.push(b, self.w.i32, next, m, held)
    }

    /// In `b`, whether stack `s` of region `r` has a frame `next`.
    fn room(
        &mut self,
        parts: &mut ModuleParts,
        (r, s): (usize, usize),
        next: Value,
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Value, Error> {
        let stack = (self.machines.get(r))
            .and_then(|mc| mc.stacks.get(s))
            .ok_or_else(|| invariant("a region's stack"))?;
        let n = int(parts, self.w.i32, stack.frames, m)?;
        let kind = InstKind::icmp(IntPredicate::Ult, next, n);
        self.d.push(b, self.w.i1, kind, m, held)
    }

    /// Branch from `b` into the heads of region `r` of several members for a call of `marker` with
    /// `args`, each on the next frame of its own stack: one that holds no more goes to `over`, and
    /// the root, whose activation is a stack's first, asks for no room. `number` is what the call's
    /// return goes by.
    fn enter_own(
        &mut self,
        parts: &mut ModuleParts,
        (r, marker): (usize, Marker),
        args: &[Arg],
        (number, over): (u64, Option<BlockId>),
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let (targets, skip) = self.targets(r, marker)?;
        let w = self.w;
        let mut ways = Vec::with_capacity(targets.len());
        for &(word, member) in &targets {
            // A member called by itself is entered from `b`.
            let way = match marker {
                Marker::Enter { .. } => b,
                _ => self.d.block(m, held)?,
            };
            ways.push((word, way));
            let s = self.stack_of(r, member)?;
            let (next, at) = match over {
                Some(over) => {
                    let next = self.below(r, s, way, m, held)?;
                    let room = self.room(parts, (r, s), next, way, m, held)?;
                    let push = self.d.block(m, held)?;
                    let kind = InstKind::CondBr {
                        c: room,
                        t: push,
                        f: over,
                        hints: None,
                    };
                    self.d.push(way, w.void, kind, m, held)?;
                    (next, push)
                }
                None => (w.zero, way),
            };
            self.push(parts, (r, s, next), number, at, m, held)?;
            let called = Marker::Enter {
                comp: self.rec.regions.get(r).map_or(0, |g| g.comp),
                member,
            };
            let args = args.get(skip..).ok_or_else(|| invariant("arguments"))?;
            self.enter(r, called, args, at, m, held)?;
        }
        if let Marker::Dispatch { .. } = marker {
            let kind = InstKind::Switch {
                v: (args.first())
                    .ok_or_else(|| invariant("a dispatch without a word"))?
                    .value,
                default: *self.unreach.get(r).ok_or_else(|| invariant("region"))?,
                cases: ways.into_boxed_slice(),
                hints: None,
            };
            self.d.push(b, w.void, kind, m, held)?;
        }
        Ok(())
    }

    /// In `b`, go on in frame `next` of stack `s` of region `r`, for its call `number`.
    fn push(
        &mut self,
        parts: &mut ModuleParts,
        (r, s, next): (usize, usize, Value),
        number: u64,
        b: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<(), Error> {
        let w = self.w;
        let depth = self.at(r, s)?.depth;
        let at = self.field(parts, (r, s, next), 0, b, m, held)?;
        let id = int(parts, w.i32, number, m)?;
        self.d
            .push(b, w.void, InstKind::store(id, at, None), m, held)?;
        self.d
            .push(b, w.void, InstKind::store(next, depth, None), m, held)?;
        Ok(())
    }

    /// The call `x`, whose result is of type `ty`, of a shared function (`marker`'s) with `args`,
    /// in copy `copy` of region `r`, which `cur` ends at: its number stored, its branch, and its
    /// continuation, which this returns. A function's calls are numbered from 0.
    fn shared_call(
        &mut self,
        parts: &mut ModuleParts,
        (x, ty): (InstId, TypeId),
        (r, copy, cur): (usize, Option<(usize, FuncId)>, BlockId),
        (marker, args): (Marker, &[Arg]),
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<BlockId, Error> {
        let Marker::Enter { member, .. } = marker else {
            return Err(invariant("a shared call that enters no function"));
        };
        let rets = *(self.rets.get(&(r, ty, Some(member))))
            .ok_or_else(|| invariant("a shared function without its return"))?;
        let switch = (rets.switch).ok_or_else(|| invariant("a call of the entry's own body"))?;
        let at = self.cases.get(&switch).map_or(0, Vec::len) as u64;
        let next = self.below(r, 0, cur, m, held)?;
        self.push(parts, (r, 0, next), at, cur, m, held)?;
        self.enter(r, marker, args, cur, m, held)?;
        let cont = self.d.block(m, held)?;
        self.seg += 1;
        if let Some(value) = rets.value {
            let phi = InstKind::Phi {
                incoming: Box::new([(value, rets.pop)]),
                fmf: FastMath::NONE,
            };
            let phi = self.d.push(cont, ty, phi, m, held)?;
            self.replace.insert(x.raw(), phi);
            self.keep(parts, (x, phi), copy, cont, m, held)?;
        }
        hold(m, held, std::mem::size_of::<(u64, BlockId)>() * 2)?;
        self.cases.entry(switch).or_default().push((at, cont));
        Ok(cont)
    }

    /// The root call `x` of region `r` (in `cur`, inside copy `copy` or the entry's own code):
    /// it enters the machine at depth 0, and its continuation, which this returns, takes the
    /// root's return. Its activation is a stack's first frame, which every stack has, and of several
    /// members' stacks the others have none yet.
    fn root_call(
        &mut self,
        parts: &mut ModuleParts,
        x: InstId,
        r: usize,
        copy: Option<(usize, FuncId)>,
        cur: BlockId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<BlockId, Error> {
        let body = self.body;
        let inst = body.insts.get(x).ok_or_else(|| invariant("instruction"))?;
        let InstKind::Call(call) = &inst.kind else {
            return Err(invariant("a root that is no call"));
        };
        let ty = inst.ty;
        let root = self
            .rec
            .regions
            .get(r)
            .map(|g| g.root)
            .ok_or_else(|| invariant("region"))?;
        let args = self.args(parts, (r, root, &call.args), copy, cur, m, held)?;
        let own = self.rec.sharing(r);
        if self.several(r)? {
            let none = int(parts, self.w.i32, u64::from(u32::MAX), m)?;
            for stack in self.stacks.get(r).cloned().unwrap_or_default() {
                let store = InstKind::store(none, stack.depth, None);
                self.d.push(cur, self.w.void, store, m, held)?;
            }
            let number = (self.machines.get(r)).map_or(0, Machine::root_number);
            self.enter_own(parts, (r, root), &args, (number, None), cur, m, held)?;
        } else {
            let store = InstKind::store(self.w.zero, self.at(r, 0)?.depth, None);
            self.d.push(cur, self.w.void, store, m, held)?;
            self.enter(r, root, &args, cur, m, held)?;
        }
        let cont = self.d.block(m, held)?;
        let rets = *self
            .rets
            .get(&(r, ty, own))
            .ok_or_else(|| invariant("a root's return type"))?;
        if let Some(value) = rets.value {
            let exit = (rets.exit).ok_or_else(|| invariant("a root without its way out"))?;
            let phi = self.d.push(
                cont,
                ty,
                InstKind::Phi {
                    incoming: Box::new([(value, exit)]),
                    fmf: FastMath::NONE,
                },
                m,
                held,
            )?;
            self.replace.insert(x.raw(), phi);
            self.keep(parts, (x, phi), copy, cont, m, held)?;
        }
        self.roots.insert(r, (cont, ty));
        Ok(cont)
    }

    /// Fill what the blocks left open, and lay the draft out as a body.
    fn finish(
        self,
        parts: &mut ModuleParts,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Body, Error> {
        let Asm {
            body,
            w,
            mut d,
            replace,
            tail,
            rets,
            returning,
            gates,
            param_phis,
            params,
            returns,
            cases,
            roots,
            ..
        } = self;
        // Each return type's exit: to the root's continuation for the root's type.
        for (&(r, ty, _), rets) in &rets {
            let Some(exit) = rets.exit else {
                continue;
            };
            let kind = match roots.get(&r) {
                Some(&(cont, root_ty)) if root_ty == ty => InstKind::Br {
                    dest: cont,
                    hints: None,
                },
                _ => InstKind::Unreachable,
            };
            d.push(exit, w.void, kind, m, held)?;
        }
        for (switch, list) in cases {
            if let Some(&(ret, unreach)) = returning.get(&switch) {
                let ways: Vec<BlockId> = list.iter().map(|&(_, cont)| cont).collect();
                let v = Value::Inst(InstId::new(switch));
                let from = d.choose(parts, (ret, v, Some(unreach)), &ways, m, held)?;
                // A continuation's PHI of the answer names the block that leads to it.
                for (cont, from) in ways.into_iter().zip(from) {
                    let first = d.blocks.get(cont.index()).and_then(|b| b.first()).copied();
                    if let Some(InstKind::Phi { incoming, .. }) = first
                        .and_then(|i| d.insts.get_mut(i as usize))
                        .map(|i| &mut i.kind)
                    {
                        for (_, b) in incoming.iter_mut() {
                            *b = from;
                        }
                    }
                }
                continue;
            }
            if let Some(InstKind::Switch { cases, .. }) =
                d.insts.get_mut(switch as usize).map(|i| &mut i.kind)
            {
                *cases = list.into_boxed_slice();
            }
        }
        for (phi, list) in returns {
            if let Some(InstKind::Phi { incoming, .. }) =
                d.insts.get_mut(phi as usize).map(|i| &mut i.kind)
            {
                *incoming = list.into_boxed_slice();
            }
        }
        for gate in gates.into_values() {
            let from = |v: &dyn Fn(usize) -> Value| -> Box<[(Value, BlockId)]> {
                (gate.ways.iter().enumerate())
                    .map(|(way, &(head, _))| (v(way), head))
                    .collect()
            };
            let mut set = |phi: u32, edges: Box<[(Value, BlockId)]>, m: &mut Meter| {
                hold(
                    m,
                    held,
                    edges.len() * std::mem::size_of::<(Value, BlockId)>(),
                )?;
                if let Some(InstKind::Phi { incoming, .. }) =
                    d.insts.get_mut(phi as usize).map(|i| &mut i.kind)
                {
                    *incoming = edges;
                }
                d.place(gate.block, phi, m, held)
            };
            let number = |way: usize| *gate.numbers.get(way).unwrap_or(&w.zero);
            set(gate.to, from(&number), m)?;
            for &(phi, own, value, zero) in &gate.params {
                let taken = |way: usize| if way == own { value } else { zero };
                set(phi, from(&taken), m)?;
            }
            let ways: Vec<BlockId> = gate.ways.iter().map(|w| w.1).collect();
            let to = Value::Inst(InstId::new(gate.to));
            d.choose(parts, (gate.block, to, Some(gate.unreach)), &ways, m, held)?;
        }
        for (param, list) in params {
            let Some(&phi) = param_phis.get(&param) else {
                return Err(invariant("a parameter without a PHI"));
            };
            if let Some(InstKind::Phi { incoming, .. }) =
                d.insts.get_mut(phi as usize).map(|i| &mut i.kind)
            {
                *incoming = list.into_boxed_slice();
            }
        }
        // The old PHIs name the blocks that now end their predecessors.
        for inst in d.insts.iter_mut().take(body.insts.len()) {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                for (_, b) in incoming.iter_mut() {
                    if let Some(&t) = tail.get(b.index()) {
                        *b = t;
                    }
                }
            }
        }
        d.laid_out(&replace, m, held)
    }
}
