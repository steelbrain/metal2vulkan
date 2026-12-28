//! Large functions with many callers, kept as one body.
//!
//! The inliner copies a function for each of its calls, and copies multiply through nested calls: a
//! kernel of ten thousand instructions whose few large functions are called from dozens of places
//! can come to millions, which no driver compiles. Where the entry's inlined body would pass
//! [`WHOLE`] instructions, the functions whose copies cost most are *shared* instead: each keeps
//! one body inside the entry's, which every call of it enters and which returns to its caller
//! through switches on the call's number. [`Recursion`] makes that machine, as it makes a
//! recursion's.
//!
//! **The choice** depends on the module alone. The inlined size of each function `f` with the
//! functions `S` shared is `whole(f) = own(f) + Σ whole(g)` over its calls to functions not in `S`,
//! and `copies(g)` counts the calls that reach `g` from the bodies kept, each caller's copies
//! included. Sharing `g` saves `(copies(g) - 1) · whole(g)` instructions and costs [`CALL`] for each of
//! the copies, which a call replaces. The function that saves most is shared (the first in the
//! module's order of equals), and again, until none saves anything.
//!
//! The machine is a loop entered at many places, where threads that belong together no longer meet. So
//! only a kernel shares, whose texture reads take no level from their neighbours, and only one
//! without a [meeting](meets) in it: one with a barrier keeps every copy. So does one whose functions
//! hand each other an object that holds an address ([`Node::hands`]): inlined, the address is read
//! back as the value it is, where the machine would leave it in memory. A function an
//! intrinsic's immediates come to as parameters ([`Node::binds`]), as Metal's compiler leaves
//! `atomic_fetch_add_explicit` with its memory order where it does not optimize, is copied for
//! each call, as each copy's are the constants of its call.
//!
//! [`Recursion`]: super::recursion::Recursion

use std::collections::BTreeSet;

use crate::budget::Meter;
use crate::error::{Error, Limit};
use crate::intrinsics::{AirIntrinsic, LlvmIntrinsic, Sync, Template};
use crate::ir::{Arena, ArgIdx, Body, Callee, ConstTable, FuncId, Function, Idx, Inst, InstId};
use crate::ir::{InstKind, Type, TypeTable, Value};

use super::inline::{inlined_callee, takes};
use super::merge::{BODY, KEEP};
use super::rewrite::{filled, hold, invariant};

/// The largest inlined body a kernel is made with whole.
pub(super) const WHOLE: u64 = 1 << 17;

/// The instructions a call of a shared function counts as: what it keeps in its frame and takes back,
/// and the switches it enters and returns through.
pub(super) const CALL: u64 = 64;

/// The bounds that say which kernels share or merge their calls: the constants of this module and
/// [`super::merge`], or in a test those it set (`LOWERED`), so that small kernels go that way.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bounds {
    pub whole: u64,
    pub call: u64,
    pub body: u64,
    pub keep: u64,
}

impl Bounds {
    const MADE: Bounds = Bounds {
        whole: WHOLE,
        call: CALL,
        body: BODY,
        keep: KEEP,
    };

    #[cfg(not(test))]
    pub fn now() -> Bounds {
        Bounds::MADE
    }

    #[cfg(test)]
    pub fn now() -> Bounds {
        LOWERED.get().unwrap_or(Bounds::MADE)
    }
}

#[cfg(test)]
thread_local! {
    /// The bounds of the kernels this thread makes, where a test lowered them.
    pub(super) static LOWERED: std::cell::Cell<Option<Bounds>> = const { std::cell::Cell::new(None) };
}

/// One function of the call graph.
pub(super) struct Node {
    pub func: FuncId,
    /// Its own instructions.
    pub own: u64,
    /// The functions it calls, with how many of its calls each takes.
    pub calls: Vec<(usize, u64)>,
    /// An operation among threads is in its body ([`meets`]).
    pub meets: bool,
    /// It puts an address in an object another function reads: one it is given, or one of its own
    /// that a call or another address reaches. A block copy into an object it is given tells nothing
    /// of the addresses among the bytes, so it is not one.
    pub hands: bool,
    /// An intrinsic's immediates come from a value its body makes ([`Constants::Made`]).
    pub made: bool,
    /// The parameters an intrinsic's immediates come from ([`Callee::Unbound`]), in its body or
    /// in one it calls: each call gives them as constants, which only a copy of its own can read.
    pub binds: Vec<ArgIdx>,
    /// The inliner and the machine can take it: every call of it, and its thread memory.
    shares: bool,
}

/// The call graph under the entry, callees before callers: the entry is the last node.
pub(super) struct Graph(pub Vec<Node>);

/// Whether `f`'s thread memory has a size the machine can give it: every `alloca` of a constant
/// count.
fn fixed_memory(f: &Function) -> bool {
    f.body.as_ref().is_some_and(|body| {
        !body.insts.values().any(|i| {
            matches!(i.kind, InstKind::Alloca { count, .. } if !matches!(count, Value::Const(_)))
        })
    })
}

/// Whether `kind` is an operation among threads, or may become one: a barrier, a simdgroup's or
/// quad's operation, a work-group copy, a derivative, or a call through a pointer. One whose
/// immediates inlining binds, as OpenCL C's `barrier(flags)` is, is one before too.
pub(super) fn meets(kind: &InstKind) -> bool {
    let InstKind::Call(call) = kind else {
        return false;
    };
    match &call.callee {
        Callee::Air { op, .. }
        | Callee::Unbound {
            template: Template::Air(op),
            ..
        } => matches!(
            op,
            AirIntrinsic::Sync(Sync::Barrier { .. })
                | AirIntrinsic::Group(_)
                | AirIntrinsic::IsUniform(_)
                | AirIntrinsic::SimdMatrix(_)
                | AirIntrinsic::AsyncCopy(_)
                | AirIntrinsic::GroupCopy(_)
                | AirIntrinsic::Derivative(_)
        ),
        Callee::Llvm { op, .. }
        | Callee::Unbound {
            template: Template::Llvm(op),
            ..
        } => matches!(op, LlvmIntrinsic::Agx(_)),
        Callee::Indirect { .. } => true,
        Callee::Direct(_) | Callee::UnknownIntrinsic(_) => false,
    }
}

/// The allocation of `body` that `v` addresses, through the address steps between.
fn allocation(body: &Body, mut v: Value, m: &mut Meter) -> Result<Option<InstId>, Error> {
    for _ in 0..=body.insts.len() {
        m.tick(1)?;
        let Value::Inst(i) = v else {
            return Ok(None);
        };
        match body.insts.get(i).map(|inst| &inst.kind) {
            Some(InstKind::Alloca { .. }) => return Ok(Some(i)),
            Some(InstKind::Gep { base, .. }) => v = *base,
            Some(InstKind::Cast { v: of, .. }) => v = *of,
            _ => return Ok(None),
        }
    }
    Ok(None)
}

/// Whether `f` puts an address in an object another function reads ([`Node::hands`]).
fn hands(
    funcs: &Arena<FuncId, Function>,
    types: &TypeTable,
    consts: &ConstTable,
    f: FuncId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let f = (funcs.get(f)).ok_or_else(|| invariant("a function out of range"))?;
    let body = (f.body.as_deref()).ok_or_else(|| invariant("a callee without a body"))?;
    let Some(Type::Function { params, .. }) = types.get(f.ty) else {
        return Err(invariant("a function without a function type"));
    };
    let address = |v: Value| {
        let ty = body.value_ty(consts, params, v);
        ty.is_some_and(|ty| types.holds_pointer(ty))
    };
    // The function's own objects that hold an address: by their type, whoever fills them, or by what
    // is stored in them.
    let mut own_objects: BTreeSet<InstId> = BTreeSet::new();
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        let own = match &inst.kind {
            InstKind::Alloca { ty, .. } if types.holds_pointer(*ty) => i,
            InstKind::Store { val, ptr, .. } if address(*val) => match allocation(body, *ptr, m)? {
                Some(own) => own,
                None => return Ok(true),
            },
            _ => continue,
        };
        if own_objects.insert(own) {
            hold(m, held, std::mem::size_of::<InstId>() * 2)?;
        }
    }
    if own_objects.is_empty() {
        return Ok(false);
    }
    let mut out = Vec::new();
    for inst in body.insts.values() {
        m.tick(1)?;
        match &inst.kind {
            InstKind::Gep { .. } | InstKind::Cast { .. } | InstKind::Load { .. } => {}
            InstKind::Store { val, .. } => out.push(*val),
            kind => kind.for_each_value(|v| out.push(v)),
        }
        for v in out.drain(..) {
            if allocation(body, v, m)?.is_some_and(|own| own_objects.contains(&own)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// How the operands `positions` of a call with `args` come to constants.
enum Constants {
    /// They are, but for those that are parameters of the function that makes the call: these.
    Given(Vec<ArgIdx>),
    /// Another is a value the function makes, which specialization may yet work out.
    Made,
}

impl Constants {
    fn of(args: &[Value], positions: impl Iterator<Item = usize>) -> Constants {
        let mut given = Vec::new();
        for value in positions.filter_map(|p| args.get(p)) {
            match value {
                Value::Const(_) => {}
                Value::Arg(a) => given.push(*a),
                Value::Inst(_) => return Constants::Made,
            }
        }
        Constants::Given(given)
    }
}

impl Node {
    /// Take in that a call in the body reads immediates as `read` tells. Where one is made in the
    /// function, nothing tells what a copy would have it be, so the kernel keeps every copy.
    fn reads(&mut self, read: Constants, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
        match read {
            Constants::Made => self.made = true,
            Constants::Given(given) => {
                for a in given {
                    if !self.binds.contains(&a) {
                        hold(m, held, std::mem::size_of::<ArgIdx>() * 2)?;
                        self.binds.push(a);
                    }
                }
            }
        }
        Ok(())
    }
}

impl Graph {
    /// The call graph under `entry`; `None` where it has a cycle or a call the inliner refuses, which
    /// inlining then names.
    pub fn of(
        funcs: &Arena<FuncId, Function>,
        (types, consts): (&TypeTable, &ConstTable),
        entry: FuncId,
        m: &mut Meter,
        held: &mut usize,
    ) -> Result<Option<Graph>, Error> {
        // 0 = unvisited, 1 = on the stack, `n + 2` = node `n`.
        let mut state = filled(m, held, funcs.len(), 0usize)?;
        let mut nodes: Vec<Node> = Vec::new();
        let mut stack = vec![(entry, false)];
        while let Some((f, done)) = stack.pop() {
            let function = funcs
                .get(f)
                .ok_or_else(|| invariant("a function out of range"))?;
            let body =
                (function.body.as_deref()).ok_or_else(|| invariant("a callee without a body"))?;
            let seen = (state.get_mut(f.index())).ok_or_else(|| invariant("function ids"))?;
            if !done {
                match *seen {
                    0 => *seen = 1,
                    1 => return Ok(None),
                    _ => continue,
                }
                hold(m, held, std::mem::size_of::<(FuncId, bool)>())?;
                stack.push((f, true));
                for inst in body.insts.values() {
                    m.tick(1)?;
                    let Some(g) = inlined_callee(funcs, &inst.kind) else {
                        continue;
                    };
                    if !takes(funcs, types, g, &inst.kind) {
                        return Ok(None);
                    }
                    match state.get(g.index()) {
                        Some(0) => {
                            hold(m, held, std::mem::size_of::<(FuncId, bool)>())?;
                            stack.push((g, false));
                        }
                        Some(1) => return Ok(None),
                        _ => {}
                    }
                }
                continue;
            }
            let mut node = Node {
                func: f,
                own: body.insts.len() as u64,
                calls: Vec::new(),
                meets: false,
                hands: hands(funcs, types, consts, f, m, held)?,
                made: false,
                binds: Vec::new(),
                shares: fixed_memory(function),
            };
            for inst in body.insts.values() {
                m.tick(1)?;
                node.meets |= meets(&inst.kind);
                if let InstKind::Call(call) = &inst.kind {
                    if let Callee::Unbound { template, .. } = &call.callee {
                        let read = Constants::of(&call.args, template.immediates());
                        node.reads(read, m, held)?;
                    }
                }
                let Some(g) = inlined_callee(funcs, &inst.kind) else {
                    continue;
                };
                let at = (state.get(g.index()).copied())
                    .and_then(|s| s.checked_sub(2))
                    .ok_or_else(|| invariant("a callee listed after its caller"))?;
                if let (InstKind::Call(call), Some(callee)) = (&inst.kind, nodes.get(at)) {
                    let read = callee.binds.iter().map(|a| a.index());
                    node.reads(Constants::of(&call.args, read), m, held)?;
                }
                match node.calls.iter_mut().find(|(n, _)| *n == at) {
                    Some((_, count)) => *count += 1,
                    None => {
                        hold(m, held, std::mem::size_of::<(usize, u64)>() * 2)?;
                        node.calls.push((at, 1));
                    }
                }
            }
            if let Some(seen) = state.get_mut(f.index()) {
                *seen = nodes.len() + 2;
            }
            node.shares &= node.binds.is_empty();
            hold(m, held, std::mem::size_of::<Node>() * 2)?;
            nodes.push(node);
        }
        Ok(Some(Graph(nodes)))
    }

    /// The instructions of the bodies kept where the nodes `shared` marks are shared, and of each
    /// other function what sharing it too would save, its calls counted.
    fn sizes(&self, shared: &[bool], m: &mut Meter) -> Result<(u64, Vec<u64>), Error> {
        let kept = |n: usize| shared.get(n).copied().unwrap_or(false) || n + 1 == self.0.len();
        let mut whole: Vec<u64> = Vec::with_capacity(self.0.len());
        for node in &self.0 {
            m.tick(1 + u32::try_from(node.calls.len()).unwrap_or(u32::MAX))?;
            let copied = node.calls.iter().filter(|(g, _)| !kept(*g));
            whole.push(copied.fold(node.own, |sum, &(g, count)| {
                let of = whole.get(g).copied().unwrap_or(0);
                sum.saturating_add(count.saturating_mul(of))
            }));
        }
        let mut copies: Vec<u64> = (0..self.0.len()).map(|n| u64::from(kept(n))).collect();
        for (n, node) in self.0.iter().enumerate().rev() {
            m.tick(1 + u32::try_from(node.calls.len()).unwrap_or(u32::MAX))?;
            let of = copies.get(n).copied().unwrap_or(0);
            for &(g, count) in &node.calls {
                if let Some(copies) = copies.get_mut(g).filter(|_| !kept(g)) {
                    *copies = copies.saturating_add(count.saturating_mul(of));
                }
            }
        }
        let total = (whole.iter().enumerate())
            .filter(|&(n, _)| kept(n))
            .fold(0u64, |sum, (_, &of)| sum.saturating_add(of));
        let saves = (whole.iter().zip(&copies).enumerate())
            .map(|(n, (&whole, &copies))| match kept(n) {
                true => 0,
                false => (copies.saturating_sub(1).saturating_mul(whole))
                    .saturating_sub(copies.saturating_mul(Bounds::now().call)),
            })
            .collect();
        Ok((total, saves))
    }

    /// The nodes the entry shares, and the instructions its body then has: none, and all of its
    /// inlined body, where that is of [`WHOLE`] instructions at most or cannot share.
    pub fn shared(&self, m: &mut Meter, held: &mut usize) -> Result<(Vec<bool>, u64), Error> {
        let nodes = &self.0;
        let mut shared = filled(m, held, nodes.len(), false)?;
        let (mut total, mut saves) = self.sizes(&shared, m)?;
        // The entry's own body becomes a part of the machine.
        let shares = nodes.last().is_some_and(|entry| entry.shares);
        if total <= Bounds::now().whole
            || !shares
            || nodes
                .iter()
                .any(|node| node.meets || node.hands || node.made)
        {
            return Ok((shared, total));
        }
        loop {
            let best = (saves.iter().zip(nodes).enumerate())
                .filter(|(_, (&saved, node))| saved > 0 && node.shares)
                .max_by_key(|&(n, (&saved, _))| (saved, std::cmp::Reverse(n)))
                .map(|(n, _)| n);
            let Some(slot) = best.and_then(|n| shared.get_mut(n)) else {
                return Ok((shared, total));
            };
            *slot = true;
            (total, saves) = self.sizes(&shared, m)?;
        }
    }
}

/// Whether `entry`'s inlined body passes [`WHOLE`] instructions and an intrinsic in its own body
/// takes an immediate from a value the body makes: the memory order Metal's compiler keeps in the
/// thread's memory where it does not optimize, which reading that memory as values makes the
/// constant it is.
pub(super) fn reads_immediates(
    funcs: &Arena<FuncId, Function>,
    types: (&TypeTable, &ConstTable),
    entry: FuncId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<bool, Error> {
    let body = funcs.get(entry).and_then(|f| f.body.as_deref());
    let made = |inst: &Inst| match &inst.kind {
        InstKind::Call(call) => match &call.callee {
            Callee::Unbound { template, .. } => matches!(
                Constants::of(&call.args, template.immediates()),
                Constants::Made
            ),
            _ => false,
        },
        _ => false,
    };
    if !body.is_some_and(|body| body.insts.values().any(made)) {
        return Ok(false);
    }
    let Some(graph) = Graph::of(funcs, types, entry, m, held)? else {
        return Ok(false);
    };
    let none = filled(m, held, graph.0.len(), false)?;
    Ok(graph.sizes(&none, m)?.0 > Bounds::now().whole)
}

/// The functions `entry` shares, in ascending order, and the activations the longest chain of
/// calls to them has, the entry's included: none where its inlined body is of [`WHOLE`]
/// instructions at most.
pub(super) fn choose(
    funcs: &Arena<FuncId, Function>,
    types: (&TypeTable, &ConstTable),
    entry: FuncId,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<(Vec<FuncId>, u64)>, Error> {
    let Some(graph) = Graph::of(funcs, types, entry, m, held)? else {
        return Ok(None);
    };
    let nodes = &graph.0;
    let (shared, total) = graph.shared(m, held)?;
    if !shared.contains(&true) {
        return Ok(None);
    }
    m.cap(Limit::InlinedInstructions, total)?;
    // Per node, the activations of the longest chain of calls from it.
    let mut deep: Vec<u64> = Vec::with_capacity(nodes.len());
    for (node, &shared) in nodes.iter().zip(&shared) {
        let under = node.calls.iter().filter_map(|&(g, _)| deep.get(g)).max();
        deep.push(under.copied().unwrap_or(0) + u64::from(shared));
    }
    let mut chosen: Vec<FuncId> = (nodes.iter().zip(&shared))
        .filter(|&(_, &shared)| shared)
        .map(|(node, _)| node.func)
        .collect();
    chosen.sort_unstable();
    let deep = deep.last().copied().unwrap_or(0) + 1;
    Ok(Some((chosen, deep)))
}
