//! The emulated simdgroup tier (`Tier::Emulated`): 32-lane simdgroups of a kernel whose device
//! cannot run them on subgroups, realized through workgroup memory.
//!
//! **Layout.** Simdgroup `k` is the linear threads `[32k, 32k + 32)` of the threadgroup (Metal
//! lane `lin & 31`, as the dispatch builtins derive it from the linear local index `lin`), and a
//! quad the threads `[4q, 4q + 4)`. The Vulkan subgroup plays no part: no subgroup instruction is
//! emitted, so the tier needs no subgroup feature and no subgroup size.
//!
//! **Exchange.** An operation that reads other lanes publishes the values it moves: each lane
//! stores its words at `scratch[lin · W + i]`, a workgroup barrier makes them visible, each lane
//! reads the words of the lanes it needs, and a second workgroup barrier keeps the next exchange
//! from overwriting them before every lane has read. `W` is the widest exchange of the function
//! (words per lane: one per lane of each value it moves; Metal moves no 64-bit value between
//! lanes, so a 64-bit form is not lowered), and the scratch is a `u32` array of `W · ⌈N / 32⌉ · 32`
//! words, `N = sx·sy·sz` the threadgroup's threads (the local-size specialization constants), so
//! every lane index a simdgroup of the threadgroup names is inside it. Loads and stores carry the
//! memory model's coherence and the barriers its semantics (`NonPrivatePointer` and
//! `MakeAvailable`/`MakeVisible` under the Vulkan model), as the threadgroup arena's do.
//!
//! **Exactness.** A workgroup barrier is defined only where every invocation of the workgroup
//! executes it, so every operation that exchanges or synchronizes lanes must run in
//! workgroup-uniform control flow. In a block [`super::uniform`] proves uniform every thread of
//! the threadgroup executes the operation, so the active lanes of a simdgroup are exactly its
//! lanes below `N` (the last simdgroup of a threadgroup whose size is not a multiple of 32 is
//! partially occupied, as in Metal; in a kernel's partial threadgroup, `N` is the threads Metal
//! runs in it, and the invocations past them walk to each exchange never live, as
//! `super::divergent` walks them). A kernel with an operation in any other block is emitted
//! predicated ([`super::divergent`]): every invocation executes the operation, and the invocations
//! that do not execute it in the source publish an inactive flag beside their words
//! (`EmitCx::active`), so the active lanes are the lanes below `N` whose flag is set; a read of a
//! source lane that is not active (past `N`, or below it with its flag clear) reads the calling
//! lane's words ([`Emu::read`]), reductions and prefix sums fold only active lanes (in the tree
//! forms an inactive lane takes part with the operation's identity, `-0` for a float sum, and in a
//! float min or max, which is idempotent, with the first active lane's operand instead, so no NaN
//! reaches `NMin` or `NMax`), and votes, `is_first`, `broadcast_first`, and the quad's first lane
//! and mask read the active lanes' word. [`vote`] decides whether any invocation of the workgroup
//! is still in a predicated loop. In workgroup-uniform blocks:
//!
//! - shuffles and broadcasts read their source lane's words; a source outside the threadgroup (a
//!   lane of a partial simdgroup past `N`) reads the calling lane's words ([`Emu::read`]), so no
//!   read uses words no lane wrote; what it reads there is unspecified, since a thread reads only
//!   from an active thread (MSL 4.1 section 6.10.2), and the value is not promised; relative
//!   shuffles keep Metal's rule of reading the calling lane where the source leaves the simdgroup
//!   or quad;
//! - simdgroup reductions combine the lanes below `N` in a tree of five exchange rounds
//!   (`tree_fold`): exact for integers, a narrow float sum rounded after each addition (for `half`,
//!   Metal's tree, `group::half_tree`), and another float sum's association order the tree's
//!   (`ReductionOrder` is recorded as in every tier); prefix
//!   sums take five rounds too (`tree_scan`; a float exclusive sum shifts the operands one lane
//!   first), exact for integers and associated as the rounds for floats;
//! - votes and ballots OR each lane's bit into the simdgroup's word (bit `i` is Metal lane `i`)
//!   with workgroup atomics (`Emu::gather_bits`), and a quad's votes into its first lane's word;
//!   `is_first` is lane 0 (always below `N`), and `quad_active_threads_mask` the quad's lanes below
//!   `N`;
//! - the simdgroup-matrix and AGX multiply-adds publish their four `f32` cells once and read
//!   them for every step (`matrix::tile_mad`) through the same rule: a lane past `N`, or in a
//!   divergent block one that is not live, is read through the calling lane, and the product is
//!   promised only where the whole simdgroup takes part (MSL 4.1 section 2.4);
//! - a simdgroup barrier is a workgroup barrier with the Metal flags' memories, which orders a
//!   superset of the simdgroup's threads; a simdgroup-scope fence orders at workgroup scope for
//!   the same reason (`sync::barrier`).
//!
//! **Memory.** The scratch takes `4 · W · 32` bytes per simdgroup beside the kernel's own
//! threadgroup memory, the arena the module declares ([`arena_bytes`]: whole words and at least
//! `MIN_ARENA_BYTES`). Where the static arena leaves no room for even one simdgroup's scratch
//! and holds the exchange of the most threads the device runs, the exchange borrows the arena's
//! own words and no scratch is declared ([`can_borrow_arena`]): invocation `lin` saves words
//! `lin + i · N` of the arena, exchanges through them and restores them, each step between
//! workgroup barriers ([`with_borrowed_arena`]). `N` there is the workgroup's threads, also in a
//! partial threadgroup's walk, so no two invocations share a word. It is the form of a kernel no
//! other form runs, at four barriers more an exchange. A kernel with a scratch depends on
//! `RuntimeFact::SimdgroupEmulation{bytes_per_simdgroup, arena}`: the consumer checks every
//! dispatch region's total (the arena with the `[[threadgroup(n)]]` lengths, and the scratch of its
//! simdgroups); the pipeline's `max_total_threads_per_threadgroup` is at most the threads whose
//! scratch fits beside the static arena, and its `static_threadgroup_memory_length` is the kernel's
//! own, as Metal reports it, so a dispatch whose threadgroup memory lengths fit beside that length
//! but not beside the scratch of its simdgroups is refused (the device's gap).
//!
//! **Reconvergence**. The emulated operations exchange through workgroup memory between workgroup
//! barriers in workgroup-uniform control flow (predicated where the source diverges), so no result
//! depends on how subgroups reconverge: an entry whose only tangled instructions are emulated ones
//! declares no reconvergence mode, not even in a re-entered loop (`super::reentry`), and records
//! no `PrecisionNote::DeviceReconvergence`.

use crate::air::intrinsics::{GroupOp, MemFlags};
use crate::air::ir::{BinOp as AirBin, ValueId};
use crate::budget::Meter;
use crate::error::{Error, Feature, LowerFamily, Unsupported};
use crate::lower::arith::legal::{Form, Held};
use crate::lower::arith::{narrow, ops};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::lower::strategy::Strategy;
use crate::lower::sync::barrier::{self, BarrierStrategy};
use crate::lower::sync::memory_model;
use crate::memory::arena::MIN_ARENA_BYTES;
use crate::memory::leaf::Coherence;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::sym::{SpecKey, Stage};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::{BResult, BuildError, Dangling};
use crate::spirv::ids::{ConstId, DemoteTy, GlobalId, TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConstBits, Contraction, ConvOp, GlslOp, GroupArith, MemAccess, MemoryOrder, Scope,
    Semantics, SpecOp, StorageClass, Type,
};

use super::agx::AgxStrategy;
use super::divergent;
use super::group::{
    bin_k, fill_source, minus_zero_unless, move_source, nth, post, pre, quad_tree,
    sixteen_bit_half, Exchange, Lane, SIMD_WIDTH,
};
use super::matrix::MatrixStrategy;
use super::{GroupPlan, ReconvergenceMode, SimdStrategy};

fn dangling() -> BuildError {
    BuildError::Dangling(Dangling::Value(SValue::new(u32::MAX)))
}

/// The words one lane publishes for a value of form `f`: one per lane (a lane of 32 bits or
/// fewer, a `bool` included).
fn form_words(f: Form) -> u32 {
    u32::from(f.lanes)
}

/// The form of the values group operation `g` moves between lanes, if it moves any: a vote or a
/// ballot moves its predicate; `is_first` and the quad's active mask move nothing (lane 0 and the
/// quad's first lane are known, and the active lanes are those below the thread count).
fn moved(g: &GroupPlan) -> Option<Form> {
    use GroupOp as G;
    match g.op {
        G::IsFirst | G::ActiveThreadsMask => None,
        G::All | G::Any | G::Ballot => Some(Form {
            held: Held::Bool,
            lanes: 1,
        }),
        _ => Some(g.form),
    }
}

/// The words one lane publishes for group operation `g` (a shuffle-and-fill publishes its data
/// and its fill).
fn group_words(g: &GroupPlan) -> u32 {
    let per = moved(g).map_or(0, form_words);
    match g.op {
        GroupOp::ShuffleAndFillUp | GroupOp::ShuffleAndFillDown => 2 * per,
        _ => per,
    }
}

/// The words the matrix and AGX multiply-adds publish: two `a` and two `b` cells, `f32` each.
pub(super) const TILE_WORDS: u32 = 4;

/// The words one lane publishes for strategy `s`, when `s` exchanges values between lanes.
fn exchange_words(s: &Strategy) -> Option<u32> {
    match s {
        Strategy::Simd(s) => simd_words(s),
        _ => None,
    }
}

pub(super) fn simd_words(s: &SimdStrategy) -> Option<u32> {
    match s {
        SimdStrategy::Group(g) => Some(group_words(g)),
        SimdStrategy::Matrix(MatrixStrategy::Mac(_))
        | SimdStrategy::Agx(AgxStrategy::MatMad(_)) => Some(TILE_WORDS),
        _ => None,
    }
}

/// The words one lane publishes for strategy `s` in a divergent block of a predicated kernel: its
/// values and its active flag, which every group operation reads (a vote's lanes, a shuffle's
/// source, the first active lane) and a multiply-add's cell reads ([`Emu::read`]). A barrier
/// publishes nothing.
fn predicated_words(s: &Strategy) -> Option<u32> {
    exchange_words(s).map(|words| words + 1)
}

/// Whether strategy `s` exchanges values or synchronizes between the lanes of a simdgroup, so
/// that the emulated tier emits workgroup barriers for it.
pub(super) fn emulated_site(s: &Strategy) -> bool {
    match s {
        Strategy::Barrier(BarrierStrategy::Barrier(b)) => b.scope == Scope::Subgroup,
        _ => exchange_words(s).is_some(),
    }
}

/// The scratch bytes one simdgroup of a function publishing `words` per lane takes
/// (`4 · words · 32`).
pub fn bytes_per_simdgroup(words: u32) -> u64 {
    4 * u64::from(words) * u64::from(SIMD_WIDTH)
}

/// The threadgroup memory beside the scratch when the module's arena, whose static part is
/// `arena` (`None`: no arena is declared), holds `regions` more bytes of specialized
/// `[[threadgroup(n)]]` regions: the arena's `u32` array, whole words and at least 32 bytes
/// (`MIN_ARENA_BYTES`).
pub fn arena_bytes(arena: Option<u32>, regions: u64) -> u64 {
    match arena {
        Some(s) => (u64::from(s).saturating_add(regions))
            .next_multiple_of(4)
            .max(MIN_ARENA_BYTES),
        None => regions,
    }
}

/// Complete an emulated kernel's selection. A kernel whose emulated sites and threadgroup barriers
/// are all in workgroup-uniform control flow exchanges; any other is planned predicated
/// (`divergent::plan`, which adds the values its guards separate to the block-crossing values
/// `cross`; a matrix or AGX multiply-add in a divergent block publishes its live flag, and reads a
/// lane that is not active through the calling lane). The static arena with one simdgroup's
/// scratch must fit `maxComputeSharedMemorySize` unless the arena can also hold the exchange.
/// A function with separate scratch depends on
/// `RuntimeFact::SimdgroupEmulation`. An entry whose only tangled instructions are emulated sites
/// keeps no reconvergence mode. A kernel of
/// partial threadgroups with any of the tier's synchronizations is planned predicated too, its
/// walk starting from Metal's threads (`Predication::partial_groups`), whose count is the `N` of
/// its exchanges ([`Emu`]).
///
/// A refusal changes nothing of `cx` or `cross`, so a kernel the emulated tier refuses can take
/// another tier (`simd::widest_pin`'s).
pub fn check(
    cx: &mut SelectCx<'_>,
    strategy: &[Option<Strategy>],
    cross: &mut Vec<(ValueId, DemoteTy)>,
    m: &mut Meter,
) -> Result<(), Error> {
    // Metal moves no 64-bit value between lanes, and AIR has no `double` group operation, so no
    // exchange of a 64-bit form is lowered.
    let wide = strategy.iter().flatten().any(|s| match s {
        Strategy::Simd(SimdStrategy::Group(g)) => moved(g).is_some_and(|f| f.container() == 64),
        _ => false,
    });
    if wide {
        return Err(Unsupported::not_implemented(Feature::Lowering(LowerFamily::Simd)).into());
    }
    // A kernel's partial threadgroups (`LoweringInputs::partial_threadgroups`) walk their
    // invocations past Metal's threads to each synchronization, as on the subgroup tiers
    // (`divergent::barriers`): they take part in the exchanges, never live.
    let partial = cx.stage == Stage::Kernel
        && cx.families.mesh.partial_groups
        && strategy.iter().flatten().any(divergent::is_sync);
    // The guards' demotions join `cross` only once nothing refuses.
    let set = divergent::SyncSet::Emulated;
    let u = cx.uniformity(m)?;
    let planned = match partial || divergent::separated(cx, strategy, u, set) {
        false => None,
        true => Some(divergent::plan(cx, strategy, u, set, m)?),
    };
    let (predication, demoted) = match planned {
        Some((mut p, extra)) => {
            p.partial_groups = partial;
            (Some(p), Some(extra))
        }
        None => (None, None),
    };
    // An emulated site's result does not depend on subgroup reconvergence.
    let other_tangled = cx.tangled.iter().any(|&v| {
        !strategy
            .get(v.index())
            .and_then(Option::as_ref)
            .is_some_and(emulated_site)
    });
    // The widest exchange: a site of a divergent block also publishes its lane's active flag (in
    // a uniform block every invocation is live or none is, so every lane is active and no flag
    // is published), and a predicated kernel's workgroup votes use the first word of the
    // scratch.
    let mut words = 0u32;
    for (b, block) in cx.body.blocks.iter() {
        let divergent = predication.as_ref().is_some_and(|p| !p.is_uniform(b));
        for id in block.inst_ids() {
            let w = match super::strategy_at(cx, strategy, id) {
                Some(s) if divergent => predicated_words(s),
                Some(s) => exchange_words(s),
                None => None,
            };
            words = words.max(w.unwrap_or(0));
        }
    }
    if predication.is_some() {
        words = words.max(1);
    }
    let fact = if words == 0 {
        None
    } else {
        let per_simdgroup = bytes_per_simdgroup(words);
        // The arena the module declares (`access::local::use_arena` checked its static part) and
        // its typed threadgroup objects.
        let arena = crate::lower::access::local::static_workgroup_bytes(cx);
        let used = arena_bytes(arena, 0);
        let limit = crate::lower::mesh::workgroup_limit(cx);
        if can_borrow_arena(cx, per_simdgroup, limit.available.saturating_sub(used)) {
            cx.families.simd.borrow_arena = true;
            None
        } else {
            limit.check(used.saturating_add(per_simdgroup))?;
            Some(RuntimeFact::SimdgroupEmulation {
                bytes_per_simdgroup: u32::try_from(per_simdgroup).unwrap_or(u32::MAX),
                arena,
            })
        }
    };
    if let Some(extra) = demoted {
        divergent::demote(cross, extra);
    }
    if !other_tangled {
        cx.families.simd.mode = ReconvergenceMode::None;
        cx.families.simd.implementation_defined = false;
        cx.families.simd.reentry = None;
        cx.families.simd.apart.clear();
    }
    cx.families.simd.exchange_words = words;
    cx.families.simd.predication = predication;
    if let Some(fact) = fact {
        cx.facts.insert(fact);
    }
    Ok(())
}

/// Whether the exchanges of a kernel, `per_simdgroup` bytes for each simdgroup, borrow its static
/// threadgroup arena: one simdgroup's scratch does not fit in the `free` bytes beside it, and the
/// arena holds the words of the most threads the device runs in a workgroup, so every slot of every
/// local size lies inside it. Only the arena's own words serve: a typed threadgroup object is no
/// `u32` array, a `[[threadgroup(n)]]` region's length is the encoder's, and an imageblock is not
/// the kernel's array.
fn can_borrow_arena(cx: &SelectCx<'_>, per_simdgroup: u64, free: u64) -> bool {
    let threads = cx
        .profile
        .fields()
        .limits
        .max_compute_work_group_invocations;
    let bytes = u64::from(threads.div_ceil(SIMD_WIDTH)) * per_simdgroup;
    cx.stage == Stage::Kernel
        && !crate::lower::access::tile::is_tile(cx)
        && per_simdgroup > free
        && cx.families.access.local.tg.as_ref().is_some_and(|tg| {
            tg.regions.is_empty() && tg.imageblock.is_none() && tg.static_size >= bytes
        })
}

/// The emulated tier's module-scope objects: the threadgroup's thread count, the scratch, and the
/// condition its barriers run under.
#[derive(Clone, Copy, Debug)]
pub struct Declared {
    /// `sx·sy·sz`, an `OpSpecConstantOp`.
    pub threads: ConstId,
    /// The scratch array, when the function exchanges values and borrows no arena.
    pub scratch: Option<GlobalId>,
    /// `1 < sx·sy·sz`, an `OpSpecConstantOp`, where the function exchanges values: each exchange
    /// and vote barrier runs only where it holds, a branch the specialization decides, so a
    /// threadgroup of one thread exchanges with itself alone, in program order, and executes none
    /// of them.
    pub several: Option<ConstId>,
}

/// Declare the thread count and, for a function that exchanges `words` per lane, the scratch
/// in `Workgroup` memory: one slot per lane of `(N + 31) & ~31`, a `u32` or, for more than one
/// word, a `u32[words]`, so a word's pointer is one access chain at the lane and the constant
/// word with no slot arithmetic, and the condition `1 < N` its barriers run under. The
/// local-size constants are the dispatch family's for the `stage` (`SpecKey::dispatch_keys`,
/// default 1). A function whose exchanges borrow the arena (`borrow`) declares no scratch.
pub fn declare(
    mb: &mut ModuleBuilder,
    stage: Stage,
    words: u32,
    borrow: bool,
) -> BResult<Declared> {
    let u32_ = mb.uint_ty(32)?;
    let threads = threads(mb, u32_, stage)?;
    if words == 0 {
        return Ok(Declared {
            threads,
            scratch: None,
            several: None,
        });
    }
    let one = mb.u32_const(1)?;
    let bool_ = mb.ty(Type::Bool)?;
    let several = Some(mb.spec_op(SpecOp::ULessThan, bool_, &[one, threads])?);
    if borrow {
        return Ok(Declared {
            threads,
            scratch: None,
            several,
        });
    }
    let padded = padded(mb, u32_, threads)?;
    let slot = if words == 1 {
        u32_
    } else {
        let w = mb.u32_const(words)?;
        mb.ty(Type::Array {
            elem: u32_,
            len: w,
            stride: None,
        })?
    };
    let ty = mb.ty(Type::Array {
        elem: slot,
        len: padded,
        stride: None,
    })?;
    let scratch = mb.plain_global(StorageClass::Workgroup, ty, None)?;
    Ok(Declared {
        threads,
        scratch: Some(scratch),
        several,
    })
}

/// The threads of the threadgroup of a `stage` entry, `sx·sy·sz`.
fn threads(mb: &mut ModuleBuilder, u32_: TypeId, stage: Stage) -> BResult<ConstId> {
    let [sx, sy, sz] = SpecKey::dispatch_keys(stage)
        .local
        .map(|k| mb.spec(k, u32_, ConstBits(1)));
    let xy = mb.spec_op(SpecOp::IMul, u32_, &[sx?, sy?])?;
    mb.spec_op(SpecOp::IMul, u32_, &[xy, sz?])
}

/// `threads` rounded up to whole simdgroups.
fn padded(mb: &mut ModuleBuilder, u32_: TypeId, threads: ConstId) -> BResult<ConstId> {
    let up = mb.u32_const(SIMD_WIDTH - 1)?;
    let mask = mb.u32_const(!(SIMD_WIDTH - 1))?;
    let padded = mb.spec_op(SpecOp::IAdd, u32_, &[threads, up])?;
    mb.spec_op(SpecOp::BitwiseAnd, u32_, &[padded, mask])
}

/// The emulated tier's exchange state in the open block.
#[derive(Clone, Copy, Debug)]
pub struct Emu {
    /// The threadgroup's threads: `N`, or, in a partial threadgroup's walk, the threads Metal runs
    /// in it (`EmitCx::entry_threads`), so the lanes past them are outside it as the lanes past
    /// `N` are.
    n: SValue,
    /// The scratch, or the arena the exchanges borrow.
    scratch: Option<GlobalId>,
    /// The workgroup's threads, where the exchanges borrow the arena: the words from one of a
    /// lane's words to its next.
    pitch: Option<ConstId>,
    /// Words per lane.
    stride: u32,
    coherence: Coherence,
    sem: Semantics,
    /// In a divergent block of a predicated kernel, the calling lane's live flag, which every
    /// exchange publishes after its values: a lane whose flag is clear is inactive. `None`: every
    /// lane inside the threadgroup is active.
    active: Option<SValue>,
    /// `1 < N`, where the function exchanges values ([`Declared::several`]).
    several: Option<SValue>,
}

/// Words published by [`Emu::publish`]: each value's first word and type, and the index in
/// `layout` of the published active flag, if any.
pub struct Published {
    layout: Vec<(u32, TypeId)>,
    active: Option<usize>,
}

/// The semantics of a barrier that orders threadgroup memory.
fn threadgroup_semantics(cx: &EmitCx<'_>) -> Semantics {
    let flags = MemFlags {
        threadgroup: true,
        ..MemFlags::default()
    };
    let model = barrier::memory_model(cx.plan);
    barrier::semantics(flags, MemoryOrder::AcquireRelease, model)
}

/// The exchange state of the plan's emulated tier.
pub(super) fn emu(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<Emu> {
    let Some(d) = cx.decl.families.simd.emu else {
        return Err(cx.fail("the emulated simdgroup tier is not declared"));
    };
    let n = match cx.entry_threads {
        Some(threads) => threads,
        None => fb.module().const_value(d.threads)?,
    };
    let several = match d.several {
        Some(c) => Some(fb.module().const_value(c)?),
        None => None,
    };
    Ok(Emu {
        n,
        several,
        scratch: if cx.plan.families.simd.borrow_arena {
            cx.decl
                .families
                .access
                .local
                .tg
                .as_ref()
                .and_then(|tg| tg.decl.global)
        } else {
            d.scratch
        },
        pitch: cx.plan.families.simd.borrow_arena.then_some(d.threads),
        stride: cx.plan.families.simd.exchange_words,
        coherence: memory_model::coherence(cx.plan),
        sem: threadgroup_semantics(cx),
        active: cx.active,
    })
}

/// `exchange` through the calling lane's borrowed words of the arena, saved before it and restored
/// after it. Every invocation of the workgroup executes this, the ones that are not live too. The
/// barrier before the save orders it after the program's stores of the words by other threads, the
/// next keeps the exchange from writing a word before its lane saved it, the third keeps the
/// restore after every lane's reads, and the last makes the restored words visible to the program's
/// next accesses by any thread.
pub(super) fn with_borrowed_arena<T>(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    exchange: impl FnOnce(&mut EmitCx<'_>, &mut FunctionBuilder<'_>) -> BResult<T>,
) -> BResult<T> {
    let e = emu(cx, fb)?;
    let lane = cx.decl.families.simd.lane.ok_or_else(dangling)?;
    let lane = fb.module().global_value(lane)?;
    let lane = fb.load(lane, MemAccess::default())?;
    let load = e.coherence.access(fb, MemAccess::default(), false)?;
    let store = e.coherence.access(fb, MemAccess::default(), true)?;
    let mut saved = Vec::with_capacity(e.stride as usize);
    e.barrier(fb)?;
    for i in 0..e.stride {
        let p = e.word_ptr(fb, lane, i)?;
        saved.push((p, fb.load(p, load)?));
    }
    e.barrier(fb)?;
    let value = exchange(cx, fb)?;
    e.barrier(fb)?;
    for (p, word) in saved {
        fb.store(p, word, store)?;
    }
    e.barrier(fb)?;
    Ok(value)
}

/// Whether `live` holds for some invocation of the workgroup: every invocation clears the vote
/// word, a workgroup barrier, each sets it where `live` holds, a barrier, each reads it, and a
/// barrier keeps the next exchange or vote from writing it before every invocation has read. The
/// word is the scratch's first in the emulated tier, and elsewhere one of the walk's own
/// (`simd::Declared::vote`) or its arena's first ([`vote_in_arena`]); it is only reached by atomics,
/// which the barriers order. The result is workgroup uniform; the caller is in workgroup-uniform
/// control flow.
pub fn vote(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, live: SValue) -> BResult<SValue> {
    if let Some(word) = cx.decl.families.simd.vote {
        let sem = threadgroup_semantics(cx);
        let zero = fb.u32_value(0)?;
        let one = fb.u32_value(1)?;
        let p = fb.module().global_value(word)?;
        return vote_at(fb, p, (sem, None), live, (zero, one));
    }
    let walk = cx.plan.families.simd.predication.as_ref();
    if walk.is_some_and(|p| p.vote == divergent::Vote::Arena) {
        return vote_in_arena(cx, fb, live);
    }
    let vote = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>| {
        let e = emu(cx, fb)?;
        let zero = fb.u32_value(0)?;
        let one = fb.u32_value(1)?;
        let p = e.word_ptr(fb, zero, 0)?;
        vote_at(fb, p, (e.sem, e.several), live, (zero, one))
    };
    if cx.plan.families.simd.borrow_arena {
        with_borrowed_arena(cx, fb, vote)
    } else {
        vote(cx, fb)
    }
}

/// [`vote`] in the first word of the function's threadgroup arena (`divergent::Vote::Arena`), which
/// every invocation holds meanwhile. A barrier orders the save after the program's stores of the
/// word, and another keeps the vote from clearing it before every invocation has saved it; the
/// vote ends with one, after which each invocation stores the word it saved, the same in all of
/// them and so by an atomic; and the last makes it visible to the program's next access.
fn vote_in_arena(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    live: SValue,
) -> BResult<SValue> {
    let arena = cx.decl.families.access.local.tg.as_ref();
    let arena = arena.and_then(|tg| tg.decl.global).ok_or_else(dangling)?;
    let sem = threadgroup_semantics(cx);
    let zero = fb.u32_value(0)?;
    let one = fb.u32_value(1)?;
    let base = fb.module().global_value(arena)?;
    let p = fb.access_chain(base, &[zero])?;
    guarded_barrier(fb, sem, None)?;
    let held = fb.atomic_load(p, Scope::Workgroup, Semantics::RELAXED)?;
    guarded_barrier(fb, sem, None)?;
    let any = vote_at(fb, p, (sem, None), live, (zero, one))?;
    fb.atomic_store(p, Scope::Workgroup, Semantics::RELAXED, held)?;
    guarded_barrier(fb, sem, None)?;
    Ok(any)
}

/// [`vote`] in the word at `p`, with workgroup barriers of semantics `sem`, each under `several`
/// where it is given ([`guarded_barrier`]).
fn vote_at(
    fb: &mut FunctionBuilder<'_>,
    p: SValue,
    (sem, several): (Semantics, Option<SValue>),
    live: SValue,
    (zero, one): (SValue, SValue),
) -> BResult<SValue> {
    let relaxed = Semantics::RELAXED;
    fb.atomic_store(p, Scope::Workgroup, relaxed, zero)?;
    guarded_barrier(fb, sem, several)?;
    let bit = fb.select(live, one, zero)?;
    fb.atomic(
        crate::spirv::ir::AtomicOp::Or,
        p,
        Scope::Workgroup,
        relaxed,
        bit,
    )?;
    guarded_barrier(fb, sem, several)?;
    let x = fb.atomic_load(p, Scope::Workgroup, relaxed)?;
    guarded_barrier(fb, sem, several)?;
    fb.binary(BinOp::INotEqual, x, zero)
}

/// A workgroup barrier of semantics `sem`, and with `several` (`1 < N`, a specialization
/// constant, so workgroup uniform) only where it holds: one thread orders its own accesses in
/// program order, and a threadgroup of one executes no barrier.
fn guarded_barrier(
    fb: &mut FunctionBuilder<'_>,
    sem: Semantics,
    several: Option<SValue>,
) -> BResult<()> {
    let Some(several) = several else {
        return fb.control_barrier(Scope::Workgroup, Scope::Workgroup, sem);
    };
    let then: ArmFn<'_, ()> = Box::new(move |fb, _| {
        fb.control_barrier(Scope::Workgroup, Scope::Workgroup, sem)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), several, then, None)?;
    Ok(())
}

/// The bytes of the scratch [`declare`] makes for `words` per lane (at least one) in a `stage`
/// entry: `4 · words · ((N + 31) & ~31)`, an `OpSpecConstantOp` of the local-size constants, which
/// the threadgroup arena's room leaves beside it (`memory::arena::TgShape::scratch`).
pub fn scratch_bytes(mb: &mut ModuleBuilder, stage: Stage, words: u32) -> BResult<ConstId> {
    let u32_ = mb.uint_ty(32)?;
    let threads = threads(mb, u32_, stage)?;
    let padded = padded(mb, u32_, threads)?;
    let per_lane = mb.u32_const(words.saturating_mul(4))?;
    mb.spec_op(SpecOp::IMul, u32_, &[padded, per_lane])
}

/// Declare the workgroup word a predicated kernel outside the emulated tier votes in.
pub fn declare_vote(mb: &mut ModuleBuilder) -> BResult<GlobalId> {
    let u32_ = mb.uint_ty(32)?;
    mb.plain_global(StorageClass::Workgroup, u32_, None)
}

impl Emu {
    /// A workgroup barrier over the scratch, where the plan guards it only in a threadgroup of
    /// more than one thread ([`guarded_barrier`]).
    pub fn barrier(&self, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
        guarded_barrier(fb, self.sem, self.several)
    }

    /// A pointer to word `i` of lane `lane`'s slot: the slot's element `i` ([`declare`]), or the
    /// arena's word `lane + i · N` where the exchanges borrow it.
    fn word_ptr(&self, fb: &mut FunctionBuilder<'_>, lane: SValue, i: u32) -> BResult<SValue> {
        let Some(g) = self.scratch else {
            return Err(dangling());
        };
        if i >= self.stride {
            return Err(dangling());
        }
        let base = fb.module().global_value(g)?;
        if let Some(pitch) = self.pitch {
            let pitch = fb.module().const_value(pitch)?;
            let offset = bin_k(fb, BinOp::IMul, pitch, i)?;
            let word = fb.binary(BinOp::IAdd, lane, offset)?;
            fb.access_chain(base, &[word])
        } else if self.stride == 1 {
            fb.access_chain(base, &[lane])
        } else {
            let i = fb.u32_value(i)?;
            fb.access_chain(base, &[lane, i])
        }
    }

    /// Store the words of `vals` in order at the calling lane's slot from word 0 (no active
    /// flag, no barrier); how many they are.
    fn put(&self, fb: &mut FunctionBuilder<'_>, lin: SValue, vals: &[SValue]) -> BResult<u32> {
        let access = self.coherence.access(fb, MemAccess::default(), true)?;
        let mut at = 0u32;
        for v in vals {
            for w in to_words(fb, *v)? {
                let p = self.word_ptr(fb, lin, at)?;
                fb.store(p, w, access)?;
                at += 1;
            }
        }
        Ok(at)
    }

    /// The simdgroup's word of each of `conds`: bit `j` of word `c` is set where Metal lane `j`
    /// (of the lanes that execute this) holds `conds[c]`. Every lane stores `vals` at its slot
    /// from word 0 and atomically clears the `conds.len()` words after them, a workgroup barrier,
    /// each lane atomically ORs its bit into those words of the simdgroup's first lane `base`, a
    /// barrier, and each lane loads them. OR is commutative, so every lane of the simdgroup reads
    /// the same words whatever the order of the atomics. The caller may read `vals` from any lane
    /// of the threadgroup that stored them and closes the exchange with [`Emu::barrier`].
    fn gather_bits(
        &self,
        fb: &mut FunctionBuilder<'_>,
        ln: &Lane,
        base: SValue,
        vals: &[SValue],
        conds: &[SValue],
    ) -> BResult<Vec<SValue>> {
        let lin = ln.l;
        let at = self.put(fb, lin, vals)?;
        let zero = fb.u32_value(0)?;
        let relaxed = Semantics::RELAXED;
        for c in 0..conds.len() as u32 {
            let p = self.word_ptr(fb, lin, at + c)?;
            fb.atomic_store(p, Scope::Workgroup, relaxed, zero)?;
        }
        self.barrier(fb)?;
        let m = ln.metal(fb)?;
        let one = fb.u32_value(1)?;
        let bit = fb.binary(BinOp::ShiftLeftLogical, one, m)?;
        let mut ptrs = Vec::with_capacity(conds.len());
        for (c, cond) in conds.iter().enumerate() {
            let b = fb.select(*cond, bit, zero)?;
            let p = self.word_ptr(fb, base, at + c as u32)?;
            fb.atomic(
                crate::spirv::ir::AtomicOp::Or,
                p,
                Scope::Workgroup,
                relaxed,
                b,
            )?;
            ptrs.push(p);
        }
        self.barrier(fb)?;
        let mut words = Vec::with_capacity(ptrs.len());
        for p in ptrs {
            words.push(fb.atomic_load(p, Scope::Workgroup, relaxed)?);
        }
        Ok(words)
    }

    /// `x` of the simdgroup's first lane (of the lanes from `base`) where `active` holds, or the
    /// calling lane's own where none does, which is then not live.
    fn first_active(
        &self,
        fb: &mut FunctionBuilder<'_>,
        ln: &Lane,
        base: SValue,
        x: SValue,
        active: SValue,
    ) -> BResult<SValue> {
        let ty = fb.value_ty(x)?;
        let words = self.gather_bits(fb, ln, base, &[x], &[active])?;
        let act = nth(&words, 0)?;
        let first = fb.glsl(GlslOp::FindILsb, &[act])?;
        let first = bin_k(fb, BinOp::BitwiseAnd, first, SIMD_WIDTH - 1)?;
        let at = fb.binary(BinOp::BitwiseOr, base, first)?;
        let zero = fb.u32_value(0)?;
        let some = fb.binary(BinOp::INotEqual, act, zero)?;
        let src = fb.select(some, at, ln.l)?;
        let x = self.get(fb, src, ty)?;
        self.barrier(fb)?;
        Ok(x)
    }

    /// The value of type `ty` lane `lane` stored from word 0 of its slot.
    fn get(&self, fb: &mut FunctionBuilder<'_>, lane: SValue, ty: TypeId) -> BResult<SValue> {
        self.load_value(fb, lane, 0, ty)
    }

    /// Store the calling lane's `vals` (and its active flag, in a divergent block) to its slot,
    /// then a workgroup barrier.
    pub fn publish(
        &self,
        fb: &mut FunctionBuilder<'_>,
        lin: SValue,
        vals: &[SValue],
    ) -> BResult<Published> {
        let mut layout = Vec::with_capacity(vals.len() + 1);
        let mut at = 0u32;
        let access = self.coherence.access(fb, MemAccess::default(), true)?;
        let flag = self.active.map(|a| (vals.len(), a));
        for v in vals.iter().copied().chain(flag.map(|(_, a)| a)) {
            let v = &v;
            let ty = fb.value_ty(*v)?;
            let words = to_words(fb, *v)?;
            layout.push((at, ty));
            for w in words {
                if at >= self.stride {
                    return Err(dangling());
                }
                let p = self.word_ptr(fb, lin, at)?;
                fb.store(p, w, access)?;
                at += 1;
            }
        }
        self.barrier(fb)?;
        Ok(Published {
            layout,
            active: flag.map(|(i, _)| i),
        })
    }

    /// Value `i` of `p` as lane `src` published it; a lane outside the threadgroup or inactive
    /// reads the calling lane's. Every read of another lane goes through it: a shuffle's, a
    /// multiply-add's cells (`matrix::tile_mad`), and the reductions', which keep only active
    /// lanes' values. What a shuffle or a multiply-add reads in place of a lane that is not active
    /// is unspecified: a thread reads only from an active thread (MSL 4.1 section 6.10.2), and the
    /// value is not promised.
    pub fn read(
        &self,
        fb: &mut FunctionBuilder<'_>,
        lin: SValue,
        p: &Published,
        i: usize,
        src: SValue,
    ) -> BResult<SValue> {
        self.read_on(fb, lin, p, i, src).map(|(x, _)| x)
    }

    /// Value `i` of `p` as lane `src` published it (the calling lane's where `src` is outside the
    /// threadgroup or inactive), and whether `src` is an active lane of the threadgroup.
    fn read_on(
        &self,
        fb: &mut FunctionBuilder<'_>,
        lin: SValue,
        p: &Published,
        i: usize,
        src: SValue,
    ) -> BResult<(SValue, SValue)> {
        let (first, ty) = p.layout.get(i).copied().ok_or_else(dangling)?;
        let (src, on) = self.source(fb, lin, p, src)?;
        let x = self.load_value(fb, src, first, ty)?;
        Ok((x, on))
    }

    /// Whether lane `src` is an active lane of the threadgroup, and the lane to read in its
    /// place: `src` when it is, else the calling lane.
    fn source(
        &self,
        fb: &mut FunctionBuilder<'_>,
        lin: SValue,
        p: &Published,
        src: SValue,
    ) -> BResult<(SValue, SValue)> {
        let inside = fb.binary(BinOp::ULessThan, src, self.n)?;
        let at = fb.select(inside, src, lin)?;
        let Some(ai) = p.active else {
            return Ok((at, inside));
        };
        let (first, ty) = p.layout.get(ai).copied().ok_or_else(dangling)?;
        let a = self.load_value(fb, at, first, ty)?;
        let no = bool_k(fb, false)?;
        let on = fb.select(inside, a, no)?;
        let at = fb.select(on, src, lin)?;
        Ok((at, on))
    }

    /// The value of type `ty` whose words start at word `first` of lane `lane`'s slot.
    fn load_value(
        &self,
        fb: &mut FunctionBuilder<'_>,
        lane: SValue,
        first: u32,
        ty: TypeId,
    ) -> BResult<SValue> {
        let access = self.coherence.access(fb, MemAccess::default(), false)?;
        let count = word_count(fb, ty)?;
        let mut words = Vec::with_capacity(count as usize);
        for j in 0..count {
            let ptr = self.word_ptr(fb, lane, first + j)?;
            words.push(fb.load(ptr, access)?);
        }
        from_words(fb, ty, &words)
    }

    /// Whether lane `src` is an active lane of the threadgroup: inside it, and, in a divergent
    /// block, with its published active flag set.
    fn on(
        &self,
        fb: &mut FunctionBuilder<'_>,
        lin: SValue,
        p: &Published,
        src: SValue,
    ) -> BResult<SValue> {
        self.source(fb, lin, p, src).map(|(_, on)| on)
    }

    /// Whether lane `src` is inside the threadgroup (active, in uniform control flow).
    fn exists(&self, fb: &mut FunctionBuilder<'_>, src: SValue) -> BResult<SValue> {
        fb.binary(BinOp::ULessThan, src, self.n)
    }
}

fn bool_k(fb: &mut FunctionBuilder<'_>, v: bool) -> BResult<SValue> {
    let ty = fb.module().ty(Type::Bool)?;
    fb.scalar_value(ty, u64::from(v))
}

fn u32_value_ty(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    fb.uint_ty(32)
}

/// The `u32` words of scalar or vector `v` (each component in order, a `bool` as 0 or 1).
fn to_words(fb: &mut FunctionBuilder<'_>, v: SValue) -> BResult<Vec<SValue>> {
    let ty = fb.value_ty(v)?;
    match fb.module().types().get(ty)?.clone() {
        Type::Vector { elem, len } => {
            let mut out = Vec::new();
            for i in 0..u32::from(len) {
                let c = fb.composite_extract(v, &[i])?;
                out.extend(scalar_words(fb, c, elem)?);
            }
            Ok(out)
        }
        _ => scalar_words(fb, v, ty),
    }
}

fn scalar_words(fb: &mut FunctionBuilder<'_>, v: SValue, ty: TypeId) -> BResult<Vec<SValue>> {
    let u32_ = u32_value_ty(fb)?;
    match fb.module().types().get(ty)?.clone() {
        Type::Int { width: 32, .. } | Type::Float { width: 32 } => {
            if ty == u32_ {
                Ok(vec![v])
            } else {
                Ok(vec![fb.convert(ConvOp::Bitcast, v, u32_)?])
            }
        }
        Type::Bool => {
            let (one, zero) = (fb.u32_value(1)?, fb.u32_value(0)?);
            Ok(vec![fb.select(v, one, zero)?])
        }
        _ => Err(dangling()),
    }
}

/// The words of a value of type `ty`: one per component.
fn word_count(fb: &mut FunctionBuilder<'_>, ty: TypeId) -> BResult<u32> {
    match fb.module().types().get(ty)?.clone() {
        Type::Vector { len, .. } => Ok(u32::from(len)),
        _ => Ok(1),
    }
}

/// The value of type `ty` whose words are `words` ([`to_words`]'s inverse).
fn from_words(fb: &mut FunctionBuilder<'_>, ty: TypeId, words: &[SValue]) -> BResult<SValue> {
    match fb.module().types().get(ty)?.clone() {
        Type::Vector { elem, len } => {
            let mut parts = Vec::with_capacity(usize::from(len));
            for i in 0..usize::from(len) {
                let w = words.get(i).copied().ok_or_else(dangling)?;
                parts.push(scalar_from_word(fb, elem, w)?);
            }
            fb.composite_construct(ty, &parts)
        }
        _ => scalar_from_word(fb, ty, nth(words, 0)?),
    }
}

fn scalar_from_word(fb: &mut FunctionBuilder<'_>, ty: TypeId, x: SValue) -> BResult<SValue> {
    let u32_ = u32_value_ty(fb)?;
    match fb.module().types().get(ty)?.clone() {
        Type::Int { width: 32, .. } | Type::Float { width: 32 } if ty == u32_ => Ok(x),
        Type::Int { width: 32, .. } | Type::Float { width: 32 } => {
            fb.convert(ConvOp::Bitcast, x, ty)
        }
        Type::Bool => {
            let zero = fb.u32_value(0)?;
            fb.binary(BinOp::INotEqual, x, zero)
        }
        _ => Err(dangling()),
    }
}

/// `v` published, read from lane `src`, and the exchange closed.
fn one(fb: &mut FunctionBuilder<'_>, ln: &Lane, v: SValue, src: SValue) -> BResult<SValue> {
    let ex = ln.exchange(fb, &[v])?;
    let x = ln.read(fb, &ex, 0, src)?;
    ln.close(fb, ex)?;
    Ok(x)
}

/// A shuffle-and-fill of `g`'s scope (`group::fill_source`): the data and the fill published, each
/// read from the source lane ([`Emu::read`]), and the data taken where the source is inside the
/// segment.
fn shift_and_fill(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    g: &GroupPlan,
    a: &[SValue],
) -> BResult<SValue> {
    let (data, fill, d, modulo) = (nth(a, 0)?, nth(a, 1)?, nth(a, 2)?, nth(a, 3)?);
    let up = g.op == GroupOp::ShuffleAndFillUp;
    let (src, inside) = fill_source(fb, ln, g, up, d, modulo)?;
    let ex = ln.exchange(fb, &[data, fill])?;
    let x = ln.read(fb, &ex, 0, src)?;
    let y = ln.read(fb, &ex, 1, src)?;
    ln.close(fb, ex)?;
    fb.select(inside, x, y)
}

/// A quad prefix sum or product: the quad's lanes read one by one in lane order, Metal's order
/// (measured), each taken where it lies below the calling lane (or is it, inclusive), exists, and
/// in a divergent block is active. The empty answer is the operation's
/// [`identity`]: `-0` for a float sum and 1 for a product, Metal's for the first active lane.
fn quad_scan(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    e: &Emu,
    g: &GroupPlan,
    v: SValue,
    qbase: SValue,
    q: SValue,
) -> BResult<SValue> {
    let inclusive = !super::group::exclusive(g.op);
    let ex = ln.exchange(fb, &[v])?;
    let mut acc = identity(fb, g)?;
    let mut some = None;
    for j in 0..4 {
        let src = bin_k(fb, BinOp::IAdd, qbase, j)?;
        let at = fb.u32_value(j)?;
        let below = if inclusive {
            fb.binary(BinOp::ULessThanEqual, at, q)?
        } else {
            fb.binary(BinOp::ULessThan, at, q)?
        };
        let (y, on) = match e.active {
            None => {
                let on = e.exists(fb, src)?;
                (ln.read(fb, &ex, 0, src)?, on)
            }
            Some(_) => e.read_on(fb, ln.l, published(&ex)?, 0, src)?,
        };
        let take = fb.binary(BinOp::LogicalAnd, below, on)?;
        let c = combine(fb, g, acc, y)?;
        acc = fb.select(take, c, acc)?;
        some = Some(match some {
            Some(s) => fb.binary(BinOp::LogicalOr, s, take)?,
            None => take,
        });
    }
    ln.close(fb, ex)?;
    if let (Some(GroupArith::FAdd), false, Some(some)) = (g.arith, inclusive, some) {
        acc = minus_zero_unless(fb, g.form, some, acc)?;
    }
    post(fb, g, acc)
}

/// `a op b` for the combining operation of a reduction. A `half` sum or product rounds to `half`:
/// the device's 16-bit instruction, kept apart, where the module computes `half` on it
/// (`group::sixteen_bit_half`), else the `f32` operation rounded by the module's rounding
/// ([`narrow::round`]).
pub(super) fn combine(
    fb: &mut FunctionBuilder<'_>,
    g: &GroupPlan,
    a: SValue,
    b: SValue,
) -> BResult<SValue> {
    use GroupArith as A;
    match g.arith.ok_or_else(dangling)? {
        op @ (A::FAdd | A::FMul) if sixteen_bit_half(fb, g.form) => {
            let op = match op {
                A::FAdd => AirBin::FAdd,
                _ => AirBin::FMul,
            };
            ops::f16_binary(fb, op, g.form.lanes, Contraction::Forbidden, a, b)
        }
        A::IAdd => fb.binary(BinOp::IAdd, a, b),
        A::FAdd => {
            let s = fb.binary(BinOp::FAdd, a, b)?;
            narrow::round(fb, g.form, s)
        }
        A::IMul => fb.binary(BinOp::IMul, a, b),
        A::FMul => {
            let p = fb.binary(BinOp::FMul, a, b)?;
            narrow::round(fb, g.form, p)
        }
        A::SMin => fb.glsl(GlslOp::SMin, &[a, b]),
        A::UMin => fb.glsl(GlslOp::UMin, &[a, b]),
        A::FMin => fb.glsl(GlslOp::NMin, &[a, b]),
        A::SMax => fb.glsl(GlslOp::SMax, &[a, b]),
        A::UMax => fb.glsl(GlslOp::UMax, &[a, b]),
        A::FMax => fb.glsl(GlslOp::NMax, &[a, b]),
        A::BitwiseAnd => fb.binary(BinOp::BitwiseAnd, a, b),
        A::BitwiseOr => fb.binary(BinOp::BitwiseOr, a, b),
        A::BitwiseXor => fb.binary(BinOp::BitwiseXor, a, b),
        A::LogicalAnd => fb.binary(BinOp::LogicalAnd, a, b),
        A::LogicalOr => fb.binary(BinOp::LogicalOr, a, b),
        A::LogicalXor => fb.binary(BinOp::LogicalNotEqual, a, b),
    }
}

/// The scratch words an exchange of the emulated tier published.
fn published(ex: &Exchange) -> BResult<&Published> {
    match ex {
        Exchange::Workgroup(p) => Ok(p),
        Exchange::Subgroup(_) => Err(dangling()),
    }
}

/// A quad reduction: the quad's four lanes, each taking part where it exists and in a divergent
/// block is active, combined in Metal's order ([`quad_tree`]).
fn quad_fold(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    e: &Emu,
    g: &GroupPlan,
    v: SValue,
    qbase: SValue,
) -> BResult<SValue> {
    let x = pre(fb, g, v)?;
    let ex = ln.exchange(fb, &[x])?;
    let mut lanes = Vec::with_capacity(4);
    for j in 0..4 {
        let src = bin_k(fb, BinOp::IAdd, qbase, j)?;
        lanes.push(match e.active {
            None => {
                let on = e.exists(fb, src)?;
                (ln.read(fb, &ex, 0, src)?, on)
            }
            Some(_) => e.read_on(fb, ln.l, published(&ex)?, 0, src)?,
        });
    }
    ln.close(fb, ex)?;
    let r = quad_tree(fb, g, &lanes)?;
    post(fb, g, r)
}

/// The simdgroup's 32-bit word of `pred` (bit `j` is Metal lane `j`, set for an active lane
/// whose `pred` holds), and with `act` the word of its active lanes (in a divergent block; `None`
/// otherwise): each lane ORs its bit into the simdgroup's words ([`Emu::gather_bits`]), so the word
/// costs a few instructions instead of a read per lane.
fn word(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    e: &Emu,
    base: SValue,
    pred: SValue,
    act: bool,
) -> BResult<(SValue, Option<SValue>)> {
    let (set, live) = match e.active {
        Some(a) => {
            let no = bool_k(fb, false)?;
            (fb.select(a, pred, no)?, Some(a))
        }
        None => (pred, None),
    };
    let conds: Vec<SValue> = match live {
        Some(a) if act => vec![set, a],
        _ => vec![set],
    };
    let words = e.gather_bits(fb, ln, base, &[], &conds)?;
    e.barrier(fb)?;
    let w = nth(&words, 0)?;
    Ok((w, (conds.len() == 2).then(|| nth(&words, 1)).transpose()?))
}

/// The identity of a reduction's combining operation, of type `ty` (the value `pre` gives): `-0`
/// for a float sum, 1 for a product, and the neutral integer otherwise. A float min or max has none: a NaN is one
/// of `NMin` and `NMax` only under `SignedZeroInfNanPreserve`, without which a device may assume
/// that no operand is a NaN, so their rounds skip an absent partial instead. `-0` is neither a NaN
/// nor an infinity, and `-0 + x` is `x` for every `x` where signed zeros are preserved; where they
/// are not, the device may give any zero sum either sign, the operands' own included, so the
/// identity changes no result the device's arithmetic does not.
fn identity(fb: &mut FunctionBuilder<'_>, g: &GroupPlan) -> BResult<SValue> {
    use GroupArith as A;
    let f = g.form;
    match g.arith.ok_or_else(dangling)? {
        A::FAdd => ops::fsplat(fb, f, -0.0),
        A::FMul => ops::fsplat(fb, f, 1.0),
        A::IMul => ops::splat(fb, f, 1),
        A::IAdd | A::UMax | A::BitwiseOr | A::BitwiseXor => ops::splat(fb, f, 0),
        A::UMin | A::BitwiseAnd => ops::splat(fb, f, u64::from(u32::MAX)),
        A::SMin => ops::splat(fb, f, 0x7FFF_FFFF),
        A::SMax => ops::splat(fb, f, 0x8000_0000),
        _ => Err(dangling()),
    }
}

/// The distances of the simdgroup's tree rounds: 1, 2, 4, 8, and 16.
fn distances() -> impl Iterator<Item = u32> {
    (0..SIMD_WIDTH.trailing_zeros()).map(|r| 1u32 << r)
}

/// A simdgroup reduction as a tree of five exchange rounds. In round `d` (1, 2, 4, 8, 16) each
/// lane publishes its partial, reads the partial of the first lane of its sibling block of `d`
/// lanes (`(lin ^ d) & !(d - 1)`), and combines the lower block's partial with the upper one's
/// where the sibling block holds a contributing lane, else keeps its own. After round `d` every
/// lane holds the reduction of the contributing lanes of its aligned block of `2d` lanes, the
/// same value in each of them, so after five rounds every lane holds the simdgroup's.
///
/// In a workgroup-uniform block the lanes below the thread count contribute, and a block holds
/// one exactly when its first lane is below it. In a divergent block an inactive lane takes part
/// with the operation's [`identity`], except in a float min or max, which has none: there an
/// inactive lane takes part with the operand of the simdgroup's first active lane, which one
/// exchange gathers (`Emu::gather_bits`). `min` and `max` are idempotent, so the copies change no
/// result: the rounds reduce the active lanes' operands and copies of one of them, whose minimum or
/// maximum is the active lanes', no value but an active lane's reaches `NMin` or `NMax` (so no NaN
/// the kernel did not compute), and a `±0` result is the zero of an active lane. Which zero, when
/// the active lanes hold both, is the device's: without `SPV_KHR_float_controls2`, `GLSL.std.450`
/// does not say which operand `NMin` and `NMax` return for equal zeros, so a device that returns
/// the second can answer `+0` where the per-round flags answered `-0` (Metal's choice is not
/// measured). A lane with no active lane in its simdgroup is not live and keeps its own operand.
/// Integer operations are associative and commutative, so the result is exact; a `half` sum or
/// product is Metal's tree (`group::half_tree`); another float sum's association order is the
/// tree's, which `ReductionOrder` (recorded in every tier) allows; a float
/// min or max combines its operands in lane order, so a `±0` tie resolves the same way in every
/// lane.
fn tree_fold(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    e: &Emu,
    g: &GroupPlan,
    v: SValue,
    base: SValue,
) -> BResult<SValue> {
    let lin = ln.l;
    let x = pre(fb, g, v)?;
    let ty = fb.value_ty(x)?;
    let ordered = matches!(g.arith, Some(GroupArith::FMin | GroupArith::FMax));
    let zero = fb.u32_value(0)?;
    let mut acc = match e.active {
        Some(a) if ordered => {
            let y = e.first_active(fb, ln, base, x, a)?;
            fb.select(a, x, y)?
        }
        Some(a) => {
            let id = identity(fb, g)?;
            fb.select(a, x, id)?
        }
        None => x,
    };
    for d in distances() {
        e.put(fb, lin, &[acc])?;
        e.barrier(fb)?;
        let sib = bin_k(fb, BinOp::BitwiseXor, lin, d)?;
        let sib = if d > 1 {
            bin_k(fb, BinOp::BitwiseAnd, sib, !(d - 1))?
        } else {
            sib
        };
        let there = e.exists(fb, sib)?;
        let src = fb.select(there, sib, lin)?;
        let y = e.get(fb, src, ty)?;
        e.barrier(fb)?;
        let r = if ordered {
            let bit = bin_k(fb, BinOp::BitwiseAnd, lin, d)?;
            let upper = fb.binary(BinOp::INotEqual, bit, zero)?;
            let lo = fb.select(upper, y, acc)?;
            let hi = fb.select(upper, acc, y)?;
            combine(fb, g, lo, hi)?
        } else {
            combine(fb, g, acc, y)?
        };
        acc = fb.select(there, r, acc)?;
    }
    post(fb, g, acc)
}

/// A prefix sum or product as five exchange rounds (Hillis and Steele). Every lane starts with
/// its operand, or the operation's [`identity`] where it is not active (a divergent block): 0, or
/// `-0` for a float sum, and 1 for a product. In round `d` (1, 2, 4, 8, 16) each lane publishes its
/// partial and combines the partial of the lane `d` below it where that lane is in its simdgroup
/// (Metal lane `m >= d`), else keeps its own. After round `d` a lane holds the sum or product of
/// the lanes of its simdgroup in `(m - 2d, m]`, so after five rounds the inclusive one.
///
/// The exclusive integer sum subtracts the lane's own operand; integer addition wraps, so both
/// are exact. A float's exclusive sum and every exclusive product instead shift the operands up
/// one lane first (lane `m` starts with lane `m - 1`'s operand, and lane 0 with none, which no
/// round reads), so nothing is subtracted or divided, and are the empty answer where no active
/// lane lies below the caller: `+0` for a float sum, the identity of Vulkan's scans, and 1 for a
/// product, Metal's (measured); no active lane lies below the caller at every lane below it in a
/// workgroup-uniform block, or by the active lanes' word ([`Emu::gather_bits`]) in a divergent one.
/// Integer products wrap, so they are exact. A float sum's or product's association order is the
/// rounds' (`ReductionOrder`, recorded as in every tier), a narrow one rounded after each step.
fn tree_scan(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    e: &Emu,
    g: &GroupPlan,
    v: SValue,
    base: SValue,
    m: SValue,
) -> BResult<SValue> {
    let lin = ln.l;
    let float = g.form.is_float();
    let exclusive = super::group::exclusive(g.op);
    let product = matches!(g.arith, Some(GroupArith::IMul | GroupArith::FMul));
    let shifted = exclusive && (float || product);
    let x = match e.active {
        Some(a) => {
            let id = identity(fb, g)?;
            fb.select(a, v, id)?
        }
        None => v,
    };
    let ty = fb.value_ty(x)?;
    // The partial of the lane `d` below the caller, and whether that lane is in the simdgroup
    // from Metal lane `d + skip` on.
    let below = |fb: &mut FunctionBuilder<'_>,
                 acc: SValue,
                 d: u32,
                 skip: u32|
     -> BResult<(SValue, SValue)> {
        e.put(fb, lin, &[acc])?;
        e.barrier(fb)?;
        let need = fb.u32_value(d + skip)?;
        let ok = fb.binary(BinOp::UGreaterThanEqual, m, need)?;
        let dv = fb.u32_value(d)?;
        let from = fb.binary(BinOp::ISub, lin, dv)?;
        let src = fb.select(ok, from, lin)?;
        let y = e.get(fb, src, ty)?;
        e.barrier(fb)?;
        Ok((y, ok))
    };
    // After an exclusive scan's shift, lane `m` holds lane `m - 1`'s operand, so the lane `d`
    // below holds one only from Metal lane `d + 1` on.
    let skip = u32::from(shifted);
    let mut acc = x;
    if skip == 1 {
        acc = below(fb, x, 1, 0)?.0;
    }
    for d in distances() {
        let (y, ok) = below(fb, acc, d, skip)?;
        let r = combine(fb, g, y, acc)?;
        acc = fb.select(ok, r, acc)?;
    }
    if exclusive {
        acc = if shifted {
            let zero = fb.u32_value(0)?;
            let some = match e.active {
                Some(a) => {
                    let words = e.gather_bits(fb, ln, base, &[], &[a])?;
                    e.barrier(fb)?;
                    let one = fb.u32_value(1)?;
                    let bit = fb.binary(BinOp::ShiftLeftLogical, one, m)?;
                    let lower = fb.binary(BinOp::ISub, bit, one)?;
                    let act = fb.binary(BinOp::BitwiseAnd, nth(&words, 0)?, lower)?;
                    fb.binary(BinOp::INotEqual, act, zero)?
                }
                None => fb.binary(BinOp::INotEqual, m, zero)?,
            };
            let empty = match (product, float) {
                (true, true) => ops::fsplat(fb, g.form, 1.0)?,
                (true, false) => ops::splat(fb, g.form, 1)?,
                _ => ops::fsplat(fb, g.form, 0.0)?,
            };
            fb.select(some, acc, empty)?
        } else {
            fb.binary(BinOp::ISub, acc, x)?
        };
    }
    post(fb, g, acc)
}

/// In a divergent block, the word of the active lanes of the quad from lane `first` (bit `j` is lane
/// `first + j`), from the active flags `ex` published.
fn active_bits(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    e: &Emu,
    ex: &Exchange,
    first: SValue,
) -> BResult<SValue> {
    let p = published(ex)?;
    let zero = fb.u32_value(0)?;
    let mut a = zero;
    for j in 0..4 {
        let src = bin_k(fb, BinOp::IAdd, first, j)?;
        let on = e.on(fb, ln.l, p, src)?;
        let bit = fb.u32_value(1 << j)?;
        let bit = fb.select(on, bit, zero)?;
        a = fb.binary(BinOp::BitwiseOr, a, bit)?;
    }
    Ok(a)
}

/// The mask of the lanes of a group of `span` (at most 32) lanes from `first` below the thread
/// count: `(1 << min(N - first, span)) - 1`.
fn present(fb: &mut FunctionBuilder<'_>, e: &Emu, first: SValue, span: u32) -> BResult<SValue> {
    let left = fb.binary(BinOp::ISub, e.n, first)?;
    let span_v = fb.u32_value(span)?;
    let full = fb.binary(BinOp::UGreaterThanEqual, left, span_v)?;
    let zero = fb.u32_value(0)?;
    let shift = fb.select(full, zero, left)?;
    let one = fb.u32_value(1)?;
    let partial = fb.binary(BinOp::ShiftLeftLogical, one, shift)?;
    let partial = fb.binary(BinOp::ISub, partial, one)?;
    let all = fb.u32_value(if span >= 32 {
        u32::MAX
    } else {
        (1 << span) - 1
    })?;
    fb.select(full, all, partial)
}

/// The value of the linear thread a move of `g` reads for the calling lane (`move_source`), whose
/// group of `width` lanes starts at `base` and which is lane `lane` of it.
fn moved_from(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    (base, lane, width): (SValue, SValue, u32),
    g: &GroupPlan,
    a: &[SValue],
) -> BResult<SValue> {
    let at = |fb: &mut FunctionBuilder<'_>, i| fb.binary(BinOp::BitwiseOr, base, i);
    let src = move_source(fb, (ln.l, width), |_| Ok(lane), at, g, a)?;
    one(fb, ln, nth(a, 0)?, src)
}

/// A simdgroup operation in the emulated tier (see the module documentation).
pub(super) fn simd_op(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    e: &Emu,
    g: &GroupPlan,
    a: &[SValue],
) -> BResult<SValue> {
    use GroupOp as G;
    let v = || nth(a, 0);
    let lin = ln.l;
    let m = ln.metal(fb)?;
    let zero = fb.u32_value(0)?;
    let base = ln.absolute(fb, zero)?;
    match g.op {
        G::Broadcast
        | G::Shuffle
        | G::ShuffleXor
        | G::ShuffleUp
        | G::ShuffleDown
        | G::ShuffleRotateUp
        | G::ShuffleRotateDown => moved_from(fb, ln, (base, m, SIMD_WIDTH), g, a),
        G::ShuffleAndFillUp | G::ShuffleAndFillDown => shift_and_fill(fb, ln, g, a),
        // In a divergent block the first active lane (none: the calling lane, which is not
        // live); else every lane of the simdgroup below the thread count is active and lane 0 is
        // the first.
        G::BroadcastFirst => match e.active {
            Some(a) => e.first_active(fb, ln, base, v()?, a),
            None => one(fb, ln, v()?, base),
        },
        G::IsFirst => match e.active {
            Some(a) => {
                let words = e.gather_bits(fb, ln, base, &[], &[a])?;
                e.barrier(fb)?;
                let first = fb.glsl(GlslOp::FindILsb, &[nth(&words, 0)?])?;
                fb.binary(BinOp::IEqual, first, m)
            }
            None => fb.binary(BinOp::IEqual, lin, base),
        },
        G::PrefixInclusiveSum
        | G::PrefixExclusiveSum
        | G::PrefixInclusiveProduct
        | G::PrefixExclusiveProduct => tree_scan(fb, ln, e, g, v()?, base, m),
        G::Sum | G::Product | G::Min | G::Max | G::And | G::Or | G::Xor => {
            tree_fold(fb, ln, e, g, v()?, base)
        }
        G::All | G::Any => {
            let all = g.op == G::All;
            let (w, act) = word(fb, ln, e, base, v()?, all)?;
            if all {
                let act = match act {
                    Some(a) => a,
                    None => present(fb, e, base, SIMD_WIDTH)?,
                };
                fb.binary(BinOp::IEqual, w, act)
            } else {
                fb.binary(BinOp::INotEqual, w, zero)
            }
        }
        G::Ballot => {
            let (w, _) = word(fb, ln, e, base, v()?, false)?;
            ops::zext_word(fb, g.form, w)
        }
        // The ballot of `true`: in a divergent block the active lanes; else every lane of the
        // simdgroup below the thread count.
        G::ActiveThreadsMask => {
            let w = match e.active {
                Some(_) => {
                    let yes = bool_k(fb, true)?;
                    word(fb, ln, e, base, yes, false)?.0
                }
                None => present(fb, e, base, SIMD_WIDTH)?,
            };
            ops::zext_word(fb, g.form, w)
        }
    }
}

/// A quad operation in the emulated tier: quads are the aligned four linear threads.
pub(super) fn quad_op(
    fb: &mut FunctionBuilder<'_>,
    ln: &Lane,
    e: &Emu,
    g: &GroupPlan,
    a: &[SValue],
) -> BResult<SValue> {
    use GroupOp as G;
    let v = || nth(a, 0);
    let lin = ln.l;
    let q = bin_k(fb, BinOp::BitwiseAnd, lin, 3)?;
    let qbase = bin_k(fb, BinOp::BitwiseAnd, lin, !3)?;
    match g.op {
        G::ShuffleXor if g.konst == Some(0) => v(),
        G::Broadcast
        | G::Shuffle
        | G::ShuffleXor
        | G::ShuffleUp
        | G::ShuffleDown
        | G::ShuffleRotateUp
        | G::ShuffleRotateDown => moved_from(fb, ln, (qbase, q, 4), g, a),
        G::ShuffleAndFillUp | G::ShuffleAndFillDown => shift_and_fill(fb, ln, g, a),
        // In a divergent block the quad's first active lane by the published flags (none: the
        // calling lane, which is then not live, reads its own); else the quad's first lane, which
        // is below the thread count, as the calling lane is.
        G::BroadcastFirst => match e.active {
            Some(_) => {
                let ex = ln.exchange(fb, &[v()?])?;
                let act = active_bits(fb, ln, e, &ex, qbase)?;
                let first = fb.glsl(GlslOp::FindILsb, &[act])?;
                let at = fb.binary(BinOp::IAdd, qbase, first)?;
                let zero = fb.u32_value(0)?;
                let some = fb.binary(BinOp::INotEqual, act, zero)?;
                let src = fb.select(some, at, lin)?;
                let x = ln.read(fb, &ex, 0, src)?;
                ln.close(fb, ex)?;
                Ok(x)
            }
            None => one(fb, ln, v()?, qbase),
        },
        G::PrefixInclusiveSum
        | G::PrefixExclusiveSum
        | G::PrefixInclusiveProduct
        | G::PrefixExclusiveProduct => quad_scan(fb, ln, e, g, v()?, qbase, q),
        G::Sum | G::Product | G::Min | G::Max | G::And | G::Or | G::Xor => {
            quad_fold(fb, ln, e, g, v()?, qbase)
        }
        // The quad's lanes OR their bits into the word of its first lane: only they reach that
        // word, at their Metal lanes' bits, so the quad's bits are its lanes' and a vote reads one
        // word instead of each lane.
        G::All | G::Any => {
            let all = g.op == G::All;
            let (w, act) = word(fb, ln, e, qbase, v()?, all)?;
            if all {
                let act = match act {
                    Some(a) => a,
                    None => {
                        let present = present(fb, e, qbase, 4)?;
                        let at = bin_k(fb, BinOp::BitwiseAnd, lin, SIMD_WIDTH - 4)?;
                        fb.binary(BinOp::ShiftLeftLogical, present, at)?
                    }
                };
                fb.binary(BinOp::IEqual, w, act)
            } else {
                let zero = fb.u32_value(0)?;
                fb.binary(BinOp::INotEqual, w, zero)
            }
        }
        // In a divergent block the quad's active lanes are published.
        G::IsFirst | G::ActiveThreadsMask if e.active.is_some() => {
            let ex = ln.exchange(fb, &[])?;
            let act = active_bits(fb, ln, e, &ex, qbase)?;
            ln.close(fb, ex)?;
            if g.op == G::ActiveThreadsMask {
                return Ok(act);
            }
            let first = fb.glsl(GlslOp::FindILsb, &[act])?;
            fb.binary(BinOp::IEqual, first, q)
        }
        G::IsFirst => fb.binary(BinOp::IEqual, lin, qbase),
        G::ActiveThreadsMask => present(fb, e, qbase, 4),
        // The quad's four bits of the simdgroup's ballot word (inactive and absent lanes give
        // 0): bit `j` is quad lane `j`.
        G::Ballot => {
            let zero = fb.u32_value(0)?;
            let base = ln.absolute(fb, zero)?;
            let (w, _) = word(fb, ln, e, base, v()?, false)?;
            let at = bin_k(fb, BinOp::BitwiseAnd, lin, 28)?;
            let bits = fb.binary(BinOp::ShiftRightLogical, w, at)?;
            bin_k(fb, BinOp::BitwiseAnd, bits, 15)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::air::intrinsics::GroupScope;
    use crate::lower::arith::legal::{FloatFmt, Held};

    /// A lane publishes one word per lane of each value it moves: the predicate of a vote or
    /// ballot, nothing for `is_first` and the quad's active mask, the data and the fill of a
    /// shuffle-and-fill; the multiply-adds publish four cells.
    #[test]
    fn exchanged_words_follow_the_moved_values() {
        let plan = |op, held, lanes| GroupPlan {
            scope: GroupScope::Simdgroup,
            op,
            form: Form { held, lanes },
            arith: None,
            konst: None,
            quad_instructions: true,
            quad_swaps: true,
            helpers: false,
            nans: true,
        };
        let half4 = Held::Float(FloatFmt::Half);
        let u32_ = Held::Int {
            bits: 32,
            container: 32,
        };
        assert_eq!(group_words(&plan(GroupOp::Shuffle, half4, 4)), 4);
        assert_eq!(group_words(&plan(GroupOp::ShuffleAndFillDown, u32_, 2)), 4);
        assert_eq!(group_words(&plan(GroupOp::All, Held::Bool, 1)), 1);
        let ballot = Held::Int {
            bits: 64,
            container: 64,
        };
        assert_eq!(group_words(&plan(GroupOp::Ballot, ballot, 1)), 1);
        assert_eq!(group_words(&plan(GroupOp::IsFirst, Held::Bool, 1)), 0);
        assert_eq!(bytes_per_simdgroup(TILE_WORDS), 512);
    }
}
