//! `lower::sync::barrier`: barriers, `air.atomic.fence`, and derivatives.
//!
//! - **Barriers** (`air.wg.barrier`, `air.simdgroup.barrier`). The execution scope is the one
//!   `air::intrinsics::sync` decodes, the barrier's name in both AIR forms: a threadgroup barrier
//!   is `OpControlBarrier(Workgroup, …)`, compute only (a threadgroup barrier in a render stage is
//!   tile shading); a simdgroup barrier is `OpControlBarrier(Subgroup, …)` in any stage, and makes
//!   the function's simd class cross-lane, so the subgroup tier pins 32 lanes, except where it is
//!   the workgroup barrier ([`workgroup_scope`]): in a stage with a workgroup, a simdgroup barrier
//!   whose memory scope reaches past the simdgroup (the threadgroup's, which MSL before 3.2 gives
//!   every `simdgroup_barrier`, or the device's) is a threadgroup barrier in every respect here.
//!   Metal's `mem_flags` order the named memories among the threads of the barrier's memory scope,
//!   its scope operand in both forms (`Subgroup`, `Workgroup`, a render stage's `Subgroup` too, or
//!   `Device`, reported to the memory-model family as a fence's is; `thread_scope_thread` orders nothing another
//!   thread observes, a pure execution barrier). The semantics are the barrier's order with
//!   `UniformMemory` (`mem_device`), `WorkgroupMemory` (`mem_threadgroup`, and
//!   `mem_threadgroup_imageblock`: a kernel's explicit imageblock is staged in the threadgroup
//!   arena, and a render stage's is refused), and `ImageMemory` (`mem_texture`); `WorkgroupMemory`
//!   also for `mem_object_data` in an object or mesh function, whose payload it names
//!   (`SPV_EXT_mesh_shader` makes `WorkgroupMemory` cover `TaskPayloadWorkgroupEXT`), and nothing
//!   in any other stage; no flag is a pure execution barrier (`None` semantics). The order is
//!   `AcquireRelease` for `seq_cst` (as in Vulkan, and every AIR 2.8 barrier is `seq_cst`) and
//!   `acq_rel`, `Acquire` or `Release` for MSL 4.1's `acquire` and `release`, and none for
//!   `relaxed`, a pure execution barrier. A barrier that orders no memory takes its execution scope
//!   as its memory scope. Barriers are tangled.
//! - **Simdgroup scope in a kernel, object or mesh function** ([`simdgroup_scope`]). Its simdgroup
//!   is the subgroup, or a 32-lane cluster of it, only in the `Direct` and `Cluster32` tiers, and in
//!   `Direct` only where the size is pinned (not under `SimdPlan::quad_free`). Elsewhere (that form,
//!   `Emulated`, and `NoSubgroup`/`Linear`, which pin no subgroup layout) its 32 linear threads
//!   may span subgroups, so a simdgroup barrier or fence is emitted at `Workgroup` scope, which
//!   orders a superset of the simdgroup's threads. In the `Emulated` tier every simdgroup barrier
//!   is in workgroup-uniform control flow (`simd::workgroup`).
//! - **Fences** (`air.atomic.fence`): `OpMemoryBarrier` at the Metal scope (simdgroup →
//!   `Subgroup`, threadgroup → `Workgroup`, device and the legacy all-devices scope → `Device`,
//!   the widest scope of one logical device) with the order (`seq_cst` is `AcquireRelease`, as in
//!   Vulkan). A fence that orders nothing another invocation can observe (a relaxed order, no
//!   memory flag, or thread scope) emits nothing.
//! - **Sequentially consistent fences** ([`total_order`]). Vulkan has no sequentially consistent
//!   order ("SequentiallyConsistent memory semantics is not supported and must not be used", the
//!   Vulkan specification's memory model), and an acquire-release fence lets two threads that each
//!   store and then load the other's word both read the old values (store buffering), which Metal's
//!   `seq_cst` fence forbids: it "establishes a single total modification order of all tagged
//!   atomic operations" (the Metal Shading Language specification, 6.16.1). So a `seq_cst` fence
//!   at any scope, and a program's `seq_cst` barrier whose memory scope is the device, keeps its
//!   acquire-release barrier at its own scope and then adds 1 to the device's fence word
//!   ([`SEQ_CST_FENCE_WORD`] bytes past `PushField::ZeroAddress`) with an `OpAtomicIAdd` at
//!   `Device` scope with the barrier's semantics. Adds to one word are totally ordered and each
//!   reads the one before it, so of two such fences the earlier's add, a release, synchronizes
//!   with the later's, an acquire: the later thread's loads see the earlier's stores. One word for
//!   every scope orders more pairs than a simdgroup or threadgroup fence names, as Metal permits,
//!   and needs no workgroup memory; every such fence pays the word's contention (the runtime's
//!   known gaps). Its value is never read.
//! - **Memory model**. Under the Vulkan memory model a barrier or fence that names memory also
//!   makes it available and visible (`MakeAvailable | MakeVisible`); under `GLSL450` it does not
//!   (those bits need the Vulkan model). The semantics are computed at emission from the plan's
//!   model ([`memory_model`]), which the memory-model family chooses; a `Device`-scope fence is
//!   reported to it, since under the Vulkan model it needs `vulkanMemoryModelDeviceScope`.
//! - **Derivatives** (`dfdx`, `dfdy`, `fwidth`, and the `fast_` spellings, whose precision Metal
//!   does not specify either): `OpDPdxFine`, `OpDPdyFine`, `OpFwidthFine` in fragment, since
//!   Metal's are fine: each pixel's x derivative is its own quad row's difference and its y
//!   derivative its own column's (measured on an M3), where an unqualified `OpDPdx` may be a coarse
//!   one a driver reuses for the whole quad. `DerivativeControl` is core in Vulkan. A kernel's are
//!   `OpDPdx`, `OpDPdy`, `OpFwidth` (Metal's kind there is not measured), and need
//!   `computeDerivativeGroupLinear` and use `DerivativeGroupLinearKHR`, because Metal compute quads
//!   are four consecutive linear threads; the kernel then depends on `LocalSizeConstraint{multiple:
//!   4}`, and the flattened simd tiers refuse it (`ComputeDerivativesWithSimd`,
//!   `dispatch::plan_kernel`). A vertex function has no derivatives. Derivatives are tangled.
//!   A `half`'s are rounded to `half`, and its `fwidth` is the rounded sum of the magnitudes of its
//!   two rounded derivatives, as on an M3 Max (macOS 27.0.1, `half-derivatives` of the conformance
//!   suite).

use crate::air::intrinsics::{
    AirIntrinsic, Derivative, DerivativeOp, MemFlags, MemoryOrder as AirOrder, Sync, ThreadScope,
};
use crate::air::ir::{BinOp as AirBin, Callee, Inst, InstId, InstKind, Value, ValueId};
use crate::device::requirements::VkFeature;
use crate::device::subgroup::{OpBits, SimdClass, Tier};
use crate::error::{Capability, Error, Feature, LowerFamily, Unsupported};
use crate::lower::arith::legal::{form_on, FloatFmt};
use crate::lower::arith::{narrow, ops, Form};
use crate::lower::emit::EmitCx;
use crate::lower::select::{FamilyPlans, Plan, SelectCx};
use crate::lower::strategy::{FamilyStrategy, Strategy};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::sym::{PushField, Stage, SEQ_CST_FENCE_WORD};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{AtomicOp, BinOp, Contraction, DerivOp, ExecMode, GlslOp, MemoryOrder};
use crate::spirv::ir::{Scope, Semantics};
use std::borrow::Cow;

fn not_lowered() -> Error {
    Unsupported::not_implemented(Feature::Lowering(LowerFamily::Barrier)).into()
}

/// The memory model a module's barriers are emitted under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierModel {
    Glsl450,
    Vulkan,
}

/// The memory model of `plan`'s module, which the memory-model family chooses in its plan
/// (`sync::memory_model`).
pub fn memory_model(plan: &Plan) -> BarrierModel {
    plan.families.memory_model.model
}

/// The semantics of Metal memory flags `flags` at ordering `order` under `model`: `None` (the
/// relaxed, storage-free operand) when no flag names memory.
pub fn semantics(flags: MemFlags, order: MemoryOrder, model: BarrierModel) -> Semantics {
    let s = Semantics {
        order,
        uniform_memory: flags.device,
        workgroup_memory: flags.threadgroup || flags.threadgroup_imageblock || flags.object_data,
        image_memory: flags.texture,
        ..Semantics::RELAXED
    };
    if !s.has_storage() || order == MemoryOrder::Relaxed {
        return Semantics::RELAXED;
    }
    let vulkan = model == BarrierModel::Vulkan;
    let release = matches!(order, MemoryOrder::Release | MemoryOrder::AcquireRelease);
    let acquire = matches!(order, MemoryOrder::Acquire | MemoryOrder::AcquireRelease);
    Semantics {
        make_available: vulkan && release,
        make_visible: vulkan && acquire,
        ..s
    }
}

/// An `OpControlBarrier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Barrier {
    /// `Workgroup` or `Subgroup`: the execution scope.
    pub scope: Scope,
    /// The memory scope: the barrier's scope operand where the barrier orders memory, `scope`
    /// where it orders none.
    pub memory: Scope,
    pub flags: MemFlags,
    /// The barrier's order at the Vulkan order.
    pub order: MemoryOrder,
    /// A program's `seq_cst` barrier whose memory scope is the device: it adds 1 to the device's
    /// fence word after the barrier ([`total_order`]).
    pub total: bool,
}

/// An `OpMemoryBarrier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fence {
    pub scope: Scope,
    pub flags: MemFlags,
    pub order: MemoryOrder,
    /// A `seq_cst` fence: it adds 1 to the device's fence word after the barrier
    /// ([`total_order`]).
    pub total: bool,
}

/// A derivative of `value`, whose type and the result's is `form` ([`derivative`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deriv {
    pub op: DerivOp,
    pub value: ValueId,
    pub form: Form,
}

/// The sync::barrier strategies.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BarrierStrategy {
    /// `OpControlBarrier` (threadgroup or simdgroup barrier).
    Barrier(Barrier),
    /// `OpMemoryBarrier` (`air.atomic.fence`).
    Fence(Fence),
    /// A fence that orders nothing another invocation observes: nothing is emitted.
    NoFence,
    /// `OpDPdx`, `OpDPdy`, or `OpFwidth`, or the fine kind of each in fragment.
    Derivative(Deriv),
}

impl FamilyStrategy for BarrierStrategy {
    fn name(&self, _: &FamilyPlans) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            BarrierStrategy::Barrier(b) => match b.scope {
                Scope::Subgroup => "barrier.simdgroup",
                _ => "barrier.threadgroup",
            },
            BarrierStrategy::Fence(_) => "barrier.fence",
            BarrierStrategy::NoFence => "barrier.fence.none",
            BarrierStrategy::Derivative(_) => "barrier.derivative",
        })
    }

    fn words(&self) -> u32 {
        match self {
            // The instruction and its scope and semantics constants; a sequentially consistent
            // one's add to the fence word.
            BarrierStrategy::Barrier(b) => 16 + TOTAL_ORDER_WORDS * u32::from(b.total),
            BarrierStrategy::Fence(f) => 12 + TOTAL_ORDER_WORDS * u32::from(f.total),
            BarrierStrategy::NoFence => 0,
            BarrierStrategy::Derivative(d) => 28 + 3 * narrow::round_words(d.form),
        }
    }
}

/// The barrier family's part of the per-function plan (`select::FamilyPlans`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BarrierPlan {
    /// A kernel uses derivatives (`DerivativeGroupLinearKHR`).
    pub compute_derivatives: bool,
    /// Every threadgroup barrier. Metal requires every
    /// thread of the threadgroup to execute each, the same number of times, so its invocations
    /// reach it together wherever SPIR-V reconverges them: everywhere but a loop a back edge
    /// re-enters from inside a selection (`lower::simd::reentry`).
    pub threadgroup: std::collections::BTreeSet<ValueId>,
    /// A `seq_cst` fence adds to the device's fence word ([`total_order`]): the function reads
    /// `PushField::ZeroAddress`.
    pub fence_word: bool,
}

/// Complete the barrier family's plan: a kernel with derivatives depends on a local size that is
/// a multiple of 4 (one derivative group of four linear invocations).
pub fn finish(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    if cx.families.barrier.compute_derivatives {
        cx.facts
            .insert(RuntimeFact::LocalSizeConstraint { multiple: 4 });
    }
    Ok(())
}

/// The barrier family's module-scope objects (none).
#[derive(Clone, Debug, Default)]
pub struct Declared {}

/// Add the derivative group mode of a kernel with derivatives to `modes`.
pub fn declare(
    _mb: &mut ModuleBuilder,
    plan: &Plan,
    modes: &mut Vec<ExecMode>,
) -> BResult<Declared> {
    if plan.families.barrier.compute_derivatives {
        modes.push(ExecMode::DerivativeGroupLinear);
    }
    Ok(Declared::default())
}

/// The execution scope of a barrier of execution scope `scope` and memory scope `memory` in a stage
/// with a workgroup, as this family lowers it: its own, but the threadgroup's for a simdgroup
/// barrier whose memory scope reaches past the simdgroup (the threadgroup or the device). Memory
/// visible past the simdgroup is ordered by the wider barrier, a superset of the simdgroup's
/// ordering whose execution every invocation of the workgroup reaches (the predicated walk takes
/// it where part of the workgroup skips it, `simd::divergent`); memory no wider than the simdgroup
/// takes the simdgroup's own barrier. Every reader of a kernel's barrier scope that describes the
/// module (its partition, the barrier contract's uniformity, a cooperative slice write) reads this
/// scope.
pub(crate) fn workgroup_scope(scope: ThreadScope, memory: ThreadScope) -> ThreadScope {
    match (scope, memory) {
        (
            ThreadScope::Simdgroup,
            ThreadScope::Threadgroup | ThreadScope::Device | ThreadScope::AllDevices,
        ) => ThreadScope::Threadgroup,
        _ => scope,
    }
}

/// The class of a function that also uses a simdgroup barrier: cross-lane, which the matrix class
/// already implies.
fn with_simdgroup_barrier(c: SimdClass) -> SimdClass {
    match c {
        SimdClass::None | SimdClass::LaneArithmetic => SimdClass::CrossLane(OpBits::BASIC),
        SimdClass::Quad => SimdClass::CrossLane(OpBits::BASIC.union(OpBits::QUAD)),
        SimdClass::CrossLane(ops) => SimdClass::CrossLane(ops.union(OpBits::BASIC)),
        other => other,
    }
}

fn fence_order(o: AirOrder) -> MemoryOrder {
    match o {
        AirOrder::Relaxed => MemoryOrder::Relaxed,
        AirOrder::Acquire => MemoryOrder::Acquire,
        AirOrder::Release => MemoryOrder::Release,
        AirOrder::AcqRel | AirOrder::SeqCst => MemoryOrder::AcquireRelease,
    }
}

fn tile_shading() -> Error {
    Unsupported::not_implemented(Feature::TileShading).into()
}

/// `flags` as they name a `stage` function's memory: `mem_object_data` names an object or mesh
/// function's payload, which `WorkgroupMemory` covers (`SPV_EXT_mesh_shader`), and no memory of any
/// other stage.
fn stage_flags(stage: Stage, flags: MemFlags) -> MemFlags {
    MemFlags {
        object_data: flags.object_data && matches!(stage, Stage::Object | Stage::Mesh),
        ..flags
    }
}

/// Select the strategy of instruction `inst` of this family.
pub fn select(cx: &mut SelectCx<'_>, at: InstId, inst: &Inst) -> Result<BarrierStrategy, Error> {
    let InstKind::Call(call) = &inst.kind else {
        return Err(not_lowered());
    };
    let Callee::Air { op, .. } = &call.callee else {
        return Err(not_lowered());
    };
    let id = cx
        .values
        .inst(at)
        .ok_or_else(|| cx.invariant("an instruction out of the value range"))?;
    match op {
        AirIntrinsic::Sync(
            s @ Sync::Barrier {
                flags,
                scope,
                memory,
                ..
            },
        ) => {
            let order = s
                .barrier_order()
                .ok_or_else(|| cx.invariant("a barrier without its order"))?;
            let flags = stage_flags(cx.stage, *flags);
            select_barrier(cx, id, (flags, order), (*scope, *memory))
        }
        AirIntrinsic::Sync(Sync::Fence {
            flags,
            order,
            scope,
        }) => select_fence(cx, stage_flags(cx.stage, *flags), *order, *scope),
        AirIntrinsic::Derivative(d) => select_derivative(cx, id, d, &call.args),
        _ => Err(not_lowered()),
    }
}

/// Select a barrier of execution scope `scope` and memory scope `memory` that orders `flags`' memories
/// at `order`.
fn select_barrier(
    cx: &mut SelectCx<'_>,
    id: ValueId,
    (flags, order): (MemFlags, AirOrder),
    (scope, memory): (ThreadScope, ThreadScope),
) -> Result<BarrierStrategy, Error> {
    // A render stage has no wider barrier: its simdgroup barrier keeps its own scope.
    let scope = match cx.stage.has_workgroup() {
        true => workgroup_scope(scope, memory),
        false => scope,
    };
    let scope = match scope {
        ThreadScope::Threadgroup if cx.stage.has_workgroup() => Scope::Workgroup,
        ThreadScope::Threadgroup => return Err(tile_shading()),
        ThreadScope::Simdgroup => {
            cx.simd = with_simdgroup_barrier(cx.simd);
            Scope::Subgroup
        }
        _ => return Err(cx.invariant("a barrier scope decode does not produce")),
    };
    // A threadgroup barrier in a render stage is refused above; subgroup-scope memory is valid
    // in every stage. Threadgroup memory outside a workgroup stage is tile memory.
    if !cx.stage.has_workgroup() && (flags.threadgroup || flags.threadgroup_imageblock) {
        return Err(tile_shading());
    }
    // Memory visible to the thread alone orders nothing another thread observes.
    let air_order = order;
    let order = match memory {
        ThreadScope::Thread => MemoryOrder::Relaxed,
        _ => fence_order(order),
    };
    let memory = if semantics(flags, order, BarrierModel::Glsl450) == Semantics::RELAXED {
        scope
    } else {
        match memory {
            ThreadScope::Thread => scope,
            ThreadScope::Simdgroup => Scope::Subgroup,
            ThreadScope::Threadgroup if cx.stage.has_workgroup() => Scope::Workgroup,
            // A render stage's simdgroup barrier, whose memory scope MSL before 3.2 writes so: the
            // threads it covers there are its simdgroup's.
            ThreadScope::Threadgroup => Scope::Subgroup,
            ThreadScope::Device | ThreadScope::AllDevices => {
                // Under the Vulkan memory model it needs `vulkanMemoryModelDeviceScope`.
                crate::lower::sync::memory_model::note_device_scope(cx);
                Scope::Device
            }
        }
    };
    // A `seq_cst` barrier ordering memory past its threadgroup is also a sequentially consistent
    // fence there, which adds to the device's fence word ([`total_order`]); within its execution
    // scope the barrier itself orders every participant, so one ordering memory no further adds
    // nothing.
    let seq_cst =
        air_order == AirOrder::SeqCst && memory == Scope::Device && order != MemoryOrder::Relaxed;
    if seq_cst {
        total_order(cx);
    }
    cx.tangled.insert(id);
    if scope == Scope::Workgroup {
        cx.families.barrier.threadgroup.insert(id);
    }
    Ok(BarrierStrategy::Barrier(Barrier {
        scope,
        memory,
        flags,
        order,
        total: seq_cst,
    }))
}

fn select_fence(
    cx: &mut SelectCx<'_>,
    flags: MemFlags,
    order: AirOrder,
    scope: ThreadScope,
) -> Result<BarrierStrategy, Error> {
    let seq_cst = order == AirOrder::SeqCst;
    let order = fence_order(order);
    let scope = match scope {
        ThreadScope::Thread => return Ok(BarrierStrategy::NoFence),
        ThreadScope::Simdgroup => Scope::Subgroup,
        ThreadScope::Threadgroup if cx.stage.has_workgroup() => Scope::Workgroup,
        ThreadScope::Threadgroup => return Err(tile_shading()),
        ThreadScope::Device | ThreadScope::AllDevices => Scope::Device,
    };
    if !cx.stage.has_workgroup() && (flags.threadgroup || flags.threadgroup_imageblock) {
        return Err(tile_shading());
    }
    if semantics(flags, order, BarrierModel::Glsl450) == Semantics::RELAXED {
        return Ok(BarrierStrategy::NoFence);
    }
    if scope == Scope::Device {
        // Under the Vulkan memory model it needs `vulkanMemoryModelDeviceScope`.
        crate::lower::sync::memory_model::note_device_scope(cx);
    }
    if seq_cst {
        total_order(cx);
    }
    Ok(BarrierStrategy::Fence(Fence {
        scope,
        flags,
        order,
        total: seq_cst,
    }))
}

/// The words an add to the device's fence word takes ([`add_to_fence_word`]): the zero range's
/// address, the offset and the sum, the word's place, and the add with its constants.
pub(crate) const TOTAL_ORDER_WORDS: u32 = 40;

/// A sequentially consistent fence's total order (the module docs): its add goes to the device's
/// fence word, which the function reaches past `PushField::ZeroAddress` at `Device` scope.
pub fn total_order(cx: &mut SelectCx<'_>) {
    // Under the Vulkan memory model a `Device`-scope atomic needs `vulkanMemoryModelDeviceScope`.
    crate::lower::sync::memory_model::note_device_scope(cx);
    cx.push.insert(PushField::ZeroAddress);
    cx.families.barrier.fence_word = true;
}

/// Add 1 to the device's fence word, [`SEQ_CST_FENCE_WORD`] bytes past `PushField::ZeroAddress`,
/// at `Device` scope with semantics `sem`, its fence's (the module docs' total order). The old
/// value is not read.
pub fn add_to_fence_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sem: Semantics,
) -> BResult<()> {
    let zero = cx.push_field(fb, PushField::ZeroAddress)?;
    let offset = crate::lower::access::psb::k64(fb, SEQ_CST_FENCE_WORD)?;
    let address = fb.binary(BinOp::IAdd, zero, offset)?;
    let u32_ = fb.uint_ty(32)?;
    let word = fb.device_place(address, u32_)?;
    cx.fence_words.push(word);
    let one = fb.u32_const(1)?;
    let one = fb.module().const_value(one)?;
    fb.atomic(AtomicOp::IAdd, word, Scope::Device, sem, one)?;
    Ok(())
}

fn select_derivative(
    cx: &mut SelectCx<'_>,
    id: ValueId,
    d: &Derivative,
    args: &[Value],
) -> Result<BarrierStrategy, Error> {
    match cx.stage {
        Stage::Fragment => {}
        Stage::Kernel => {
            if !cx.profile.fields().images.compute_derivative_linear {
                return Err(Unsupported::needs(
                    Feature::ComputeDerivatives,
                    Capability::Feature(VkFeature::ComputeDerivativeGroupLinear),
                )
                .into());
            }
            cx.families.barrier.compute_derivatives = true;
        }
        Stage::Vertex => {
            return Err(Unsupported::not_representable(Feature::ComputeDerivatives).into())
        }
        // Task and mesh derivatives (`meshAndTaskShaderDerivatives`) are not lowered.
        Stage::Object | Stage::Mesh => {
            return Err(Unsupported::not_implemented(Feature::ComputeDerivatives).into())
        }
    }
    let [a] = args else {
        return Err(cx.invariant("a derivative without one operand"));
    };
    // The operand and the result share the operand's type.
    let ty = cx
        .value_ty(*a)
        .ok_or_else(|| cx.invariant("a derivative operand without a type"))?;
    let form = form_on(cx.entry, cx.profile, ty)?;
    let value = cx
        .values
        .id(*a)
        .ok_or_else(|| cx.invariant("a derivative operand out of range"))?;
    // A fragment function's derivatives are Metal's fine ones (its own row's and column's
    // differences, measured on an M3); a kernel's keep the unqualified kind, unmeasured.
    let fine = cx.stage == Stage::Fragment;
    let op = match (d.op, fine) {
        (DerivativeOp::Dfdx, true) => DerivOp::DPdxFine,
        (DerivativeOp::Dfdy, true) => DerivOp::DPdyFine,
        (DerivativeOp::Fwidth, true) => DerivOp::FwidthFine,
        (DerivativeOp::Dfdx, false) => DerivOp::DPdx,
        (DerivativeOp::Dfdy, false) => DerivOp::DPdy,
        (DerivativeOp::Fwidth, false) => DerivOp::Fwidth,
    };
    cx.tangled.insert(id);
    cx.derivatives.insert(id);
    Ok(BarrierStrategy::Derivative(Deriv { op, value, form }))
}

/// The scope a barrier or fence of Metal scope `scope` is emitted at: a simdgroup scope is
/// `Workgroup` in a kernel, object or mesh function whose simdgroups may span subgroups (every tier
/// but `Direct` at a pinned size and `Cluster32`), and the scope itself otherwise.
pub fn simdgroup_scope(plan: &Plan, scope: Scope) -> Scope {
    match scope {
        // A quad-only function executes no barrier or fence at the simdgroup's scope
        // (`simd::quad_only`), but a barrier of its threadgroup may order the simdgroup's memory.
        Scope::Subgroup if plan.families.simd.quad_free => Scope::Workgroup,
        scope => scope_on(plan.stage, plan.simd.1, scope),
    }
}

/// [`simdgroup_scope`] for a function of `stage` in simd tier `tier`, before its plan exists: the
/// execution scope of its barriers, which a quad-only function has none of at the simdgroup's.
pub fn scope_on(stage: Stage, tier: Tier, scope: Scope) -> Scope {
    let spans = stage.has_workgroup() && !matches!(tier, Tier::Direct | Tier::Cluster32);
    if scope == Scope::Subgroup && spans {
        Scope::Workgroup
    } else {
        scope
    }
}

/// Whether strategy `s`, in a function of `stage` in simd tier `tier`, is a control barrier
/// emitted at `Workgroup` scope: one every invocation of the workgroup must execute together.
pub fn is_workgroup_barrier(s: &Strategy, stage: Stage, tier: Tier) -> bool {
    matches!(
        s,
        Strategy::Barrier(BarrierStrategy::Barrier(b))
            if scope_on(stage, tier, b.scope) == Scope::Workgroup
    )
}

/// Emit strategy `s` of instruction `at` into the open block.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    s: &BarrierStrategy,
) -> BResult<()> {
    let model = memory_model(cx.plan);
    match s {
        BarrierStrategy::Barrier(b) => {
            let sem = semantics(b.flags, b.order, model);
            let scope = simdgroup_scope(cx.plan, b.scope);
            let memory = simdgroup_scope(cx.plan, b.memory);
            fb.control_barrier(scope, memory, sem)?;
            if b.total {
                add_to_fence_word(cx, fb, sem)?;
            }
            Ok(())
        }
        BarrierStrategy::Fence(f) => {
            let scope = simdgroup_scope(cx.plan, f.scope);
            let sem = semantics(f.flags, f.order, model);
            fb.memory_barrier(scope, sem)?;
            if f.total {
                add_to_fence_word(cx, fb, sem)?;
            }
            Ok(())
        }
        BarrierStrategy::NoFence => Ok(()),
        BarrierStrategy::Derivative(d) => {
            let a = cx.operand(fb, d.value)?;
            let x = derivative(fb, d.op, d.form, a)?;
            match cx.plan.values.inst(at) {
                Some(v) => {
                    cx.define(v, x);
                    Ok(())
                }
                None => Err(cx.fail(format!("{at:?} is out of range"))),
            }
        }
    }
}

/// The derivative `op` of `a`, a value of type `form`, as a value of that type: a `half`'s is
/// rounded to a `half`, which a difference of two need not be, and its `fwidth` is the rounded sum
/// of the magnitudes of its two rounded derivatives, as Metal computes it: the device's 16-bit sum
/// where the module computes `half` so, which keeps its rounding on a driver that folds a
/// conversion's round trip.
fn derivative(fb: &mut FunctionBuilder<'_>, op: DerivOp, form: Form, a: SValue) -> BResult<SValue> {
    let (along_x, along_y) = match op {
        DerivOp::Fwidth if form.is_narrow() => (DerivOp::DPdx, DerivOp::DPdy),
        DerivOp::FwidthFine if form.is_narrow() => (DerivOp::DPdxFine, DerivOp::DPdyFine),
        _ => {
            let x = fb.derivative(op, a)?;
            return narrow::round(fb, form, x);
        }
    };
    let x = derivative(fb, along_x, form, a)?;
    let x = fb.glsl(GlslOp::FAbs, &[x])?;
    let y = derivative(fb, along_y, form, a)?;
    let y = fb.glsl(GlslOp::FAbs, &[y])?;
    if form.float_fmt() == Some(FloatFmt::Half) && fb.module().sixteen_bit_half() {
        let apart = Contraction::Forbidden;
        return ops::f16_binary(fb, AirBin::FAdd, form.lanes, apart, x, y);
    }
    let sum = fb.binary(BinOp::FAdd, x, y)?;
    narrow::round(fb, form, sum)
}

#[cfg(test)]
mod tests;
