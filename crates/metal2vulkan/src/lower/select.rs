//! `select`: the total routing of every AIR instruction, intrinsic family, and entry parameter to
//! its lowering family, and the per-function `Plan`.
//!
//! Selection runs on the canonical SSA [`Entry`] before structurization and decides everything
//! that changes which instructions the function contains: one [`Strategy`] per instruction that
//! needs lowering, the slots' buffer forms, the push placement, the switch-selector legalization,
//! the demotion types of block-crossing values, the dispatch plan, and the subgroup tier. Emission
//! then cannot fail except with a `BuildError` (an internal error).
//!
//! Routing is by instruction structure and by the typed intrinsic families decode produced
//! (`AirIntrinsic`, `LlvmIntrinsic`), never by name:
//!
//! - `arith`: integer and float arithmetic, casts, compares, selects, vector and aggregate ops
//!   on non-pointers; `air` math, conversions, packing; `llvm` math.
//! - `access`: loads, stores, GEPs, allocas, atomics, pointer casts, compares, and selects; `air`
//!   atomics, coherent accesses, async copies, a kernel's explicit imageblock cells and extent;
//!   `llvm.mem*`.
//! - `texture`, `sampler`: the `air` texture and sampler families.
//! - `simd`: `air` simdgroup, quad, uniformity, and matrix ops; AGX lane intrinsics.
//! - `sync::barrier`: `air` barriers and derivatives; `sync::memory_model`: fences.
//! - `fragment`: `air` fragment intrinsics.
//! - `stage_io`: stage IO parameters and outputs; `dispatch`: kernel dispatch builtins.
//! - Phis and terminators: the structurizer and `lower::emit`.
//!
//! Out-of-scope families (fragment imageblocks and tile shading, ray tracing, tensors, GPU-encoded
//! commands, function tables) and constructs canonicalization removes (direct calls,
//! function-constant intrinsics) are refused here.
//!
//! Every decision that belongs to a family is the family's hook, and this file only combines what
//! the families contribute: parameters ([`param_family`], each family's `select_param`), returns
//! (`stage_io::select_return`), each family's own plan ([`FamilyPlans`], completed by its
//! `finish`), the slots' forms, extra transport, and push-table support
//! (`access::finish_slots`, `access::accept_placement`), and the accumulators of [`SelectCx`]:
//! descriptor counts per kind ([`DescriptorCounts`]), the simd class, and tangled instructions.
//! The generic checks over those accumulators (per-stage descriptor limits and the subgroup
//! tier) stay here.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::air::abi::{Builtin, ImageblockKind, ParamBinding, ParamRole};
use crate::air::error::Location;
use crate::air::intrinsics::{AirIntrinsic, FunctionTable, LlvmIntrinsic};
use crate::air::ir::{
    Body, CastOp, FuncId, Idx, Inst, InstId, InstKind, Type, TypeId, Value, ValueId, ValueIndex,
};
use crate::air::Entry;
use crate::budget::{tree_bytes, Growth, Meter};
use crate::device::function_storage;
use crate::device::requirements::VkLimit;
use crate::device::subgroup::{self, SimdClass, SubgroupModel, SubgroupRequirement, Tier};
use crate::device::DeviceProfile;
use crate::error::{
    invariant, Capability, DiagName, Error, Feature, IdentityCause, ImageblockCause, LowerFamily,
    Unsupported,
};
use crate::lower::dispatch::DispatchPlan;
use crate::lower::push;
use crate::lower::simd::uniform::Uniformity;
use crate::lower::strategy::{FamilyStrategy, Strategy};
use crate::lower::{
    access, arith, dispatch, fragment, mesh, raytracing, sampler, simd, stage_io, sync,
    tessellation, texture,
};
use crate::memory::plan::{stage_of, MemoryPlan};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::interface::{AccessSet, BufferForm, PushLoc, PushPlacement, Window};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::sym::{PushField, SlotRef, Stage, VaryingKey};
use crate::spirv::ids::{DemoteTy, ScalarTy};

/// The per-function lowering inputs: exactly the public projection that is part of the compile key.
pub type LowerInputs = LoweringInputs;

/// How a switch selector becomes the 32-bit `OpSwitch` selector: equal to a case literal exactly
/// when the source selector is, and to no literal otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SelectorForm {
    /// A 32-bit integer, used as is.
    Direct,
    /// An `i1`: `select(v, 1, 0)`.
    Bool,
    /// An `i8`/`i16`: zero-extended (case literals are zero-extended bit patterns).
    ZeroExtend,
    /// An `i64`: its low word when the high word is 0, else `miss`, a `u32` that is no case
    /// literal of any switch on the value (literals fit 32 bits: `air::canon` numbers the cases
    /// of a switch whose do not).
    Narrow64 { miss: u32 },
}

/// A slot's selected form with its proven use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotChoice {
    pub slot: SlotRef,
    pub form: BufferForm,
    pub access: AccessSet,
    pub window: Window,
}

/// The descriptors one function's stage uses, per kind. Families add theirs while selecting
/// (`SelectCx::descriptors`); `select` checks the total against the stage's limits. A combined
/// image-sampler counts as one sampler and one sampled image, a uniform texel buffer as a sampled
/// image, and a storage texel buffer as a storage image (Vulkan's per-stage limit rules).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DescriptorCounts {
    pub samplers: u32,
    pub uniform_buffers: u32,
    pub storage_buffers: u32,
    pub sampled_images: u32,
    pub storage_images: u32,
    /// Fragment color attachments: no descriptor, but they count in `maxPerStageResources`.
    pub color_attachments: u32,
    /// Acceleration structures: their own limit, outside `maxPerStageResources`.
    pub acceleration_structures: u32,
}

impl DescriptorCounts {
    /// The kind-wise sum, saturating.
    pub fn plus(&self, o: &DescriptorCounts) -> DescriptorCounts {
        DescriptorCounts {
            samplers: self.samplers.saturating_add(o.samplers),
            uniform_buffers: self.uniform_buffers.saturating_add(o.uniform_buffers),
            storage_buffers: self.storage_buffers.saturating_add(o.storage_buffers),
            sampled_images: self.sampled_images.saturating_add(o.sampled_images),
            storage_images: self.storage_images.saturating_add(o.storage_images),
            color_attachments: self.color_attachments.saturating_add(o.color_attachments),
            acceleration_structures: self
                .acceleration_structures
                .saturating_add(o.acceleration_structures),
        }
    }

    /// The number of descriptors, over every kind that has one.
    pub fn descriptors(&self) -> u64 {
        [
            self.samplers,
            self.uniform_buffers,
            self.storage_buffers,
            self.sampled_images,
            self.storage_images,
            self.acceleration_structures,
        ]
        .iter()
        .map(|n| u64::from(*n))
        .sum()
    }

    /// `maxPerStageResources`' count: every kind except samplers.
    fn resources(&self) -> u64 {
        [
            self.uniform_buffers,
            self.storage_buffers,
            self.sampled_images,
            self.storage_images,
            self.color_attachments,
        ]
        .iter()
        .map(|n| u64::from(*n))
        .sum()
    }

    /// The first per-stage limit of `p` these counts are past.
    pub fn over(&self, p: &DeviceProfile) -> Option<Capability> {
        [
            (VkLimit::MaxPerStageDescriptorSamplers, self.samplers),
            (
                VkLimit::MaxPerStageDescriptorUniformBuffers,
                self.uniform_buffers,
            ),
            (
                VkLimit::MaxPerStageDescriptorStorageBuffers,
                self.storage_buffers,
            ),
            (
                VkLimit::MaxPerStageDescriptorSampledImages,
                self.sampled_images,
            ),
            (
                VkLimit::MaxPerStageDescriptorStorageImages,
                self.storage_images,
            ),
        ]
        .map(|(limit, n)| (limit, u64::from(n)))
        .into_iter()
        .chain([
            (VkLimit::MaxPerStageResources, self.resources()),
            (
                VkLimit::MaxPerStageDescriptorAccelerationStructures,
                u64::from(self.acceleration_structures),
            ),
        ])
        .find_map(|(limit, n)| p.over(limit, n))
    }
}

/// Each family's own part of the per-function plan: the family defines the type, fills it while
/// selecting (through `SelectCx::families`) and in its `finish`, and reads it back while
/// declaring and emitting (`Plan::families`). `select` and `lower::emit` only carry it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FamilyPlans {
    pub arith: arith::ArithPlan,
    pub access: access::AccessPlan,
    pub texture: texture::TexturePlan,
    pub sampler: sampler::SamplerPlan,
    pub simd: simd::SimdPlan,
    pub barrier: sync::barrier::BarrierPlan,
    pub memory_model: sync::memory_model::MemoryModelPlan,
    pub fragment: fragment::FragmentPlan,
    pub stage_io: stage_io::StageIoPlan,
    pub tessellation: tessellation::TessellationPlan,
    pub raytracing: raytracing::RayTracingPlan,
    pub mesh: mesh::MeshPlan,
}

impl FamilyPlans {
    /// Call `f` with each value instruction `id` (`inst`) of `body` reads where it stands, as the
    /// families lower it: none for an instruction that emits nothing (a planned index extension, a
    /// `ptrtoint` whose bits go only into forwarding cells, or a store whose bytes nothing reads);
    /// the value a forwarding `extractvalue` forwards, instead of its aggregate; the values a
    /// saturation is computed from (`arith::saturate`), instead of its operands; the handle whose
    /// resource ID a store writes, instead of the `ptrtoint` of it that it stores
    /// (`access::handle::written`); and otherwise each operand, a use of an index extension reading
    /// the extension's narrow operand. A typed access whose chain takes its `getelementptr`'s index
    /// operands reads those too. A phi reads nothing where it stands: its copies read at the end of
    /// each incoming block ([`FamilyPlans::incoming_read`]).
    ///
    /// This is the one hook for what an instruction reads: the block-crossing values (`select`),
    /// each block's imports and the predicated walk's reloads (`lower::emit`), and the predicated
    /// walk's demotions (`simd::divergent`) all read through it, so a value one of them carries to
    /// a use, the others load there.
    pub fn reads(&self, body: &Body, id: InstId, inst: &Inst, f: impl FnMut(Value)) {
        self.reads_in(None, body, id, inst, f);
    }

    /// [`FamilyPlans::reads`], looking a plan up only for an instruction `index` says it names.
    pub fn reads_indexed(
        &self,
        index: &ReadIndex,
        body: &Body,
        id: InstId,
        inst: &Inst,
        f: impl FnMut(Value),
    ) {
        self.reads_in(Some(index), body, id, inst, f);
    }

    /// The instructions the plans [`FamilyPlans::reads`] reads name, for a body of `insts`
    /// instructions.
    pub fn read_index(&self, insts: usize) -> ReadIndex {
        let mut flags = vec![0u8; insts];
        let mut mark = |id: InstId, bit: u8| {
            if let Some(f) = flags.get_mut(id.index()) {
                *f |= bit;
            }
        };
        for &id in self
            .access
            .index_extensions
            .iter()
            .chain(&self.access.cell_bits)
            .chain(&self.access.unread_stores)
        {
            mark(id, ReadIndex::READS_NOTHING);
        }
        for &id in (self.arith.forwards.keys()).chain(self.arith.saturations.keys()) {
            mark(id, ReadIndex::FORWARDED);
        }
        for &id in self.access.typed_indices.keys() {
            mark(id, ReadIndex::TYPED_INDICES);
        }
        for &id in &self.access.data_handles {
            mark(id, ReadIndex::WRITES_HANDLE);
        }
        ReadIndex { flags }
    }

    /// [`FamilyPlans::reads`], with `index` where given.
    fn reads_in(
        &self,
        index: Option<&ReadIndex>,
        body: &Body,
        id: InstId,
        inst: &Inst,
        mut f: impl FnMut(Value),
    ) {
        let named = |id: InstId, bit: u8| index.is_none_or(|ix| ix.names(id, bit));
        if named(id, ReadIndex::READS_NOTHING) && access::index::reads_nothing(&self.access, id) {
            return;
        }
        let read = |v: Value| match v {
            Value::Inst(d) if !named(d, ReadIndex::READS_NOTHING) => v,
            _ => access::index::read_value(body, &self.access, v),
        };
        if named(id, ReadIndex::FORWARDED) {
            if let Some(s) = self.arith.saturations.get(&id) {
                return s.for_each_value(|v| f(read(v)));
            }
        }
        if named(id, ReadIndex::WRITES_HANDLE) {
            if let Some((handle, ptr)) = access::handle::written(body, &self.access, id) {
                f(read(handle));
                return f(read(ptr));
            }
        }
        let forwarded = if named(id, ReadIndex::FORWARDED) {
            arith::aggregate::forwarded(&self.arith, id)
        } else {
            None
        };
        match (&inst.kind, forwarded) {
            (InstKind::Phi { .. }, _) => {}
            (_, Some(v)) => f(read(v)),
            (kind, None) => kind.for_each_value(|v| f(read(v))),
        }
        // A typed access whose chain takes its GEP's index operands reads them too.
        if named(id, ReadIndex::TYPED_INDICES) {
            for &v in self.access.typed_indices.get(&id).into_iter().flatten() {
                f(read(v));
            }
        }
    }

    /// The value the parallel copy into a phi reads at the end of an incoming block, `v` being the
    /// phi's incoming value on that edge: `v`, or for an index extension its narrow operand. The phi
    /// counterpart of [`FamilyPlans::reads`].
    pub fn incoming_read(&self, body: &Body, v: Value) -> Value {
        access::index::read_value(body, &self.access, v)
    }
}

/// Which instructions the plans [`FamilyPlans::reads`] reads name, by instruction number: a walk
/// of every instruction's reads ([`FamilyPlans::reads_indexed`]) searches a plan's sorted set
/// only for an instruction it names. An instruction outside the index is looked up.
pub struct ReadIndex {
    flags: Vec<u8>,
}

impl ReadIndex {
    /// A planned index extension or forwarding-cell `ptrtoint` (`access::index::reads_nothing`).
    const READS_NOTHING: u8 = 1;
    /// A forwarding `extractvalue` (`arith::aggregate::forwarded`), or a saturation
    /// (`arith::ArithPlan::saturations`).
    const FORWARDED: u8 = 2;
    /// A typed access that reads its GEP's index operands (`access::AccessPlan::typed_indices`).
    const TYPED_INDICES: u8 = 4;
    /// A store of a handle's resource ID (`access::AccessPlan::data_handles`).
    const WRITES_HANDLE: u8 = 8;

    /// Whether a plan of kind `bit` may name instruction `id`.
    fn names(&self, id: InstId, bit: u8) -> bool {
        self.flags.get(id.index()).is_none_or(|f| f & bit != 0)
    }
}

/// The per-function plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub stage: Stage,
    pub values: ValueIndex,
    /// One per instruction needing lowering, by [`ValueId`].
    pub strategy: Vec<Option<Strategy>>,
    /// By memory-plan slot index; `None` for slots the function does not access.
    pub slots: Vec<Option<SlotChoice>>,
    pub push: PushPlacement,
    /// The legalization of every switch selector.
    pub selectors: BTreeMap<ValueId, SelectorForm>,
    /// Block-crossing values with their demotion type, sorted.
    pub cross: Vec<(ValueId, DemoteTy)>,
    /// Phis with the demotion type of their incoming variable, sorted.
    pub phis: Vec<(ValueId, DemoteTy)>,
    /// Tangled instructions (subgroup/quad ops, derivatives, implicit-LOD samples, barriers).
    pub tangled: BTreeSet<ValueId>,
    pub dispatch: Option<DispatchPlan>,
    pub simd: (SimdClass, Tier),
    pub subgroup: SubgroupRequirement,
    /// The stage's descriptors per kind.
    pub descriptors: DescriptorCounts,
    pub families: FamilyPlans,
    pub facts: Vec<RuntimeFact>,
    pub precision: Vec<PrecisionNote>,
    /// The private memory a thread keeps, in bytes, as selection holds it to the device's
    /// Function storage (`MemoryPlan::private_bytes`).
    pub private_bytes: u64,
}

impl Plan {
    /// The strategy of `v`, if it has one.
    pub fn strategy(&self, v: ValueId) -> Option<&Strategy> {
        self.strategy.get(v.index()).and_then(Option::as_ref)
    }

    /// The census of the plan's strategies: uses and estimated words per strategy name, each use
    /// named as the finished plan lowers it (`FamilyStrategy::name`).
    pub fn census(&self) -> BTreeMap<String, (u32, u64)> {
        let mut out: BTreeMap<String, (u32, u64)> = BTreeMap::new();
        for s in self.strategy.iter().flatten() {
            tally(&mut out, s.name(&self.families), 1, u64::from(s.words()));
        }
        // A shared routine's words are its callers', once, as are a heap handle's
        // out-of-bounds-alpha masks.
        let heap = texture::routine_words(&self.families.texture, &self.families.access);
        let sampler = sampler::routine_words(&self.families.sampler);
        for (name, words) in arith::routine_words(&self.families.arith)
            .chain(heap)
            .chain(sampler)
        {
            tally(&mut out, name.into(), 0, words);
        }
        // A kernel emulated in place of the widest mode's pin: one use, no words.
        if self.families.simd.widest_pin {
            tally(&mut out, simd::WIDEST_PIN.into(), 1, 0);
        }
        out
    }
}

/// Adds `uses` and `words` to the census entry `name`, allocating the name only for a new entry.
fn tally(out: &mut BTreeMap<String, (u32, u64)>, name: Cow<'static, str>, uses: u32, words: u64) {
    if let Some(e) = out.get_mut(name.as_ref()) {
        e.0 = e.0.saturating_add(uses);
        e.1 = e.1.saturating_add(words);
    } else {
        out.insert(name.into_owned(), (uses, words));
    }
}

/// What families read and contribute while selecting.
pub struct SelectCx<'a> {
    pub entry: &'a Entry,
    pub body: &'a Body,
    pub memory: &'a MemoryPlan,
    pub profile: &'a DeviceProfile,
    pub inputs: &'a LowerInputs,
    pub stage: Stage,
    pub values: ValueIndex,
    /// Push fields the function's strategies read.
    pub push: BTreeSet<PushField>,
    /// Runtime facts the function depends on, on the ledger as [`charge_facts`] charges them.
    pub facts: BTreeSet<RuntimeFact>,
    /// The bytes of the boxes the selected strategies hold (`Strategy::boxed_bytes`), on the
    /// ledger with the facts.
    boxed: usize,
    pub precision: BTreeSet<PrecisionNote>,
    /// The descriptors the families' selections use, per kind (checked against the per-stage
    /// limits once the access family has chosen its slot forms).
    pub descriptors: DescriptorCounts,
    /// The function's simdgroup class; the simd family raises it, `select` tiers it.
    pub simd: SimdClass,
    /// Tangled instructions (subgroup/quad ops, derivatives, implicit-LOD samples, barriers),
    /// which the families that select them add.
    pub tangled: BTreeSet<ValueId>,
    /// The tangled instructions that read other lanes only to take derivatives: `dfdx`, `dfdy`
    /// and `fwidth`, implicit-LOD samples and LOD queries (`lower::simd`'s module,
    /// **Reconvergence**).
    pub derivatives: BTreeSet<ValueId>,
    /// Each family's own plan.
    pub families: FamilyPlans,
    /// What each root set a buffer pointer of the function names holds, read once per set before
    /// any instruction is selected.
    pub(crate) root_sets: access::root_sets::RootSetFacts,
    /// What each pointer phi's incoming values are, read once per phi before any instruction is
    /// selected.
    pub(crate) phis: access::phis::PhiFacts,
    func: FuncId,
    /// Whether each instruction's result is observed, by `InstId` ([`observed_results`]).
    observed: Vec<bool>,
    /// The parameters the body uses (`users::params_used`).
    pub(crate) used: BTreeSet<u32>,
    /// The body's workgroup uniformity, once something asked for it ([`SelectCx::uniformity`]).
    uniformity: &'a OnceCell<Uniformity>,
    /// A fragment function's quad uniformity, once something asked for it
    /// ([`SelectCx::quad_uniformity`]).
    quads: &'a OnceCell<Uniformity>,
}

impl<'a> SelectCx<'a> {
    /// The subgroup facts the function runs under: the profile's, a post-tessellation vertex
    /// function's vertex stage being Vulkan's tessellation evaluation stage.
    pub fn subgroups(&self) -> SubgroupModel {
        let model = &self.profile.fields().subgroup;
        match self.families.tessellation.eval {
            Some(_) => model.of_evaluation(),
            None => *model,
        }
    }

    /// Whether the function holds its buffers to what its accesses state
    /// (`LoweringInputs::stated_alignments`): a kernel on a device that binds its buffers, where
    /// the view of a bound buffer has one element size, so an access of 16 bytes is one only where
    /// its address is proven a multiple of 16.
    pub fn holds_stated(&self) -> bool {
        self.inputs.stated_alignments
            && stage_of(self.entry) == Stage::Kernel
            && self.profile.binds_kernel_buffers()
    }

    /// Whether buffer slot `slot` is held to no more than its accesses need, a multiple of 4: the
    /// dispatch or the draw binds it so (`LoweringInputs::word_bound_buffers`), or it is a kernel's
    /// slot an indirect command may bind (`LoweringInputs::indirect_records`), at an address no
    /// consumer checks against the kernel.
    pub fn word_bound(&self, slot: &SlotRef) -> bool {
        self.inputs.word_bound_buffers.contains(slot)
            || self.inputs.indirect_records && slot.stage == Stage::Kernel
    }

    /// The alignment proven for every byte offset at which pointer value `v` reaches its word
    /// memory ([`MemoryPlan::proven_align`]), a buffer's bind address held to what its accesses
    /// state where [`holds_stated`](Self::holds_stated).
    pub fn proven_align(&self, v: Value) -> u64 {
        (self.memory).proven_align(self.entry, v, self.holds_stated())
    }

    /// The workgroup uniformity of the entry's body, which no selection changes: worked out where
    /// it is first asked for, and on the ledger until the selection ends.
    pub(crate) fn uniformity(&self, m: &mut Meter) -> Result<&'a Uniformity, Error> {
        let known = self.uniformity;
        if let Some(u) = known.get() {
            return Ok(u);
        }
        let u = Uniformity::of(self.entry, self.body, m)?;
        Ok(known.get_or_init(|| u))
    }

    /// The uniformity of a fragment function's body among the invocations of a quad, kept as
    /// [`uniformity`](Self::uniformity) is.
    pub(crate) fn quad_uniformity(&self, m: &mut Meter) -> Result<&'a Uniformity, Error> {
        let known = self.quads;
        if let Some(u) = known.get() {
            return Ok(u);
        }
        let u = Uniformity::among_quad(self.entry, self.body, m)?;
        Ok(known.get_or_init(|| u))
    }

    /// Whether `v` is one and the same in the invocations of a fragment function's quad, or in
    /// another function's workgroup (`memory::handles::Alike`).
    pub(crate) fn alike(&self, v: Value, m: &mut Meter) -> Result<bool, Error> {
        let among = match self.stage {
            Stage::Fragment => self.quad_uniformity(m)?,
            _ => self.uniformity(m)?,
        };
        Ok(among.is_uniform_value(self.entry, v))
    }

    /// Record `note` for an access that keeps its near-equivalent where `when` holds: a note is
    /// static, so it holds for the function wherever some specialization or bound state may need
    /// it.
    pub(crate) fn note_when(&mut self, note: PrecisionNote, when: bool) {
        if when {
            self.precision.insert(note);
        }
    }

    /// The AIR type of `v` in the entry function.
    pub fn value_ty(&self, v: Value) -> Option<TypeId> {
        self.entry.module.value_ty(self.func, v)
    }

    /// `v` as a constant lowering materializes (`lower::arith::constant`).
    pub fn constant(&self, v: Value) -> Option<arith::LoweredConst> {
        arith::constant(self.entry, v)
    }

    /// The value id of plain operand `v`: an instruction's result, a parameter, or a constant
    /// lowering materializes ([`constant`](Self::constant)). Any other constant is refused.
    pub fn value_operand(&self, v: Value) -> Result<ValueId, Error> {
        if matches!(v, Value::Const(_)) && self.constant(v).is_none() {
            return Err(access::not_lowered(LowerFamily::Arith));
        }
        (self.values.id(v)).ok_or_else(|| self.invariant("an operand out of the value range"))
    }

    /// The lowered representation of value `v` of AIR type `ty`: a pointer's is the access
    /// family's, every other value's the arith family's. Both families own their legality, so
    /// this routing never changes when they grow.
    pub fn lowered_repr(&self, v: Value, ty: TypeId) -> Result<DemoteTy, Error> {
        // An intersect result is the ray tracing family's record.
        if let Some(record) = raytracing::result_repr(self, v) {
            return record;
        }
        if matches!(self.entry.module.types().get(ty), Some(Type::Ptr { .. })) {
            access::lowered_pointer(self, v)
        } else if let Some(word) = access::index::word_repr(&self.families.access, v) {
            // An index word is held as its low word.
            Ok(word)
        } else if access::handle::is_word(&self.families.access, v) {
            // A handle word is held as its handle index, or as its resource ID.
            Ok(access::handle::word_repr(self, v))
        } else if let Some(p) = access::cell::word_pointer(self, v) {
            // A pointer word from a forwarding cell is held as its pointer.
            access::lowered_pointer(self, p)
        } else {
            arith::lowered_type(self.entry, self.profile, ty)
        }
    }

    /// An internal invariant failure.
    pub fn invariant(&self, detail: &str) -> Error {
        invariant(detail)
    }

    /// The entry's binding of parameter `v`, if `v` is a parameter the entry binds: found through
    /// the memory plan's index, as [`param_binding`] finds it.
    pub fn param(&self, v: Value) -> Option<&ParamBinding> {
        let Value::Arg(a) = v else { return None };
        self.memory.abi.binding(self.entry, a.raw())
    }

    /// Whether the result of instruction `id` is observed: read by an instruction or terminator
    /// other than a phi, or by a phi whose result is observed ([`observed_results`]).
    pub fn is_observed(&self, id: InstId) -> bool {
        self.observed
            .get(id.raw() as usize)
            .copied()
            .unwrap_or(true)
    }
}

/// Whether each instruction's result is observed, by `InstId`: read by an instruction or
/// terminator of the body other than a phi, or by a phi whose own result is observed. Decode
/// drops `llvm.assume`, so a result that fed only assumptions, directly or through phis, is
/// unobserved. One pass over the body's instructions, then one over the phis it reaches; the bitmap
/// is charged to `m` and released by the caller (`insts.len()` bytes).
fn observed_results(body: &Body, m: &mut Meter) -> Result<Vec<bool>, Error> {
    let n = body.insts.len();
    let work_bytes = n.saturating_mul(std::mem::size_of::<InstId>());
    m.charge(n.saturating_add(work_bytes))?;
    let mut observed = vec![false; n];
    let mut phis = Vec::new();
    for (_, block) in body.blocks.iter() {
        for id in block.inst_ids() {
            m.tick(1)?;
            match body.insts.get(id).map(|inst| &inst.kind) {
                Some(InstKind::Phi { .. }) => phis.push(id),
                Some(kind) => kind.for_each_value(|v| {
                    observe(&mut observed, v);
                }),
                None => {}
            }
        }
    }
    // An observed phi observes its incoming values; a phi is queued at most once, when it first
    // becomes observed (or at the start, when an instruction observes it).
    let mut work: Vec<InstId> = phis
        .into_iter()
        .filter(|p| observed.get(p.raw() as usize).copied().unwrap_or(false))
        .collect();
    while let Some(p) = work.pop() {
        m.tick(1)?;
        let Some(InstKind::Phi { incoming, .. }) = body.insts.get(p).map(|inst| &inst.kind) else {
            continue;
        };
        for &(v, _) in incoming.iter() {
            if let (true, Value::Inst(i)) = (observe(&mut observed, v), v) {
                if matches!(
                    body.insts.get(i).map(|inst| &inst.kind),
                    Some(InstKind::Phi { .. })
                ) {
                    work.push(i);
                }
            }
        }
    }
    m.release(work_bytes);
    Ok(observed)
}

/// Mark `v` observed if it is an instruction's result; whether it was not already.
fn observe(observed: &mut [bool], v: Value) -> bool {
    let Value::Inst(i) = v else { return false };
    match observed.get_mut(i.raw() as usize) {
        Some(o) if !*o => {
            *o = true;
            true
        }
        _ => false,
    }
}

/// The entry's binding of parameter `v`.
pub fn param_binding(e: &Entry, v: Value) -> Option<&ParamBinding> {
    let Value::Arg(a) = v else { return None };
    e.ep.params.iter().find(|b| b.param == a.raw())
}

/// The family that owns a parameter of role `role` in a `stage` entry (its planning, its value,
/// and its module-scope objects), or the refusal of a role whose family is not implemented yet.
pub fn param_family(stage: Stage, role: &ParamRole) -> Result<LowerFamily, Error> {
    let refuse =
        |f: Feature| -> Result<LowerFamily, Error> { Err(Unsupported::not_implemented(f).into()) };
    Ok(match role {
        ParamRole::Buffer(_)
        | ParamRole::ArgumentBuffer(_)
        | ParamRole::Threadgroup(_)
        | ParamRole::IndirectConstant { .. } => LowerFamily::Access,
        ParamRole::Texture(_) => LowerFamily::Texture,
        ParamRole::Sampler { .. } => LowerFamily::Sampler,
        // The stage-in region's builtins go with the stage inputs.
        ParamRole::Builtin(Builtin::StageInGridOrigin | Builtin::StageInGridSize)
            if stage == Stage::Kernel =>
        {
            LowerFamily::StageIo
        }
        // An object or mesh function's amplification is a render stage's: a mesh function's id from
        // the push word the consumer writes for each amplification it draws, the count the
        // specialization constant. The AIR ABI refuses the id in an object function.
        ParamRole::Builtin(Builtin::AmplificationId | Builtin::AmplificationCount)
            if matches!(stage, Stage::Object | Stage::Mesh) =>
        {
            LowerFamily::StageIo
        }
        // An object or mesh function's other builtins are a kernel's.
        ParamRole::Builtin(_) if matches!(stage, Stage::Kernel | Stage::Object | Stage::Mesh) => {
            LowerFamily::Dispatch
        }
        // A fragment's lane in its 2x2 quad is its subgroup lane's, its lane in its simdgroup the
        // subgroup's where that is Metal's, and its simdgroup's width 32.
        ParamRole::Builtin(
            Builtin::ThreadIndexInQuadgroup
            | Builtin::ThreadIndexInSimdgroup
            | Builtin::ThreadsPerSimdgroup,
        ) if stage == Stage::Fragment => LowerFamily::Simd,
        ParamRole::Builtin(_)
        | ParamRole::StageIn { .. }
        | ParamRole::VertexInput { .. }
        | ParamRole::FragmentInput(_)
        | ParamRole::PatchInput(_) => LowerFamily::StageIo,
        ParamRole::ColorInput { .. } => LowerFamily::Fragment,
        // A kernel's explicit imageblock is threadgroup staging, reached only through its
        // intrinsics, which refuse what it cannot model; the implicit one is tile shading.
        ParamRole::Imageblock(ib) if ib.kind == ImageblockKind::Implicit || ib.alias_implicit => {
            return refuse(Feature::TileShading)
        }
        ParamRole::Imageblock(ib)
            if stage == Stage::Kernel && ib.kind == ImageblockKind::Explicit =>
        {
            LowerFamily::Access
        }
        // A fragment function's imageblock view is the pass's imageblock storage.
        ParamRole::Imageblock(ib)
            if stage == Stage::Fragment && ib.kind == ImageblockKind::Data =>
        {
            LowerFamily::Fragment
        }
        ParamRole::Imageblock(_) => {
            return Err(Unsupported::imageblocks(ImageblockCause::Stage).into())
        }
        ParamRole::AccelerationStructure { .. } => LowerFamily::RayTracing,
        ParamRole::FunctionTable(_) => return refuse(Feature::DynamicCall),
        // Its only readers are intersect calls, which read its words.
        ParamRole::IntersectionTable(_) => LowerFamily::RayTracing,
        ParamRole::CommandBuffer(_)
        | ParamRole::ComputePipelineState(_)
        | ParamRole::RenderPipelineState(_) => return refuse(Feature::ArgumentBufferObjects),
        // An argument buffer's member alone.
        ParamRole::DepthStencilState(_) => return refuse(Feature::IndirectRenderState),
        ParamRole::MeshGridProperties | ParamRole::Mesh(_) => LowerFamily::Mesh,
        // An object or mesh function's payload is an arena (`access::local`).
        ParamRole::Payload { .. } if matches!(stage, Stage::Object | Stage::Mesh) => {
            LowerFamily::Access
        }
        ParamRole::Payload { .. } => return refuse(Feature::MeshShading),
    })
}

/// [`param_family`] for a parameter of entry `e`: a post-tessellation vertex function's builtins
/// and patch inputs are `lower::tessellation`'s.
pub fn entry_param_family(e: &Entry, stage: Stage, role: &ParamRole) -> Result<LowerFamily, Error> {
    if tessellation::owns_param(e, role) {
        return Ok(LowerFamily::Tessellation);
    }
    param_family(stage, role)
}

fn not_lowered(f: LowerFamily) -> Error {
    Unsupported::not_implemented(Feature::Lowering(f)).into()
}

/// The family an instruction routes to, or its refusal.
enum Route {
    Family(LowerFamily),
    /// Handled by the structurizer and `lower::emit` (phis, terminators).
    Control,
    Refuse(Error),
}

fn is_ptr(cx: &SelectCx<'_>, v: Value) -> bool {
    cx.value_ty(v)
        .and_then(|t| cx.entry.module.types().get(t))
        .is_some_and(|t| matches!(t, Type::Ptr { .. }))
}

/// The symbol of declaration `decl`, for a refusal that names it.
pub(crate) fn decl_name(cx: &SelectCx<'_>, decl: FuncId) -> DiagName {
    let module = &cx.entry.module;
    let bytes = module
        .func(decl)
        .and_then(|f| module.symbols().get(f.name))
        .unwrap_or(b"?");
    DiagName::new(String::from_utf8_lossy(bytes))
}

fn route_air(cx: &SelectCx<'_>, op: &AirIntrinsic, decl: FuncId) -> Route {
    use AirIntrinsic as A;
    match op {
        A::Math(_) | A::Convert(_) | A::Pack(_) | A::Interleave(_) => {
            Route::Family(LowerFamily::Arith)
        }
        A::Atomic(_) | A::Coherent(_) | A::AsyncCopy(_) => Route::Family(LowerFamily::Access),
        A::Texture(_) => Route::Family(LowerFamily::Texture),
        A::Sampler(_) => Route::Family(LowerFamily::Sampler),
        A::BoolReduce(_) | A::Group(_) | A::IsUniform(_) | A::SimdMatrix(_) => {
            Route::Family(LowerFamily::Simd)
        }
        A::Sync(_) | A::Derivative(_) => Route::Family(LowerFamily::Barrier),
        A::Fragment(_) | A::Interpolate(_) => Route::Family(LowerFamily::Fragment),
        A::MaskVote(_) => Route::Refuse(invariant("a mask's vote survived canonicalization")),
        A::SimdgroupSize(_) => {
            Route::Refuse(invariant("a simdgroup's size survived canonicalization"))
        }
        A::FunctionConstant(_) => Route::Refuse(invariant(
            "a function-constant intrinsic survived canonicalization",
        )),
        // A kernel's explicit imageblock, and a tile function's implicit one.
        A::Imageblock(_) => Route::Family(LowerFamily::Access),
        // The null intersection table only feeds intersect calls.
        A::FunctionTable(FunctionTable::NullIntersection) | A::Intersect(_) => {
            Route::Family(LowerFamily::RayTracing)
        }
        // Filling an intersection function table's buffer slot.
        A::FunctionTable(FunctionTable::SetIntersectionBuffer) => Route::Refuse(
            Unsupported::not_implemented(Feature::IntersectionFunctionTable)
                .naming(decl_name(cx, decl))
                .into(),
        ),
        // A table's word read by its resource id, which devirtualization made.
        A::FunctionTable(FunctionTable::Word) => Route::Family(LowerFamily::Access),
        A::FunctionTable(_) => {
            Route::Refuse(Unsupported::not_implemented(Feature::DynamicCall).into())
        }
        // A structure's instance count is the consumer's.
        A::AccelerationStructure(crate::air::intrinsics::AccelerationStructure::InstanceCount) => {
            Route::Family(LowerFamily::RayTracing)
        }
        A::AccelerationStructure(_) => Route::Refuse(
            Unsupported::not_implemented(Feature::RayTracing)
                .naming(decl_name(cx, decl))
                .into(),
        ),
        A::Tensor(_) => Route::Refuse(Unsupported::not_implemented(Feature::Tensors).into()),
        // An encoder operation is the access family's (`access::object`).
        A::IndirectCommand(_) => Route::Family(LowerFamily::Access),
        A::Mesh(_) => Route::Family(LowerFamily::Mesh),
        // Canonicalization makes every vector data call its element accesses.
        A::VectorData(_) => Route::Refuse(invariant(
            "a vector data function survived canonicalization",
        )),
        // And every shuffle its element reads.
        A::Shuffle(_) => Route::Refuse(invariant("a shuffle survived canonicalization")),
        // Every work-group copy its accesses, in a kernel, which alone has a threadgroup.
        A::GroupCopy(_) => Route::Refuse(
            Unsupported::not_implemented(Feature::Lowering(LowerFamily::Dispatch))
                .naming(decl_name(cx, decl))
                .into(),
        ),
        // And every one of these its arithmetic.
        A::OpenClMath(_) => Route::Refuse(invariant("a maths function survived canonicalization")),
        // And every packed numbers' function its own, but a pack whose rounding or saturation is no
        // constant, which MSL cannot spell, and an extract whose first number is none or no whole
        // number of extracts in, whose pipeline Metal refuses.
        A::PackedNumbers(_) => Route::Refuse(
            Unsupported::not_implemented(Feature::Lowering(LowerFamily::Arith))
                .naming(decl_name(cx, decl))
                .into(),
        ),
        A::PatchControlPoints => Route::Family(LowerFamily::Tessellation),
        // Canonicalization answers every space query of a generic pointer (`canon::generic`).
        A::PointerSpace(_) => Route::Refuse(invariant(
            "a generic pointer's space query survived canonicalization",
        )),
        // Canonicalization made every read of a global built-in at a constant lane a read of a
        // built-in parameter, but a fragment's read of one Metal refuses there, which is
        // refused as its own feature; a read at another lane is not lowered.
        A::GlobalBuiltin(g) if cx.stage == Stage::Fragment && g.var.metal_refuses_in_fragment() => {
            Route::Refuse(
                Unsupported::not_implemented(Feature::GlobalBuiltinInFragment)
                    .naming(decl_name(cx, decl))
                    .into(),
            )
        }
        A::GlobalBuiltin(_) => Route::Refuse(
            Unsupported::not_implemented(Feature::Lowering(LowerFamily::Dispatch)).into(),
        ),
        // Canonicalization reads each of them from the hidden buffer of a kernel compiled in
        // OpenCL mode; no other pipeline has the values, and Metal makes no other pipeline of a
        // function that reads them.
        A::WorkItem(_) => Route::Refuse(
            Unsupported::not_implemented(Feature::Lowering(LowerFamily::Dispatch))
                .naming(decl_name(cx, decl))
                .into(),
        ),
    }
}

/// Exhaustive, so a newly decoded variant is a compile error here rather than a silent route.
/// The memory markers (`llvm.lifetime.*`, `llvm.assume`, `llvm.experimental.noalias.scope.decl`)
/// never reach it: decode drops them (`air::intrinsics::Dropped`; dropping a lifetime marker only
/// extends a lifetime), so they have no variant.
fn route_llvm(op: &LlvmIntrinsic) -> Route {
    use LlvmIntrinsic as L;
    match op {
        L::Memset { .. } | L::Memcpy { .. } => Route::Family(LowerFamily::Access),
        L::Agx(_) => Route::Family(LowerFamily::Simd),
        L::Float { .. } | L::Int { .. } | L::Abs { .. } | L::Cttz { .. } | L::Ctlz { .. } => {
            Route::Family(LowerFamily::Arith)
        }
        // A narrow integer's operation canonicalization did not fold over constants: no SPIR-V
        // type has its width.
        L::NarrowInt { .. } => Route::Refuse(not_lowered(LowerFamily::Arith)),
        // Canonicalization replaces each by the arithmetic it is.
        L::Overflowing { .. } => Route::Refuse(not_lowered(LowerFamily::Arith)),
    }
}

/// The total routing of instruction `id`.
fn route(cx: &SelectCx<'_>, id: InstId, inst: &Inst) -> Route {
    use crate::air::ir::Callee;
    // An intersection's primitive-data pointer is only moved; any other reader is refused.
    if let Some(e) = raytracing::primitive_data_reader(cx, id, inst) {
        return Route::Refuse(e);
    }
    match &inst.kind {
        InstKind::Phi { .. }
        | InstKind::Ret(_)
        | InstKind::Br { .. }
        | InstKind::CondBr { .. }
        | InstKind::Switch { .. }
        | InstKind::Unreachable => Route::Control,
        // A store of an intersection's primitive-data pointer is the ray tracing family's.
        InstKind::Store { val, .. } if raytracing::is_primitive_data(cx, *val) => {
            Route::Family(LowerFamily::RayTracing)
        }
        InstKind::Alloca { .. }
        | InstKind::Load { .. }
        | InstKind::Store { .. }
        | InstKind::Gep { .. }
        | InstKind::AtomicRmw { .. }
        | InstKind::CmpXchg { .. } => Route::Family(LowerFamily::Access),
        InstKind::Fence(_) => Route::Family(LowerFamily::MemoryModel),
        InstKind::Cast {
            op: CastOp::PtrToInt | CastOp::IntToPtr | CastOp::AddrSpaceCast,
            ..
        } => Route::Family(LowerFamily::Access),
        InstKind::Cast { v, .. } | InstKind::Freeze(v) if is_ptr(cx, *v) => {
            Route::Family(LowerFamily::Access)
        }
        InstKind::ICmp { a, .. } if is_ptr(cx, *a) => Route::Family(LowerFamily::Access),
        InstKind::Select { t, .. } if is_ptr(cx, *t) => Route::Family(LowerFamily::Access),
        // A field of an intersect result is the ray tracing family's, and so is its primitive-data
        // pointer carried through an aggregate.
        InstKind::ExtractValue { agg, .. }
            if raytracing::is_intersect_result(cx.body, *agg)
                || raytracing::is_primitive_data(cx, Value::Inst(id)) =>
        {
            Route::Family(LowerFamily::RayTracing)
        }
        InstKind::BinOp { .. }
        | InstKind::FNeg { .. }
        | InstKind::Cast { .. }
        | InstKind::ICmp { .. }
        | InstKind::FCmp { .. }
        | InstKind::Select { .. }
        | InstKind::Freeze(_)
        | InstKind::ExtractElement { .. }
        | InstKind::InsertElement { .. }
        | InstKind::ShuffleVector { .. }
        | InstKind::ExtractValue { .. }
        | InstKind::InsertValue { .. } => Route::Family(LowerFamily::Arith),
        InstKind::Call(call) => match &call.callee {
            Callee::Air { op, decl } => route_air(cx, op, *decl),
            Callee::Llvm { op, .. } => route_llvm(op),
            // Canon's post-check refuses every indirect call by what it calls.
            Callee::Indirect { .. } => Route::Refuse(invariant("an indirect call survived canon")),
            // The one direct call canonicalization keeps: a post-tessellation entry's
            // control-point fetch.
            Callee::Direct(f) if tessellation::is_control_point_fetch(cx.entry, *f) => {
                Route::Family(LowerFamily::Tessellation)
            }
            Callee::Direct(_) => Route::Refuse(invariant("a direct call survived inlining")),
            Callee::UnknownIntrinsic(_) => {
                Route::Refuse(Unsupported::not_implemented(Feature::UnknownIntrinsic).into())
            }
            // Canon's post-check refuses every call whose immediates are not constants.
            Callee::Unbound { .. } => {
                Route::Refuse(invariant("an unbound intrinsic survived canon"))
            }
        },
    }
}

/// Select the family strategy of `inst`.
fn select_inst(
    cx: &mut SelectCx<'_>,
    at: InstId,
    inst: &Inst,
    family: LowerFamily,
    m: &mut Meter,
) -> Result<Strategy, Error> {
    Ok(match family {
        LowerFamily::Arith => Strategy::Arith(arith::select(cx, at, inst, m)?),
        LowerFamily::Access => Strategy::Access(Box::new(access::select(cx, at, inst, m)?)),
        LowerFamily::Texture => Strategy::Texture(Box::new(texture::select(cx, at, inst, m)?)),
        LowerFamily::Sampler => Strategy::Sampler(sampler::select(cx, at, inst)?),
        LowerFamily::Simd => Strategy::Simd(Box::new(simd::select(cx, at, inst, m)?)),
        LowerFamily::Barrier => Strategy::Barrier(sync::barrier::select(cx, at, inst)?),
        LowerFamily::MemoryModel => Strategy::Barrier(sync::memory_model::select(cx, inst)?),
        LowerFamily::Fragment => Strategy::Fragment(fragment::select(cx, at, inst)?),
        LowerFamily::Tessellation => Strategy::Tessellation(tessellation::select(cx, at, inst)?),
        LowerFamily::RayTracing => Strategy::RayTracing(raytracing::select(cx, at, inst, m)?),
        LowerFamily::Mesh => Strategy::Mesh(mesh::select(cx, at, inst)?),
        LowerFamily::StageIo | LowerFamily::Dispatch => {
            return Err(invariant("an instruction routed to an interface family"))
        }
    })
}

/// Plan every used parameter through its family ([`param_family`]). A family's `select_param`
/// succeeds only for a parameter whose value its `param_value` then produces, in the value's
/// lowered representation (`SelectCx::lowered_repr`), wherever an instruction or terminator reads
/// it.
fn select_params(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    let entry = cx.entry;
    // Every argument without a binding is one a function-constant predicate removed, and
    // canonicalization gave each read of it its absent value or refused it, but for the removed
    // textures and samplers it kept, which are the absent handle and need no plan of their own.
    let unbound = cx.used.iter().any(|&i| {
        !entry.ep.params.iter().any(|b| b.param == i)
            && !entry.absent_handles.iter().any(|b| b.param == i)
    });
    if unbound {
        return Err(invariant("a read of an argument without a binding"));
    }
    for b in &entry.ep.params {
        if !cx.used.contains(&b.param) {
            continue;
        }
        select_param(cx, b).map_err(|e| located_param(e, cx, Some(b.param)))?;
    }
    Ok(())
}

/// Plan the used parameter `b` through its family ([`entry_param_family`]).
fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<(), Error> {
    match entry_param_family(cx.entry, cx.stage, &b.role)? {
        LowerFamily::Access => access::select_param(cx, b),
        LowerFamily::Texture => texture::select_param(cx, b),
        LowerFamily::Sampler => sampler::select_param(cx, b),
        LowerFamily::Dispatch => dispatch::select_param(cx, b),
        LowerFamily::StageIo => stage_io::select_param(cx, b),
        LowerFamily::Fragment => fragment::select_param(cx, b),
        LowerFamily::Tessellation => tessellation::select_param(cx, b),
        LowerFamily::RayTracing => raytracing::select_param(cx, b),
        LowerFamily::Simd => simd::select_param(cx, b),
        LowerFamily::Mesh => mesh::select_param(cx, b),
        LowerFamily::Arith | LowerFamily::Barrier | LowerFamily::MemoryModel => Err(invariant(
            "a parameter routed to an instruction-only family",
        )),
    }
}

/// The smallest `u32` that is no literal of `literals`. One exists whenever fewer than 2^32
/// literals fit 32 bits (`air::canon` leaves no wider one).
pub fn miss_literal(literals: &BTreeSet<u64>) -> Option<u32> {
    let mut miss = 0u64;
    for &l in literals {
        if l == miss {
            miss += 1;
        } else if l > miss {
            break;
        }
    }
    u32::try_from(miss).ok()
}

/// The 32-bit selector form of a switch selector of AIR type `air` whose lowered representation
/// (`lower::arith::lowered_type`) is `lowered` and whose switches have `literals`.
///
/// Each form assumes the lowered value holds the AIR integer zero-extended, so its bits are the
/// case literals': an `i8`/`i16` held at its own width, an `Int(2..=32)` in the 32-bit container,
/// an `Int(33..=64)` in the 64-bit one. Any other pairing of AIR type and representation is not a
/// form this function knows and is refused until one is added for it.
pub fn selector_form(
    air: &Type,
    lowered: &DemoteTy,
    literals: &BTreeSet<u64>,
) -> Result<SelectorForm, Error> {
    let DemoteTy::Scalar(repr) = lowered else {
        return Err(not_lowered(LowerFamily::Arith));
    };
    match (air, *repr) {
        (Type::Int(1), ScalarTy::Bool) => Ok(SelectorForm::Bool),
        (Type::Int(w @ (8 | 16)), ScalarTy::Int { bits }) if bits == *w => {
            Ok(SelectorForm::ZeroExtend)
        }
        // Every integer up to 32 bits is held zero-extended in a `u32`, and case literals are
        // zero-extended bit patterns: the container is the selector.
        (Type::Int(2..=32), ScalarTy::Int { bits: 32 }) => Ok(SelectorForm::Direct),
        (Type::Int(33..=64), ScalarTy::Int { bits: 64 }) => {
            let miss = miss_literal(literals).ok_or_else(|| not_lowered(LowerFamily::Arith))?;
            Ok(SelectorForm::Narrow64 { miss })
        }
        _ => Err(not_lowered(LowerFamily::Arith)),
    }
}

/// Whether `p`'s device holds `e`'s private memory: what a driver backs with scratch, the plan's
/// `private_bytes` (the private arena where it is not in the runtime's device memory, which a
/// kernel's past the floor is, `memory::plan::ArenaLayout::device`; and each typed `alloca`, call
/// stacks among them, and each
/// constant held as a `Private` variable that an access indexes at run time), may take a thread
/// up to `device::function_storage::ceiling`: the profile's `function_storage`, or Metal's 192 KiB
/// for a function of a render pipeline. Past it the entry is `Unsupported{PrivateMemory}`, or
/// `Unsupported{Recursion}` with a call stack, needing more. Past the profile's own value (the
/// floor, 16 KiB) an entry within that ceiling records `PrecisionNote::FunctionStorageAssumed`,
/// which it returns. A private arena past its `u32` offsets is first the translator's own bound, a
/// property of its encoding that selection refuses at the arena's first pointer
/// (`LimitExceeded(PrivateArenaBytes)`), so the device's storage is not asked.
fn function_storage(
    e: &Entry,
    mp: &MemoryPlan,
    p: &DeviceProfile,
) -> Result<Option<PrecisionNote>, Error> {
    let required = mp.private_bytes;
    let storage = p.fields().function_storage;
    if mp.priv_arena.static_size > crate::budget::PRIVATE_ARENA_BYTES {
        return Ok(None);
    }
    let available = function_storage::ceiling(storage, stage_of(e));
    if required > available {
        let feature = match e.call_stack {
            Some(_) => Feature::Recursion,
            None => Feature::PrivateMemory,
        };
        let limit = Capability::Limit {
            limit: VkLimit::FunctionStorageBytesPerThread,
            required,
            available,
        };
        return Err(Unsupported::needs(feature, limit).into());
    }
    Ok((required > storage).then_some(PrecisionNote::FunctionStorageAssumed))
}

/// The forms a plan takes that a plan made again gives another way (`pipeline::compile`'s stage
/// bound), each by what the module of the first showed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forms {
    /// A kernel's widest mode.
    pub widest: simd::WidestPin,
    /// A fragment function's `[[stencil]]` output on a device without stencil export.
    pub stencil: stage_io::StencilForm,
}

impl From<simd::WidestPin> for Forms {
    fn from(widest: simd::WidestPin) -> Forms {
        Forms {
            widest,
            stencil: stage_io::StencilForm::ByBits,
        }
    }
}

/// Select the plan of `e` under `inputs`, in `forms`: a kernel weighed for the `Emulated` tier in
/// place of its widest mode's pin or keeping it, and a fragment function's stencil output drawn by
/// bits where it may be, or not.
pub fn select(
    e: &Entry,
    mp: &MemoryPlan,
    p: &DeviceProfile,
    (inputs, uniform, forms): (&LowerInputs, &BTreeSet<VaryingKey>, impl Into<Forms>),
    m: &mut Meter,
) -> Result<Plan, Error> {
    let forms = forms.into();
    let func = e
        .module
        .func(e.func)
        .ok_or_else(|| invariant("the entry function is missing"))?;
    let body = func
        .body
        .as_ref()
        .ok_or_else(|| invariant("the entry function has no body"))?;
    let storage_note = function_storage(e, mp, p)?;
    let stage = stage_of(e);
    let quads = p.fields().subgroup.quad_instructions(Stage::Fragment);
    let inputs = texture::handle_inputs((e, body, mp), (stage, quads), inputs, m)?;
    let inputs = &*inputs;
    let observed = observed_results(body, m)?;
    let observed_bytes = observed.len();
    let root_sets = match access::root_sets::plan(e, mp, m) {
        Ok(r) => r,
        Err(err) => {
            m.release(observed_bytes);
            return Err(err);
        }
    };
    let root_bytes = root_sets.charged();
    let (uniformity, quads) = (OnceCell::new(), OnceCell::new());
    // The user varyings a vertex function writes the same at every vertex of a primitive, which
    // a fragment function of its pipeline reads flat where it interpolates them.
    let mut families = FamilyPlans::default();
    families.stage_io.interface.uniform_outputs = uniform.iter().cloned().collect();
    let cx = SelectCx {
        entry: e,
        body,
        memory: mp,
        profile: p,
        inputs,
        stage,
        values: mp.values,
        push: BTreeSet::new(),
        // A call stack's depth, and OpenCL mode, which a compiled kernel's pipeline must match. No
        // variant is chosen for the mode's 1D images: each reads the 2D texture Apple's OpenCL
        // binds for it, and the consumer refuses a 1D texture there, whose read Metal does not
        // define (Macs answer it differently).
        facts: (e.call_stack.into_iter())
            .map(|stack| RuntimeFact::CallStackDepth { depth: stack.depth })
            .chain(inputs.open_cl_mode.then_some(RuntimeFact::OpenClMode))
            .collect(),
        boxed: 0,
        // Private memory past the floor rests on no measurement, as does a group operation in a
        // branch no measurement says Metal speculates. A rate-map decoder canon compiled is Apple's
        // over Metal's bytes: no note.
        precision: (storage_note.into_iter())
            .chain(
                e.unmeasured_speculation
                    .then_some(PrecisionNote::UnmeasuredGroupSpeculation),
            )
            .collect(),
        descriptors: DescriptorCounts::default(),
        simd: SimdClass::None,
        tangled: BTreeSet::new(),
        derivatives: BTreeSet::new(),
        families,
        root_sets,
        phis: access::phis::PhiFacts::default(),
        func: e.func,
        observed,
        used: crate::lower::users::params_used(body),
        uniformity: &uniformity,
        quads: &quads,
    };
    let result = select_entry(cx, body, forms, m);
    for known in [&uniformity, &quads] {
        m.release(known.get().map_or(0, Uniformity::ledger_bytes));
    }
    m.release(observed_bytes);
    m.release(root_bytes);
    result
}

fn select_entry(
    mut cx: SelectCx<'_>,
    body: &Body,
    forms: Forms,
    m: &mut Meter,
) -> Result<Plan, Error> {
    // A vertex or mesh function of a module stating `agx.allow_mismatched_component_counts` as 1,
    // which link reads when a fragment input's component count differs from its output's.
    cx.families.stage_io.interface.mismatched_component_counts =
        cx.entry.ep.mismatched_component_counts;
    tessellation::plan_entry(&mut cx).map_err(|e| located_param(e, &cx, None))?;
    // The framebuffer-fetch forms first: a write the function computes over its input attachment
    // decides its output's interface variable.
    fragment::plan_entry(&mut cx).map_err(|e| located_param(e, &cx, None))?;
    stage_io::plan_entry(&mut cx, forms.stencil).map_err(|e| located_param(e, &cx, None))?;
    mesh::plan_entry(&mut cx).map_err(|e| located_param(e, &cx, None))?;

    // The strategy table, and the walk's scratch: which parameters are read, and the block of
    // every use (for demotion).
    let n = cx.values.len();
    let table = n.saturating_mul(std::mem::size_of::<Option<Strategy>>());
    let bytes = table.saturating_add(n.saturating_mul(8));
    m.charge(bytes)?;
    // The pointer phis' incoming values, once per phi, before any use reads them.
    let phis = access::phis::plan(&mut cx, m);
    // The incoming offsets belong to the plan. A refusal drops them with the strategy table.
    let on_error = bytes.saturating_add(cx.families.access.local.phi_offset_bytes());
    let phis = match phis {
        Ok(p) => p,
        Err(err) => {
            m.release(on_error);
            return Err(err);
        }
    };
    let phi_bytes = phis.charged();
    cx.phis = phis;
    // The facts the function holds, on the ledger from the walk to the plan ([`charge_facts`]):
    // a function sampling many slots holds a fact for each.
    let mut fact_bytes = Growth::default();
    let selected = select_body(&mut cx, body, &mut fact_bytes, m);
    // The facts are held until `finish` moves them into the plan.
    let result = selected.and_then(|sel| finish(cx, sel, forms.widest, &mut fact_bytes, m));
    m.release(phi_bytes);
    // The plan holds the strategy table and the facts through emission and serialization: they
    // stay on the ledger.
    match &result {
        Ok(_) => m.release(bytes - table),
        Err(_) => {
            m.release(on_error);
            m.release(fact_bytes.charged());
        }
    }
    result
}

/// Charge to `m` the growth of the facts and the strategies' boxes `cx` holds since `held` last charged them (`tree_bytes`
/// of each entry).
fn charge_facts(cx: &SelectCx<'_>, held: &mut Growth, m: &mut Meter) -> Result<(), Error> {
    let footprint =
        tree_bytes(cx.facts.len(), std::mem::size_of::<RuntimeFact>()).saturating_add(cx.boxed);
    held.charge_to(footprint, m)?;
    Ok(())
}

/// What the instruction walk produced.
struct BodySelection {
    strategy: Vec<Option<Strategy>>,
    selectors: BTreeMap<ValueId, SelectorForm>,
    cross: Vec<(ValueId, DemoteTy)>,
    phis: Vec<(ValueId, DemoteTy)>,
}

/// A texture or sampler family's refusal of an `air.*` call that names nothing names the
/// intrinsic's declaration (diagnostics only): one family refuses many operations alike.
fn named_image_call(cx: &SelectCx<'_>, inst: &Inst, family: LowerFamily, e: Error) -> Error {
    let image = matches!(family, LowerFamily::Texture | LowerFamily::Sampler);
    match (e, &inst.kind) {
        (Error::Unsupported(u), InstKind::Call(c)) if image && u.symbol.is_none() => {
            match c.callee {
                crate::air::ir::Callee::Air { decl, .. } => u.naming(decl_name(cx, decl)).into(),
                _ => u.into(),
            }
        }
        (e, _) => e,
    }
}

fn located(e: Error, cx: &SelectCx<'_>, block: u32, inst: InstId) -> Error {
    match e {
        Error::Unsupported(u) if !u.is_placed() => Error::Unsupported(u.placed_at(
            Location::function(cx.entry.ep.name.clone(), Some(block), Some(inst.raw())),
        )),
        other => other,
    }
}

/// An interface refusal without a location, located at the entry's ABI metadata: at argument
/// `arg` for a parameter's, else at the entry (its outputs and execution modes). One tied to a
/// render pipeline attachment keeps it there.
fn located_param(e: Error, cx: &SelectCx<'_>, arg: Option<u32>) -> Error {
    match e {
        Error::Unsupported(u) if !u.is_placed() => Error::Unsupported(u.placed_at(
            Location::metadata(Some(cx.entry.ep.name.clone()), arg, None),
        )),
        other => other,
    }
}

/// Whether emission produces a value for `v` under the strategies selected: a lowered constant, a
/// parameter its family loads, or an instruction whose strategy yields one, a phi among them.
fn produced(cx: &SelectCx<'_>, strategy: &[Option<Strategy>], v: Value) -> bool {
    match v {
        Value::Const(_) => cx.constant(v).is_some(),
        Value::Arg(_) => {
            cx.param(v).is_some() || access::handle::absent_param(cx.entry, v).is_some()
        }
        Value::Inst(i) => {
            let valued = (cx.values.inst(i))
                .and_then(|id| strategy.get(id.index())?.as_ref())
                .is_some_and(|s| s.yields_value());
            let phi =
                (cx.body.insts.get(i)).is_some_and(|i| matches!(i.kind, InstKind::Phi { .. }));
            valued || phi
        }
    }
}

fn select_body(
    cx: &mut SelectCx<'_>,
    body: &Body,
    fact_bytes: &mut Growth,
    m: &mut Meter,
) -> Result<BodySelection, Error> {
    let values = cx.values;
    let mut strategy: Vec<Option<Strategy>> = vec![None; values.len()];
    // The defining block of every instruction, and whether it yields a lowered SSA value.
    let mut def_block: Vec<u32> = vec![u32::MAX; body.insts.len()];
    let mut switch_literals: BTreeMap<Value, BTreeSet<u64>> = BTreeMap::new();
    let mut phis = Vec::new();
    for (b, block) in body.blocks.iter() {
        for id in block.inst_ids() {
            if let Some(d) = def_block.get_mut(id.raw() as usize) {
                *d = b.raw();
            }
        }
    }
    // The index extensions and words, before any family asks for them.
    access::index::plan_extensions(cx, m)?;
    // The encodings each pointer-cell slot group's loads read, before any store.
    access::cell::plan_reads(cx, m)?;
    // The handle words, before any use of one is selected.
    access::handle::plan_words(cx, m)?;
    // The spin reads, before any atomic is selected.
    access::atomic::spin::plan(cx, m)?;
    // The indirect-command object words, before any use of one is selected.
    access::object::plan_objects(cx, m)?;
    // The primitive-data stores nothing reads back, before any store.
    raytracing::plan_unread_stores(cx, m)?;
    select_params(cx)?;
    // The `half` chains' operations held at `float` precision, before any of them is selected.
    cx.families.arith.held_at_float = arith::half_chain::plan(cx, m)?;
    // The differences computed the other way round, before any of them is selected.
    cx.families.arith.turned = arith::difference::plan(cx, m)?;
    // The running sums computed in two parts, before any of their steps is selected.
    cx.families.arith.running = arith::running::plan(cx, m)?;

    for (b, block) in body.blocks.iter() {
        for id in block.inst_ids() {
            m.tick(1)?;
            let inst = body
                .insts
                .get(id)
                .ok_or_else(|| invariant("a block names a missing instruction"))?;
            let vid = values
                .inst(id)
                .ok_or_else(|| invariant("an instruction out of the value range"))?;
            let outcome = match route(cx, id, inst) {
                Route::Refuse(e) => Err(e),
                Route::Family(f) => select_inst(cx, id, inst, f, m)
                    .map_err(|e| named_image_call(cx, inst, f, e))
                    .map(|s| {
                        cx.boxed = cx.boxed.saturating_add(s.boxed_bytes());
                        if let Some(slot) = strategy.get_mut(vid.index()) {
                            *slot = Some(s);
                        }
                    }),
                Route::Control => match &inst.kind {
                    InstKind::Phi { .. } => arith::aggregate::refuse_supplier(cx, inst)
                        .and_then(|()| cx.lowered_repr(Value::Inst(id), inst.ty))
                        .map(|t| phis.push((vid, t))),
                    InstKind::Ret(v) => stage_io::select_return(cx, id, *v),
                    InstKind::Switch { v, cases, .. } => {
                        switch_literals
                            .entry(*v)
                            .or_default()
                            .extend(cases.iter().map(|(l, _)| *l));
                        Ok(())
                    }
                    _ => Ok(()),
                },
            };
            outcome.map_err(|e| located(e, cx, b.raw(), id))?;
            charge_facts(cx, fact_bytes, m)?;
        }
    }
    // Four word stores of one block at consecutive words of one slot, once each is selected.
    access::quad::plan(cx, body, &mut strategy, m)?;

    // Operands of terminators must be values emission can produce, in their lowered
    // representation. A parameter reaching here was planned by its family (`select_params`
    // refuses every used parameter its family cannot produce).
    let available = |v: Value, strategy: &[Option<Strategy>]| -> Result<DemoteTy, Error> {
        let ty = cx
            .value_ty(v)
            .ok_or_else(|| invariant("a terminator operand without a type"))?;
        if !produced(cx, strategy, v) {
            return Err(not_lowered(LowerFamily::Arith));
        }
        cx.lowered_repr(v, ty)
    };
    let mut selectors = BTreeMap::new();
    for (b, block) in body.blocks.iter() {
        let Some(t) = block.last().and_then(|t| body.insts.get(t).map(|i| (t, i))) else {
            continue;
        };
        let (tid, term) = t;
        let check = |v: Value| -> Result<DemoteTy, Error> {
            available(v, &strategy).map_err(|e| located(e, cx, b.raw(), tid))
        };
        match &term.kind {
            InstKind::CondBr { c, .. } => {
                check(*c)?;
            }
            InstKind::Switch { v, .. } => {
                let lowered = check(*v)?;
                let air = cx
                    .value_ty(*v)
                    .and_then(|t| cx.entry.module.types().get(t))
                    .ok_or_else(|| invariant("a switch selector without a type"))?;
                let lits = switch_literals.get(v).cloned().unwrap_or_default();
                let form = selector_form(air, &lowered, &lits)
                    .map_err(|e| located(e, cx, b.raw(), tid))?;
                let id = values
                    .id(*v)
                    .ok_or_else(|| invariant("a switch selector out of range"))?;
                selectors.insert(id, form);
            }
            _ => {}
        }
    }

    // Block-crossing values: an instruction result used outside its block; a phi's incoming
    // value is used at the end of its incoming block (the parallel copy). What an instruction or a
    // copy reads is `FamilyPlans::reads` and `FamilyPlans::incoming_read` (an index extension's
    // narrow operand; the value a forwarding `extractvalue` forwards), the hooks `lower::emit` imports and the predicated walk demotes and reloads through. A result
    // whose strategy yields no value (the read sampler; an aggregate that holds a pointer) has
    // nothing to carry: each of its users was selected above, and either ignores it (a texture
    // read, an `extractvalue` that the memory analysis resolves) or was refused.
    let mut cross: BTreeMap<ValueId, DemoteTy> = BTreeMap::new();
    let index = cx.families.read_index(body.insts.len());
    // One instruction's reads, each with the block it is read in.
    let mut uses: Vec<(Value, u32)> = Vec::new();
    for (b, block) in body.blocks.iter() {
        for id in block.inst_ids() {
            m.tick(1)?;
            let Some(inst) = body.insts.get(id) else {
                continue;
            };
            uses.clear();
            match &inst.kind {
                InstKind::Phi { incoming, .. } => {
                    for (v, from) in incoming.iter() {
                        uses.push((cx.families.incoming_read(body, *v), from.raw()));
                    }
                }
                _ => cx
                    .families
                    .reads_indexed(&index, body, id, inst, |r| uses.push((r, b.raw()))),
            }
            for &(v, at) in &uses {
                let Value::Inst(d) = v else { continue };
                let home = def_block.get(d.raw() as usize).copied().unwrap_or(u32::MAX);
                if home == at {
                    continue;
                }
                let Some(def) = body.insts.get(d) else {
                    continue;
                };
                let id = values
                    .inst(d)
                    .ok_or_else(|| invariant("a use out of the value range"))?;
                let valueless = strategy
                    .get(id.index())
                    .and_then(Option::as_ref)
                    .is_some_and(|s| !s.yields_value());
                if valueless {
                    continue;
                }
                let ty = cx
                    .lowered_repr(v, def.ty)
                    .map_err(|e| located(e, cx, b.raw(), d))?;
                cross.insert(id, ty);
            }
        }
    }
    // The narrow results whose bits above their width no use reads, unmasked.
    arith::demand::drop_unread_wraps(body, values, &mut strategy, m)?;
    phis.sort();
    Ok(BodySelection {
        strategy,
        selectors,
        cross: cross.into_iter().collect(),
        phis,
    })
}

fn finish(
    mut cx: SelectCx<'_>,
    mut sel: BodySelection,
    widest_pin: simd::WidestPin,
    fact_bytes: &mut Growth,
    m: &mut Meter,
) -> Result<Plan, Error> {
    let p = cx.profile;
    let stage = cx.stage;
    // Each family completes its own plan and contributes its descriptors, facts, simd class,
    // and tangled instructions before the combined checks below.
    stage_io::finish(&mut cx)?;
    if stage == Stage::Vertex {
        cx.families.stage_io.interface.instanced_attributes =
            cx.inputs.instanced_attributes.iter().copied().collect();
    }
    fragment::finish(&mut cx, m)?;
    access::tile::finish(&mut cx)?;
    texture::finish(&mut cx)?;
    sampler::finish(&mut cx)?;
    // The lane reads where some lane may not take part (a kernel's outside workgroup-uniform
    // control flow, every one of another stage), whose subgroup-tier form needs `Ballot`, before
    // the simd class selects the tier.
    simd::partly_live(&mut cx, &sel.strategy, m)?;
    simd::whole_quads(&mut cx, &sel.strategy, m)?;
    simd::finish(&mut cx, m)?;
    sync::memory_model::finish(&mut cx)?;
    arith::finish(&mut cx, m)?;

    // An object function's partial threadgroups read its region; so do a kernel's under its input.
    mesh::plan_partial_groups(&mut cx)?;
    // A kernel an indirect command dispatches, and a mesh render pipeline's function one draws
    // with, reads its regions of its command's record.
    stage_io::record::plan_own(&mut cx);
    let slots = access::finish_slots(&mut cx, m)?;
    if let Some(body) = (cx.entry.module.func(cx.entry.func)).and_then(|f| f.body.as_ref()) {
        cx.families.access.joined = access::joined::plan(&cx, &sel.strategy, body, m)?;
    }
    sync::memory_model::finish_coherent_slots(&mut cx, &slots)?;
    charge_facts(&cx, fact_bytes, m)?;
    let descriptors = cx.descriptors;
    if let Some(over) = descriptors.over(p) {
        return Err(Unsupported::needs(Feature::DescriptorCount, over).into());
    }

    texture::push_sizes(&mut cx);
    let mut placement = push::place(stage, push::base(&cx), p.push_window(), &cx.push);
    // A vertex function reads the slots its commands bind past its push window in its command's
    // record. The field that finds it lies past every slot's word, so no pushed field moves.
    if stage_io::record::plan_spilled_slots(&mut cx, &placement) {
        placement = push::place(stage, push::base(&cx), p.push_window(), &cx.push);
    }
    access::accept_placement(&cx, &placement)?;
    // On the floor every stage that pushes more than one short field ends with its tail, a hole
    // above the others, so every load a driver widens from them stays inside its upload.
    push::check_floor(&placement, p.push_window()).map_err(invariant)?;

    // A kernel compiled for dispatches with a partial simdgroup emulates its simdgroups whatever
    // tier the profile's subgroups give them, and depends on that variant. A large kernel whose
    // `Direct` tier pins the device's widest mode (`simd::widest_pin`) emulates them on every
    // dispatch, which no variant selects, unless the emulated tier refuses it below or the kernel
    // keeps the pin (`widest_pin`, a plan made again past its driver's stage bound).
    let model = &cx.subgroups();
    let variant = cx.inputs.emulated_simdgroups && stage == Stage::Kernel;
    // A kernel whose every cross-lane operation stays inside its quad takes its quads from the
    // subgroup at the size the device gives, where the device's narrowest size is below 32: no
    // pin, so no widest mode to weigh.
    let quad_free =
        !variant && simd::quad_only(&sel.strategy) && subgroup::quad_free(&cx.simd, stage, model);
    let widest = !variant
        && !quad_free
        && widest_pin == simd::WidestPin::Weighed
        && simd::widest_pin(&cx, &sel.strategy, m)?;
    let mut tier = if variant || widest {
        subgroup::emulated_tier(&cx.simd, stage, model)?
    } else if quad_free {
        Tier::Direct
    } else {
        subgroup::tier(&cx.simd, stage, model)?
    };
    cx.families.simd.quad_free = quad_free;
    if tier == Tier::Emulated {
        match simd::workgroup::check(&mut cx, &sel.strategy, &mut sel.cross, m) {
            // The emulated tier's exchange carries its own active flags.
            Ok(()) => cx.families.simd.partly_live.clear(),
            // A kernel the emulated tier refuses, which changed nothing, keeps its `Direct` tier
            // where only the widest mode chose emulation.
            Err(Error::Unsupported(_)) if widest => tier = Tier::Direct,
            Err(e) => return Err(e),
        }
        cx.families.simd.widest_pin = widest && tier == Tier::Emulated;
    }
    if tier != Tier::Emulated {
        // A workgroup barrier part of the workgroup skips is walked predicated in every tier.
        simd::divergent::barriers(&mut cx, &sel.strategy, &mut sel.cross, tier, m)?;
    }
    // A fragment function's group operations run full quads, as Metal runs its helpers.
    simd::full_quads(&mut cx)?;
    // The threadgroup arena's words, now that every access and the tier are known.
    access::local::choose_words(&mut cx, tier);
    let requirement = if cx.families.simd.quad_free {
        subgroup::quad_requirement(stage, model)
    } else {
        subgroup::requirement(tier, stage, model)
    };
    let dispatch = match stage {
        Stage::Kernel | Stage::Object | Stage::Mesh => Some(dispatch::plan_kernel(&mut cx, tier)?),
        Stage::Vertex | Stage::Fragment => None,
    };

    let precision: Vec<PrecisionNote> = cx.precision.into_iter().collect();
    let plan = Plan {
        stage,
        values: cx.values,
        strategy: sel.strategy,
        slots,
        push: placement,
        selectors: sel.selectors,
        cross: sel.cross,
        phis: sel.phis,
        tangled: cx.tangled,
        dispatch,
        simd: (cx.simd, tier),
        subgroup: requirement,
        descriptors,
        families: cx.families,
        facts: cx.facts.into_iter().collect(),
        precision,
        private_bytes: cx.memory.private_bytes,
    };
    identity_admits(&plan)?;
    Ok(plan)
}

/// Whether fact `f` names state of a bound texture or sampler the identity domains do not source
/// yet: anything but a texture's presence, its format's missing alpha and its border texels,
/// which its resource ID holds.
fn identity_unsourced(f: &RuntimeFact) -> bool {
    matches!(
        f,
        RuntimeFact::ImageViewShape { .. } | RuntimeFact::StorageTextureNumericType { .. }
    )
}

/// Under the identity domains on profile `p`, the plans lowered so far: a kernel, a vertex or a
/// fragment function that reaches memory only through its buffer slots' device addresses (a
/// kernel on a device that binds its buffer arguments, through its slots' storage views of set 0
/// at their pushed bind offsets, `AccessPlan::robust_views`), the
/// device addresses it loads or makes from integers (`access::dynamic`, no root table), its
/// textures' and runtime samplers' resource IDs and its constexpr samplers' pushed indices, with no
/// descriptor and no state of a bound texture or sampler but its resource ID's: a texture's
/// presence, its format's missing alpha and the border texels a read through a sampler reads
/// (`SlotPlan::identity_lowered`, [`identity_unsourced`]). The values it reads of the encoder are
/// pushed: the dispatch's region, a texture's size (`PushField::TextureSize`), a storage texture's
/// integer channel widths, its level count
/// and the first element of its levels' run in set 1's storage array (`PushField::TextureLevels`,
/// `PushField::TextureLevelBase`, `PushField::TextureWordBase` for the 64-bit views of a `ulong` texture
/// an atomic updates, whose texture buffer's memory is `PushField::TexelBufferMemory`), the compute
/// encoder's stage-in region's address (`PushField::StageInRegionAddress`) and the stride a kernel's stage-in layout
/// of `MTLBufferLayoutStrideDynamic` reads its buffer's bind at (`PushField::StageInStride`), the
/// stride of a vertex layout whose
/// attributes the function pulls (`PushField::VertexBufferStride`): a post-tessellation function's
/// control points and patches, and a plain vertex function's layouts that a pipeline made for
/// indirect command buffers pulls; the render encoder's alpha test
/// reference code a fragment function under the private alpha test compares with
/// (`PushField::AlphaTestReference`); the encoder's blend color, by which one that blends an
/// attachment itself weighs a term (`PushField::BlendColor`); the positions of the pass's samples
/// (`PushField::SamplePositions`); the index of the sampled-texture array's element a
/// fragment function reads a colour attachment through (`PushField::FetchedColor`, framebuffer
/// fetch on a device with neither ordered form), and the second-plane array's element of its
/// alpha plane where the attachment holds one (`PushField::FetchedPlane`); the stencil bit a fragment function whose
/// stencil output is drawn by bits keeps (`PushField::StencilBit`), and the word that says what
/// each face's fragments leave of one at its color location (`PushField::StencilFaces`); the render
/// pass's length, at or past which a
/// vertex function that writes `[[render_target_array_index]]` stores `Layer` 0
/// (`PushField::RenderTargetArrayLength`); the address of the runtime's memory that holds a
/// kernel's private arena past the floor (`PushField::PrivateArenaAddress`), and of the
/// pipeline's constant data (`PushField::ConstantDataAddress`); the address of the texture
/// buffers' swizzle table (`PushField::TexelSwizzles`) and of the textures' level table
/// (`PushField::HandleLevels`) and of their 64-bit views (`PushField::HandleWords`); the draw's viewport
/// count, at or past which a vertex function that writes `[[viewport_array_index]]` stores
/// `ViewportIndex` 0 (`PushField::ViewportCount`); the draw's viewport depth range, which a
/// vertex function under the depth range fold folds into its position
/// (`PushField::DepthRangeFold`), and the map of its viewport, which one under the viewport fold
/// does (`PushField::ViewportFold`), or both of each viewport for one that selects its viewport
/// (`PushField::ViewportFolds`); and a vertex function's indirect command buffer
/// execution range and command (`PushField::IndirectRange`, `PushField::IndirectSequence`,
/// `PushField::IndirectBase`), or its commands' records and their layout
/// (`PushField::IndirectRecords`, `PushField::IndirectLayout`), which a fragment function reads
/// too. Its
/// fields past the push window are a parameter block, whose address the window holds. Its refusal
/// names the first form the plan holds that they do not lower ([`identity_refusal`]).
fn identity_admits(plan: &Plan) -> Result<(), Error> {
    match identity_refusal(plan) {
        None => Ok(()),
        Some(form) => Err(identity_unsupported(form)),
    }
}

/// The identity domains' refusal of a form a plan holds, by its cause and name.
fn identity_unsupported((cause, form): (IdentityCause, String)) -> Error {
    Unsupported::identity(cause)
        .naming(DiagName::new(form))
        .into()
}

/// What the identity domains refuse of texture slot `slot`: its type or its bound texture's state.
fn texture_state(slot: SlotRef) -> (IdentityCause, String) {
    (
        IdentityCause::TextureState,
        format!(
            "texture argument {slot:?}: a type the identity arrays hold no element of, or state of \
             the bound texture beyond its resource ID"
        ),
    )
}

/// The refusal of a plan that reads texture slot `slot` in a form the identity arrays hold no
/// element of ([`identity_admits`]).
pub(crate) fn refuse_texture_state(slot: SlotRef) -> Error {
    identity_unsupported(texture_state(slot))
}

/// Whether the identity domains push encoder value `field`, placed at `loc`, for a plan whose
/// buffer arguments are reached through their storage views where `views`
/// (`AccessPlan::robust_views`): the encoder values [`identity_admits`] reads, a buffer slot's
/// bounds and the zero address its checked loads read, a bicubic sample's texel treatment, the
/// parameter block's address in the push window, and a slot's bind offset where the views are
/// reached. The match names every field, with no wildcard: a field added to [`PushField`] does not
/// compile until it is placed on one side of it.
fn identity_pushes(field: PushField, loc: PushLoc, views: bool) -> bool {
    match field {
        PushField::ArgumentTableAddress => matches!(loc, PushLoc::Push { .. }),
        PushField::SlotBindOffset(_) => views,
        PushField::SlotGuestBase(_)
        | PushField::SlotBounds(_)
        | PushField::ZeroAddress
        | PushField::DispatchRegion
        | PushField::GroupCountsAddress
        | PushField::TextureIntegerChannels(_)
        | PushField::TextureLevels(_)
        | PushField::TextureSize(_)
        | PushField::TextureLevelBase(_)
        | PushField::TextureWordBase(_)
        | PushField::TexelBufferMemory(_)
        | PushField::BicubicTexels(_)
        | PushField::TextureRows(_)
        | PushField::ConstexprSampler(_)
        | PushField::StageInRegionAddress
        | PushField::StageInStride(_)
        | PushField::VertexBufferStride(_)
        | PushField::AlphaTestReference
        | PushField::BlendColor
        | PushField::SamplePositions
        | PushField::FetchedColor { .. }
        | PushField::FetchedPlane { .. }
        | PushField::StencilBit
        | PushField::StencilFaces
        | PushField::RenderTargetArrayLength
        | PushField::PrivateArenaAddress
        | PushField::ConstantDataAddress
        | PushField::TexelSwizzles
        | PushField::HandleLevels
        | PushField::HandleWords
        | PushField::ViewportCount
        | PushField::DepthRangeFold
        | PushField::ViewportFold
        | PushField::ViewportFolds
        | PushField::IndirectRange
        | PushField::IndirectSequence
        | PushField::IndirectBase
        | PushField::IndirectRecords
        | PushField::IndirectLayout
        | PushField::CommandStrides
        | PushField::CommandHeader => true,
        PushField::TessellationFactorInstanceStride
        | PushField::TessellationFactorScale
        | PushField::PatchControlPoints
        | PushField::InstanceCount(_)
        | PushField::TessellationFactorAddress
        | PushField::PatchIndexAddress
        | PushField::ControlPointIndexAddress
        | PushField::TailWord => false,
    }
}

/// The first form plan `plan` holds that the identity domains do not lower yet, as a Metal
/// program reaches it, which [`identity_admits`]'s refusal names (diagnostics only); `None` where
/// it holds none.
fn identity_refusal(plan: &Plan) -> Option<(IdentityCause, String)> {
    // A kernel on a device that binds its buffer arguments reaches each storage view at its
    // pushed bind offset (`AccessPlan::robust_views`).
    let views = plan.families.access.robust_views;
    let field = (plan.push.fields.iter()).find(|f| !identity_pushes(f.field, f.loc, views));
    if let Some(f) = field {
        return Some((
            IdentityCause::EncoderValue,
            format!("an encoder value the function reads as {:?}", f.field),
        ));
    }
    if (plan.slots.iter().flatten())
        .any(|c| !(c.form == BufferForm::Psb || views && c.form == BufferForm::Descriptor))
    {
        return Some((
            IdentityCause::Descriptor,
            "a buffer argument not reached through its device address".to_owned(),
        ));
    }
    if let Some(s) = (plan.families.texture.slots.values()).find(|s| !s.identity_lowered()) {
        return Some(texture_state(s.slot));
    }
    if let Some(f) = plan.facts.iter().find(|f| identity_unsourced(f)) {
        return Some((
            IdentityCause::TextureState,
            format!("state of a bound texture or sampler beyond its resource ID ({f:?})"),
        ));
    }
    // A bound kernel's views are set 0's storage buffers, one a view slot, its uniform views
    // (`AccessPlan::uniform`) uniform buffers there.
    let bound = match views {
        true => (plan.slots.iter().flatten())
            .filter(|c| c.form == BufferForm::Descriptor)
            .count() as u64,
        false => 0,
    };
    let uniform = plan.families.access.uniform.len() as u64;
    if plan.descriptors.descriptors() != bound
        || u64::from(plan.descriptors.storage_buffers) != bound - uniform
        || u64::from(plan.descriptors.uniform_buffers) != uniform
    {
        return Some((
            IdentityCause::Descriptor,
            "a resource bound through a descriptor".to_owned(),
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every selector form is reached from the AIR type and the lowered representation the arith
    /// family gives it, and a representation of another width is refused rather than reinterpreted.
    #[test]
    fn selector_forms_follow_the_lowered_representation() {
        let int = |bits| DemoteTy::Scalar(ScalarTy::Int { bits });
        let lits: BTreeSet<u64> = [0, 1, 5].into_iter().collect();
        let form = |air: Type, lowered: &DemoteTy| selector_form(&air, lowered, &lits);
        assert_eq!(
            form(Type::Int(1), &DemoteTy::Scalar(ScalarTy::Bool)),
            Ok(SelectorForm::Bool)
        );
        assert_eq!(form(Type::Int(8), &int(8)), Ok(SelectorForm::ZeroExtend));
        assert_eq!(form(Type::Int(16), &int(16)), Ok(SelectorForm::ZeroExtend));
        assert_eq!(form(Type::Int(32), &int(32)), Ok(SelectorForm::Direct));
        // The held forms: narrow widths are zero-extended in their container.
        for w in [2, 8, 16, 24, 31] {
            assert_eq!(
                form(Type::Int(w), &int(32)),
                Ok(SelectorForm::Direct),
                "i{w}"
            );
        }
        // Two words are not a representation of any integer.
        let words = DemoteTy::Vector {
            elem: ScalarTy::Int { bits: 32 },
            len: 2,
        };
        for w in [33, 40, 63, 64] {
            assert_eq!(
                form(Type::Int(w), &int(64)),
                Ok(SelectorForm::Narrow64 { miss: 2 }),
                "i{w}"
            );
            assert_eq!(
                form(Type::Int(w), &words),
                Err(not_lowered(LowerFamily::Arith)),
                "i{w}"
            );
        }
        assert_eq!(
            form(Type::Int(32), &words),
            Err(not_lowered(LowerFamily::Arith))
        );
        for (air, lowered) in [
            (Type::Int(16), int(8)),
            (Type::Int(64), int(32)),
            (Type::Int(40), int(32)),
            (Type::Int(24), int(64)),
            (Type::Int(32), DemoteTy::Scalar(ScalarTy::Bool)),
            (Type::Int(24), int(24)),
            (
                Type::Int(8),
                DemoteTy::Vector {
                    elem: ScalarTy::Int { bits: 8 },
                    len: 2,
                },
            ),
        ] {
            assert_eq!(
                form(air, &lowered),
                Err(not_lowered(LowerFamily::Arith)),
                "{lowered:?}"
            );
        }
    }

    /// Every per-stage descriptor limit is checked for its own kind, samplers stay out of
    /// `maxPerStageResources`, and color attachments count only there.
    #[test]
    fn descriptor_counts_check_every_per_stage_limit() {
        let mut p = crate::pipeline::testing::profile("lavapipe").expect("profile");
        p.edit(|x| {
            x.limits.max_per_stage_descriptor_samplers = 2;
            x.limits.max_per_stage_descriptor_uniform_buffers = 2;
            x.limits.max_per_stage_descriptor_storage_buffers = 2;
            x.limits.max_per_stage_descriptor_sampled_images = 2;
            x.limits.max_per_stage_descriptor_storage_images = 2;
            x.limits.max_per_stage_resources = 4;
            x.limits.max_per_stage_descriptor_acceleration_structures = 2;
        });
        let none = DescriptorCounts::default();
        assert_eq!(none.over(&p), None);
        let cases: [(DescriptorCounts, VkLimit); 7] = [
            (
                DescriptorCounts {
                    samplers: 3,
                    ..none
                },
                VkLimit::MaxPerStageDescriptorSamplers,
            ),
            (
                DescriptorCounts {
                    uniform_buffers: 3,
                    ..none
                },
                VkLimit::MaxPerStageDescriptorUniformBuffers,
            ),
            (
                DescriptorCounts {
                    storage_buffers: 3,
                    ..none
                },
                VkLimit::MaxPerStageDescriptorStorageBuffers,
            ),
            (
                DescriptorCounts {
                    sampled_images: 3,
                    ..none
                },
                VkLimit::MaxPerStageDescriptorSampledImages,
            ),
            (
                DescriptorCounts {
                    storage_images: 3,
                    ..none
                },
                VkLimit::MaxPerStageDescriptorStorageImages,
            ),
            (
                DescriptorCounts {
                    storage_buffers: 2,
                    sampled_images: 2,
                    color_attachments: 1,
                    ..none
                },
                VkLimit::MaxPerStageResources,
            ),
            (
                DescriptorCounts {
                    acceleration_structures: 3,
                    ..none
                },
                VkLimit::MaxPerStageDescriptorAccelerationStructures,
            ),
        ];
        for (c, limit) in cases {
            let over = c.over(&p);
            assert!(
                matches!(over, Some(Capability::Limit { limit: l, .. }) if l == limit),
                "{c:?}: {over:?}"
            );
        }
        let samplers_are_no_resource = DescriptorCounts {
            samplers: 2,
            storage_buffers: 2,
            sampled_images: 2,
            ..none
        };
        assert_eq!(samplers_are_no_resource.over(&p), None);
        assert_eq!(samplers_are_no_resource.descriptors(), 6);
        let sum = samplers_are_no_resource.plus(&DescriptorCounts {
            storage_buffers: 1,
            ..none
        });
        assert_eq!(sum.storage_buffers, 3);
    }

    /// The 64-bit selector's miss value is no case literal, so a selector whose high word is set
    /// matches no case.
    #[test]
    fn the_miss_literal_is_the_smallest_unused_u32() {
        let set = |v: &[u64]| v.iter().copied().collect::<BTreeSet<u64>>();
        assert_eq!(miss_literal(&set(&[])), Some(0));
        assert_eq!(miss_literal(&set(&[1, 2, 7])), Some(0));
        assert_eq!(miss_literal(&set(&[0, 1, 2, 7])), Some(3));
        assert_eq!(miss_literal(&set(&[0, 2])), Some(1));
        assert_eq!(miss_literal(&set(&[0, u64::from(u32::MAX)])), Some(1));
        for lits in [set(&[0, 1, 5]), set(&[3, 4]), set(&[0, 1, 2, 3])] {
            let m = miss_literal(&lits).expect("free");
            assert!(!lits.contains(&u64::from(m)));
        }
    }

    /// Every parameter role of a family not implemented yet is refused, in every stage, as its
    /// family's typed feature.
    #[test]
    fn object_parameter_roles_are_refused_as_their_family() {
        use crate::air::abi::{
            AbiInt, AccelerationStructureKind, ImageblockArg, ImageblockKind, ObjectArg, Slot,
        };
        let arg = ObjectArg {
            location: Slot {
                index: AbiInt::Const(0),
                count: AbiInt::Const(1),
            },
            access: None,
        };
        let roles = [
            (ParamRole::FunctionTable(arg), Feature::DynamicCall),
            (
                ParamRole::CommandBuffer(arg),
                Feature::ArgumentBufferObjects,
            ),
            (
                ParamRole::ComputePipelineState(arg),
                Feature::ArgumentBufferObjects,
            ),
            (
                ParamRole::RenderPipelineState(arg),
                Feature::ArgumentBufferObjects,
            ),
            (
                ParamRole::DepthStencilState(arg),
                Feature::IndirectRenderState,
            ),
        ];
        let imageblock = |kind, alias_implicit| {
            ParamRole::Imageblock(ImageblockArg {
                kind,
                data_size: Some(16),
                layout: None,
                master: None,
                alias_implicit,
            })
        };
        for stage in [Stage::Kernel, Stage::Vertex, Stage::Fragment] {
            for (role, feature) in &roles {
                assert_eq!(
                    param_family(stage, role),
                    Err(Unsupported::not_implemented(feature.clone()).into()),
                    "{stage:?} {role:?}"
                );
            }
            // A kernel's explicit imageblock is the access family's threadgroup staging; the
            // implicit imageblock, and an explicit one aliased onto it, are tile shading.
            let explicit = if stage == Stage::Kernel {
                Ok(LowerFamily::Access)
            } else {
                Err(Unsupported::imageblocks(ImageblockCause::Stage).into())
            };
            assert_eq!(
                param_family(stage, &imageblock(ImageblockKind::Explicit, false)),
                explicit,
                "{stage:?}"
            );
            for role in [
                imageblock(ImageblockKind::Implicit, false),
                imageblock(ImageblockKind::Explicit, true),
            ] {
                assert_eq!(
                    param_family(stage, &role),
                    Err(Unsupported::not_implemented(Feature::TileShading).into()),
                    "{stage:?} {role:?}"
                );
            }
            // A fragment function's imageblock view is the fragment family's.
            let data = if stage == Stage::Fragment {
                Ok(LowerFamily::Fragment)
            } else {
                Err(Unsupported::imageblocks(ImageblockCause::Stage).into())
            };
            assert_eq!(
                param_family(stage, &imageblock(ImageblockKind::Data, false)),
                data,
                "{stage:?}"
            );
            // An acceleration structure is the ray tracing family's, which decides on the
            // device, and so is an intersection function table, which intersect calls read.
            assert_eq!(
                param_family(stage, &ParamRole::IntersectionTable(arg)),
                Ok(LowerFamily::RayTracing),
                "{stage:?}"
            );
            for kind in [
                AccelerationStructureKind::Primitive,
                AccelerationStructureKind::Instance,
            ] {
                assert_eq!(
                    param_family(stage, &ParamRole::AccelerationStructure { kind, arg }),
                    Ok(LowerFamily::RayTracing),
                    "{stage:?} {kind:?}"
                );
            }
        }
    }
}
