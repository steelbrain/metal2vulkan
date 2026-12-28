//! `ModuleBuilder`: module-scope declarations and `finalize`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::device::subgroup::SubgroupRequirement;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SpecKey, VaryingKey};
use crate::spirv::builder::function::FunctionBuilder;
use crate::spirv::dead::Offer;
use crate::spirv::error::{
    BResult, BuildError, ControlRule, Dangling, EntryRule, GlobalRule, TypeRule,
};
use crate::spirv::ids::{BlockId, ConstId, FuncId, GlobalId, TypeId, Value, VarId};
use crate::spirv::ir::{
    Block, ConstBits, Constant, Consts, Decl, Dim, EntryPoint, ExecMode, ExecModel, Function,
    GlobalKind, GlobalVar, ImageType, ImageUsage, InstNode, IoDecor, IoDir, LayoutRule, LocalVar,
    LoopMeta, Merge, Phi, PushMember, Shape, SpecOp, StorageClass, StructLayout, Terminator, Type,
    TypedModule, Types, ValueDef, ValueOrigin,
};
use crate::spirv::requirements;

/// A function under construction.
#[derive(Clone, Debug)]
pub(super) struct FunctionDraft {
    pub(super) ret: TypeId,
    pub(super) params: Vec<Value>,
    pub(super) param_tys: Vec<TypeId>,
    pub(super) blocks: Vec<BlockId>,
    pub(super) vars: Vec<VarId>,
    /// Set by `FunctionBuilder::finish`.
    pub(super) fn_ty: Option<TypeId>,
    /// Started by [`ModuleBuilder::kept_routine`].
    pub(super) kept: bool,
}

/// A block under construction: `term` is `None` until the block is terminated.
#[derive(Clone, Debug)]
pub(super) struct BlockDraft {
    pub(super) func: FuncId,
    pub(super) phis: Vec<Phi>,
    pub(super) insts: Vec<InstNode>,
    pub(super) merge: Option<Merge>,
    pub(super) term: Option<Terminator>,
}

/// Builds one SPIR-V 1.5 module through typed constructors. Every method checks its typing rules
/// before recording anything, so a rejected call leaves the builder unchanged.
#[derive(Debug, Default)]
pub struct ModuleBuilder {
    types: Types,
    consts: Consts,
    const_values: Vec<Value>,
    pub(super) values: Vec<ValueDef>,
    globals: Vec<GlobalVar>,
    resources: HashMap<ResourceSlot, GlobalId>,
    varyings: HashMap<(VaryingKey, IoDir), GlobalId>,
    builtins: HashMap<(crate::spv::BuiltIn, IoDir), GlobalId>,
    /// Whether a builtin input is declared as a `Private` copy the entry stores
    /// ([`ModuleBuilder::copy_builtin_inputs`]).
    copying_inputs: bool,
    /// Each builtin input declared while [`ModuleBuilder::copying_inputs`], with its copy.
    input_copies: Vec<(GlobalId, GlobalId)>,
    push: Vec<PushMember>,
    push_global: Option<GlobalId>,
    pub(super) functions: Vec<FunctionDraft>,
    pub(super) blocks: Vec<BlockDraft>,
    pub(super) vars: Vec<LocalVar>,
    pub(super) loops: Vec<LoopMeta>,
    /// The header of every switch-at-use, in creation order.
    pub(super) switches_at_use: Vec<BlockId>,
    entry: Option<EntryPoint>,
    decls: Vec<Decl>,
    /// Builtin outputs decorated `Invariant`.
    invariant: BTreeSet<GlobalId>,
    /// User varyings decorated `PerPrimitiveEXT` (`ModuleBuilder::per_primitive`).
    per_primitive: BTreeSet<GlobalId>,
    /// Every storage buffer and storage image resource is decorated `Coherent`
    /// (`ModuleBuilder::coherent_resources`).
    coherent: bool,
    /// Storage-image resources decorated `Volatile` (`ModuleBuilder::volatile`).
    volatile: BTreeSet<GlobalId>,
    /// Buffer bindings whose memory nothing in the module writes (`ModuleBuilder::unwritten_buffer`).
    unwritten_buffers: BTreeSet<ResourceSlot>,
    /// Buffer bindings whose memory no other binding or address reaches
    /// (`ModuleBuilder::unaliased_buffer`).
    unaliased_buffers: BTreeSet<ResourceSlot>,
    /// Storage image arrays whose elements no other array reaches (`ModuleBuilder::apart`).
    apart: BTreeSet<GlobalId>,
    /// The enabling capability lowering chose for a builtin whose registry offers alternatives
    /// (`requirements::builtin_enablers`).
    enabling: BTreeMap<GlobalId, crate::spv::Capability>,
    /// The subgroup requirement the plan chose (`ModuleBuilder::subgroup`); none when the lowering
    /// states none.
    subgroup: Option<SubgroupRequirement>,
    /// Every result that carries a non-uniform descriptor element (`Inst::carries_non_uniform`):
    /// decorated `NonUniform`, and refused where it would reach an undecorated operand.
    pub(super) non_uniform: BTreeSet<Value>,
    /// The `Function` variables the emitter holds workgroup uniform by construction
    /// (`FunctionBuilder::note_uniform_var`). Nothing emitted depends on it: a record for the
    /// checks of `spirv::testing::barriers`, kept only where they build.
    #[cfg(test)]
    pub(super) uniform_vars: BTreeSet<VarId>,
    /// Heap bytes inside the blocks (their instruction and phi storage, and the instructions'
    /// boxed operand lists), counted as they grow so [`ModuleBuilder::footprint`] need not walk the
    /// blocks.
    pub(super) block_bytes: usize,
    /// The bytes of every switch split's working tables: each literal with its arm's chunk, each
    /// arm's chunk, the groups, each group's literals by chunk, and the cases regrouped by chunk. A
    /// split frees them when it returns, so [`ModuleBuilder::footprint`] keeps them for the rest of
    /// the module, an upper bound of their peak that the emitters' polls charge like the blocks'
    /// growth.
    pub(super) split_bytes: usize,
    /// The narrow format bits the lowering noted for values it holds widened, by format and value:
    /// `FunctionBuilder::note_bits` and `bits_of`. Nothing here changes the IR.
    pub(super) bits: HashMap<(NarrowFmt, Value), NotedBits>,
    /// The vector and lane each lane extract the lowering noted reads (`FunctionBuilder::note_lane`).
    pub(super) lanes: HashMap<Value, (Value, u32)>,
    /// The vector, lane value, and lane index of each narrow lane insert the lowering noted
    /// (`FunctionBuilder::note_insert`).
    pub(super) inserts: HashMap<Value, (Value, Value, u32)>,
    /// The 32-bit integer values whose top bit the lowering noted a literal clears
    /// (`FunctionBuilder::note_top_clear`).
    pub(super) top_clear: HashSet<Value>,
    /// The parts of each `OpCompositeConstruct` of a vector of `f32` lanes, the type a narrow
    /// float is held in, by result (`FunctionBuilder::vector_parts`), so a narrow vector's bits
    /// can be read from its parts' (`lower::arith::narrow::to_bits`). Nothing here changes the IR.
    pub(super) vector_parts: HashMap<Value, Box<[Value]>>,
    /// The heap bytes of [`ModuleBuilder::vector_parts`]' part lists, for
    /// [`ModuleBuilder::footprint`].
    pub(super) vector_part_bytes: usize,
    /// The constant lanes of each vector of 64-bit integers the builder made one lane at a time of
    /// constants and other values, by result (`FunctionBuilder::long_lanes`). Nothing here changes the
    /// IR.
    pub(super) long_lanes: HashMap<Value, [Option<u64>; 4]>,
    /// The value and constant each 32-bit unsigned sum of a value and a constant the lowering
    /// noted adds (`FunctionBuilder::note_sum`). Nothing here changes the IR.
    pub(super) sums: HashMap<Value, (Value, u32)>,
    /// How each struct the builder made holds its members, and what each extract from a struct
    /// reads (`FunctionBuilder::member_source`): every `OpCompositeConstruct` and
    /// `OpCompositeInsert` of a struct type and every `OpCompositeExtract` from one, by result.
    /// Nothing here changes the IR.
    pub(super) structs: HashMap<Value, StructOp>,
    /// The heap bytes of [`ModuleBuilder::structs`]' parts and paths, for
    /// [`ModuleBuilder::footprint`].
    pub(super) struct_bytes: usize,
    /// The 16-bit integer each zero extension to 32 bits the lowering noted widens
    /// (`FunctionBuilder::note_widened16`).
    pub(super) widened16: HashMap<Value, Value>,
    /// The 16-bit float (scalar or vector) each `OpFConvert` to 32 bits widens, by its result
    /// (`FunctionBuilder::convert`): a conversion of the result back to 16 bits is that float,
    /// exactly. A widening of a conversion from 32 bits is not listed: that pair is a rounding to
    /// `half` (`lower::arith::narrow::HalfUse::rounds`), kept whole.
    pub(super) widened_halves: HashMap<Value, Value>,
    /// The result of every `OpFConvert` from 32 to 16 bits (`FunctionBuilder::convert`).
    pub(super) narrowed_floats: HashSet<Value>,
    /// Every `OpUndef` result (`FunctionBuilder::is_undef`).
    pub(super) undefs: HashSet<Value>,
    /// The dynamic texel offsets the lowering asked to be taken as constants, by offset value
    /// (`FunctionBuilder::arm_offset`).
    pub(super) offset_arms: HashMap<Value, crate::spirv::builder::ops::image::ArmedOffset>,
    /// The equal values the lowering offered (`FunctionBuilder::offer`), in offer order.
    pub(super) offers: Vec<Offer>,
    /// The offer groups handed out (`FunctionBuilder::offer_group`).
    pub(super) offer_groups: u32,
    /// The encode of a narrow vector computed for its lanes' stores in a block, with its offer
    /// group (`FunctionBuilder::note_encode`).
    pub(super) encodes: HashMap<(NarrowFmt, Value), (Value, BlockId, u32)>,
    /// How the lowering rounds an `f32` to `half` ([`ModuleBuilder::quantize_form`]).
    quantize_form: QuantizeForm,
    /// Whether that rounding is the device's own rather than one controlled to be Metal's
    /// ([`ModuleBuilder::native_half`]).
    native_half: bool,
    /// Whether a `half`'s NaN bits are the device's conversion's under the float controls
    /// ([`ModuleBuilder::native_half_nans`]).
    native_half_nans: bool,
    /// Whether a `half` rounded by the device's `OpQuantizeToF16` takes the sign of the value
    /// rounded ([`ModuleBuilder::half_signs`]).
    half_signs: bool,
    /// The roundings to `half` by integer arithmetic emitted, and their words past the estimate
    /// of a rounding ([`ModuleBuilder::integer_halves`]).
    integer_halves: (u32, u64),
    /// Whether the module computes `half` on the device's 16-bit instructions
    /// ([`ModuleBuilder::sixteen_bit_half`]).
    sixteen_bit_half: bool,
}

/// How the lowering rounds an `f32` to `half` (`lower::arith::narrow`): the device's own
/// rounding. Lowering takes it from the profile's `shaderFloat16` and float-controls properties
/// (`ArithPlan::quantize`). `Controlled` gives Metal's conversion to `half` (to nearest even on the
/// half grid, half denormals kept, infinity from 65520 up) by the Vulkan spec, and `Integer` by its
/// arithmetic; `Device` and
/// `Converted` are within `PrecisionNote::NativeHalfQuantize`'s or `NativeHalfConversion`'s bound.
/// It also chooses how a `half` is widened from its bits (`narrow::from_bits`): `OpFConvert` of
/// the bits read as a 16-bit float in `Converted` and `Controlled` ([`QuantizeForm::sixteen`]),
/// `UnpackHalf2x16` in `Device` and `Integer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QuantizeForm {
    /// The device's `OpQuantizeToF16` alone, on a profile without `shaderFloat16`: a result
    /// below the smallest normal half may be a zero.
    #[default]
    Device,
    /// No quantize: `OpFConvert` to a 16-bit float and back, each decorated `NoContraction`, on a
    /// profile with `shaderFloat16` whose float controls do not make the conversion Metal's.
    Converted,
    /// No quantize: `OpFConvert` to a 16-bit float and back, each decorated `NoContraction`, in
    /// an entry that declares `RoundingModeRTE`, `DenormPreserve` and `SignedZeroInfNanPreserve`
    /// for 16 bits (and the modes the device's independence ties to them), where the profile has
    /// `shaderFloat16` and those float controls: Metal's `half(float)` by the Vulkan spec, which
    /// makes such a conversion correctly rounded to nearest even with denormals, signed zeros,
    /// infinities and NaNs kept, and forbids removing it (`narrow::controlled_modes`).
    Controlled,
    /// No quantize: integer arithmetic on the bits of the `f32`, on a profile without
    /// `shaderFloat16` whose device's `OpQuantizeToF16` is unusable
    /// (`DeviceDescription::quantize_to_f16_unusable`): Metal's `half(float)` of every value.
    Integer,
}

impl QuantizeForm {
    /// Whether the module can hold a 16-bit float: its profile has `shaderFloat16`.
    pub fn sixteen(self) -> bool {
        matches!(self, QuantizeForm::Converted | QuantizeForm::Controlled)
    }
}

/// A 16-bit float format the lowering holds widened in `f32`, whose bits it may note.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NarrowFmt {
    Half,
    BFloat,
}

/// How a struct value holds its members, or which member of a struct a value reads
/// ([`ModuleBuilder::structs`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum StructOp {
    /// An `OpCompositeConstruct` of the struct from these members.
    Construct(Box<[Value]>),
    /// An `OpCompositeInsert` of `object` at `indices` into struct `composite`.
    Insert {
        object: Value,
        composite: Value,
        indices: Box<[u32]>,
    },
    /// An `OpCompositeExtract` of the member at `indices` of struct `composite`.
    Extract {
        composite: Value,
        indices: Box<[u32]>,
    },
}

/// Noted format bits of a value: each lane's low 16 bits are the format bits of that lane of
/// the value (the bits above them are zero but in the lanes `dirty` has a bit for), valid
/// wherever the value is when `at` is `None`, else only in block `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NotedBits {
    pub(super) bits: Value,
    pub(super) dirty: u32,
    pub(super) at: Option<BlockId>,
}

impl ModuleBuilder {
    /// An empty module.
    pub fn new() -> ModuleBuilder {
        ModuleBuilder::default()
    }

    /// Round an `f32` to `half` in `form`. Emission sets it before any instruction, from the
    /// profile; a builder that never sets it emits [`QuantizeForm::Device`].
    pub fn set_quantize_form(&mut self, form: QuantizeForm) {
        self.quantize_form = form;
    }

    /// How the lowering rounds an `f32` to `half` ([`ModuleBuilder::set_quantize_form`]).
    pub fn quantize_form(&self) -> QuantizeForm {
        self.quantize_form
    }

    /// Whether the [`ModuleBuilder::quantize_form`] is the device's own rounding, native half
    /// rounding, rather than one controlled to be Metal's. Emission sets it with the
    /// form; a builder that never sets it takes its form as Metal's.
    pub fn set_native_half(&mut self, native: bool) {
        self.native_half = native;
    }

    /// Whether the module's `half` rounding is the device's own
    /// ([`ModuleBuilder::set_native_half`]).
    pub fn native_half(&self) -> bool {
        self.native_half
    }

    /// Whether a `half`'s NaN bits are left to the device's conversion where the module rounds
    /// through it under the float controls ([`QuantizeForm::Controlled`]): a `half` texel takes the
    /// rounding's NaN. Emission sets it with the form; a builder that never sets it keeps a
    /// texel's NaN.
    pub fn set_native_half_nans(&mut self, native: bool) {
        self.native_half_nans = native;
    }

    /// Whether a `half`'s NaN bits are the device's conversion's
    /// ([`ModuleBuilder::set_native_half_nans`]).
    pub fn native_half_nans(&self) -> bool {
        self.native_half_nans
    }

    /// Set whether each `half` rounding in [`QuantizeForm::Device`] gives its result the sign of
    /// the value rounded: `OpQuantizeToF16` may answer a zero of either sign for a negative zero or
    /// a value too small for a normal `half`. Emission sets it where the function reads the sign of
    /// a `half` (`ArithPlan::half_signs`); a builder that never sets it leaves the sign to the
    /// device.
    pub fn set_half_signs(&mut self, kept: bool) {
        self.half_signs = kept;
    }

    /// Whether a `half` rounded by the device's `OpQuantizeToF16` takes the sign of the value
    /// rounded ([`ModuleBuilder::set_half_signs`]).
    pub fn half_signs(&self) -> bool {
        self.half_signs
    }

    /// Count one rounding to `half` by integer arithmetic ([`QuantizeForm::Integer`]), which takes
    /// up to `past` words more than the estimate of a rounding the plan's census holds.
    pub fn count_integer_half(&mut self, past: u32) {
        self.integer_halves.0 = self.integer_halves.0.saturating_add(1);
        self.integer_halves.1 = self.integer_halves.1.saturating_add(u64::from(past));
    }

    /// The roundings [`ModuleBuilder::count_integer_half`] counted, and their words past the
    /// plan's estimates.
    pub fn integer_halves(&self) -> (u32, u64) {
        self.integer_halves
    }

    /// Set whether the module computes `half` on the device's 16-bit instructions
    /// (`lower::arith::narrow::half_in_16_bits`): a `half` `/` and `sqrt` are then the device's
    /// 16-bit instructions. Emission sets it from the profile; a builder that never sets it
    /// computes them in `f32`.
    pub fn set_sixteen_bit_half(&mut self, sixteen_bits: bool) {
        self.sixteen_bit_half = sixteen_bits;
    }

    /// Whether the module computes `half` on the device's 16-bit instructions
    /// ([`ModuleBuilder::set_sixteen_bit_half`]), whatever its [`QuantizeForm`]: a driver may fold
    /// the conversion's round trip yet keep its 16-bit instructions' rounding.
    pub fn sixteen_bit_half(&self) -> bool {
        self.sixteen_bit_half
    }

    /// The heap bytes the builder holds, for the byte ledger: every input-scaled container's
    /// capacity, with the blocks' contents counted as they grow. The emitters charge its growth at
    /// their poll points ([`crate::budget::Growth`]). Constant time in the size of the module (one
    /// term per function).
    pub fn footprint(&self) -> usize {
        use crate::budget::{map_bytes, tree_bytes, vec_bytes};
        let functions: usize = self
            .functions
            .iter()
            .map(|f| {
                vec_bytes(&f.params)
                    + vec_bytes(&f.param_tys)
                    + vec_bytes(&f.blocks)
                    + vec_bytes(&f.vars)
            })
            .sum();
        let bytes = self.types.footprint()
            + self.consts.footprint()
            + vec_bytes(&self.const_values)
            + vec_bytes(&self.values)
            + vec_bytes(&self.globals)
            + map_bytes(&self.resources)
            + map_bytes(&self.varyings)
            + map_bytes(&self.builtins)
            + vec_bytes(&self.input_copies)
            + vec_bytes(&self.push)
            + vec_bytes(&self.functions)
            + functions
            + vec_bytes(&self.blocks)
            + self.block_bytes
            + self.split_bytes
            + vec_bytes(&self.vars)
            + vec_bytes(&self.loops)
            + vec_bytes(&self.switches_at_use)
            + vec_bytes(&self.decls)
            + tree_bytes(self.invariant.len(), std::mem::size_of::<GlobalId>())
            + tree_bytes(self.volatile.len(), std::mem::size_of::<GlobalId>())
            + tree_bytes(self.apart.len(), std::mem::size_of::<GlobalId>())
            + tree_bytes(
                self.unwritten_buffers.len() + self.unaliased_buffers.len(),
                std::mem::size_of::<ResourceSlot>(),
            )
            + tree_bytes(
                self.enabling.len(),
                std::mem::size_of::<(GlobalId, crate::spv::Capability)>(),
            )
            + tree_bytes(self.non_uniform.len(), std::mem::size_of::<Value>())
            + map_bytes(&self.bits)
            + map_bytes(&self.lanes)
            + map_bytes(&self.inserts)
            + self.top_clear.capacity() * std::mem::size_of::<Value>()
            + map_bytes(&self.vector_parts)
            + self.vector_part_bytes
            + map_bytes(&self.long_lanes)
            + map_bytes(&self.sums)
            + map_bytes(&self.structs)
            + self.struct_bytes
            + map_bytes(&self.widened16)
            + map_bytes(&self.widened_halves)
            + self.narrowed_floats.capacity() * std::mem::size_of::<Value>()
            + vec_bytes(&self.offers)
            + map_bytes(&self.encodes)
            + self.undefs.capacity() * std::mem::size_of::<Value>();
        #[cfg(test)]
        let bytes = bytes + tree_bytes(self.uniform_vars.len(), std::mem::size_of::<VarId>());
        bytes
    }

    /// Count the capacity a block's instruction or phi storage gained (`before` → `after`
    /// elements of `T`) into [`ModuleBuilder::footprint`].
    pub(super) fn count_block_growth<T>(&mut self, before: usize, after: usize) {
        self.block_bytes = self.block_bytes.saturating_add(
            after
                .saturating_sub(before)
                .saturating_mul(std::mem::size_of::<T>()),
        );
    }

    /// Count a switch split's working tables, `bytes`, into [`ModuleBuilder::footprint`].
    pub(super) fn count_split_tables(&mut self, bytes: usize) {
        self.split_bytes = self.split_bytes.saturating_add(bytes);
    }

    // ---- Types and constants ----

    /// Intern a type after checking its typing and layout rules.
    pub fn ty(&mut self, t: Type) -> BResult<TypeId> {
        let (id, fresh) = self.types.intern(t, &self.consts)?;
        if fresh {
            self.decls.push(Decl::Type(id));
        }
        Ok(id)
    }

    /// The type table.
    pub fn types(&self) -> &Types {
        &self.types
    }

    /// The equal values the lowering offered, for [`crate::spirv::dead::remove_dead_keeping`]
    /// once the module is finalized.
    pub fn offers(&self) -> &[Offer] {
        &self.offers
    }

    /// The constant table.
    pub fn consts(&self) -> &Consts {
        &self.consts
    }

    /// Intern a plain constant after checking it against its type.
    pub fn constant(&mut self, c: Constant) -> BResult<ConstId> {
        let ty = c.ty();
        let (id, fresh) = self.consts.intern(c, &self.types)?;
        if fresh {
            self.record_const(id, ty)?;
        }
        Ok(id)
    }

    /// Intern the unsigned integer of `width` bits.
    pub(crate) fn uint_ty(&mut self, width: u8) -> BResult<TypeId> {
        self.ty(Type::Int {
            width,
            signed: false,
        })
    }

    /// Intern the 32-bit float.
    pub(crate) fn f32_ty(&mut self) -> BResult<TypeId> {
        self.ty(Type::Float { width: 32 })
    }

    /// `elem` itself when `n == 1`, else the vector of `n` of it.
    pub(crate) fn vec_of(&mut self, elem: TypeId, n: u8) -> BResult<TypeId> {
        if n == 1 {
            Ok(elem)
        } else {
            self.ty(Type::Vector { elem, len: n })
        }
    }

    /// Intern the scalar constant of type `ty` with `bits`.
    pub(crate) fn scalar_const(&mut self, ty: TypeId, bits: u64) -> BResult<ConstId> {
        self.constant(Constant::Scalar {
            ty,
            bits: ConstBits(bits),
        })
    }

    /// Intern the unsigned 32-bit constant `v`.
    pub(crate) fn u32_const(&mut self, v: u32) -> BResult<ConstId> {
        let ty = self.uint_ty(32)?;
        self.scalar_const(ty, u64::from(v))
    }

    /// The value of the scalar constant of type `ty` with `bits`.
    pub(crate) fn scalar_value(&mut self, ty: TypeId, bits: u64) -> BResult<Value> {
        let c = self.scalar_const(ty, bits)?;
        self.const_value(c)
    }

    /// The value of the unsigned 32-bit constant `v`.
    pub(crate) fn u32_value(&mut self, v: u32) -> BResult<Value> {
        let c = self.u32_const(v)?;
        self.const_value(c)
    }

    /// Declare the specialization constant `key` of scalar type `ty`.
    pub fn spec(&mut self, key: SpecKey, ty: TypeId, default: ConstBits) -> BResult<ConstId> {
        let (id, fresh) = self.consts.spec(key, ty, default, &self.types)?;
        if fresh {
            self.record_const(id, ty)?;
        }
        Ok(id)
    }

    /// Declare `OpSpecConstantOp` `op` of type `ty` over `operands`: a value fixed at pipeline
    /// creation from specialization constants, such as the threadgroup arena's length. The operands
    /// are checked by [`Consts::spec_op`].
    pub fn spec_op(&mut self, op: SpecOp, ty: TypeId, operands: &[ConstId]) -> BResult<ConstId> {
        let (id, fresh) = self.consts.spec_op(op, ty, operands, &self.types)?;
        if fresh {
            self.record_const(id, ty)?;
        }
        Ok(id)
    }

    /// Declare the module's local size as the constants `x`, `y`, `z` (positive `u32` scalars,
    /// each a plain constant or a specialization constant from [`ModuleBuilder::spec`] and at
    /// least one the latter, as in the flattened `(sn, 1, 1)`): an `OpSpecConstantComposite`
    /// decorated `BuiltIn WorkgroupSize`. An `OpSpecConstantOp` part is
    /// [`ConstRule::WorkgroupSizeOp`](crate::spirv::error::ConstRule::WorkgroupSizeOp). Valid
    /// under Vulkan 1.2 without `maintenance4`, unlike `LocalSizeId`. A `GLCompute` entry declared
    /// after it needs no local-size mode.
    pub fn workgroup_size(&mut self, x: ConstId, y: ConstId, z: ConstId) -> BResult<ConstId> {
        let u32_ = self.ty(Type::Int {
            width: 32,
            signed: false,
        })?;
        let ty = self.ty(Type::Vector { elem: u32_, len: 3 })?;
        let (id, fresh) = self.consts.workgroup_size(ty, [x, y, z], &self.types)?;
        if fresh {
            self.record_const(id, ty)?;
        }
        Ok(id)
    }

    fn record_const(&mut self, id: ConstId, ty: TypeId) -> BResult<()> {
        let v = self.new_value(ty, ValueOrigin::Const(id))?;
        self.const_values.push(v);
        self.decls.push(Decl::Const(id));
        Ok(())
    }

    /// The SSA value of a constant.
    pub fn const_value(&self, c: ConstId) -> BResult<Value> {
        self.const_values
            .get(c.index())
            .copied()
            .ok_or(BuildError::Dangling(Dangling::Const(c)))
    }

    /// The pointer value of a module-scope variable.
    pub fn global_value(&self, g: GlobalId) -> BResult<Value> {
        self.global(g).map(|g| g.value)
    }

    /// A module-scope variable.
    pub fn global(&self, g: GlobalId) -> BResult<&GlobalVar> {
        self.globals
            .get(g.index())
            .ok_or(BuildError::Dangling(Dangling::Global(g)))
    }

    /// The type of a value.
    pub fn value_ty(&self, v: Value) -> BResult<TypeId> {
        self.values
            .get(v.index())
            .map(|d| d.ty)
            .ok_or(BuildError::Dangling(Dangling::Value(v)))
    }

    pub(super) fn new_value(&mut self, ty: TypeId, origin: ValueOrigin) -> BResult<Value> {
        let v = u32::try_from(self.values.len())
            .map(Value::new)
            .map_err(|_| BuildError::IdSpaceExhausted)?;
        self.values.push(ValueDef { ty, origin });
        Ok(v)
    }

    // ---- Module-scope variables ----

    fn add_global(
        &mut self,
        class: StorageClass,
        pointee: TypeId,
        init: Option<ConstId>,
        kind: GlobalKind,
    ) -> BResult<GlobalId> {
        if let Some(c) = init {
            if self.consts.get(c)?.ty != pointee {
                return Err(BuildError::Global(GlobalRule::InitializerType));
            }
        }
        let ptr_ty = self.ty(Type::Pointer { class, pointee })?;
        let id = u32::try_from(self.globals.len())
            .map(GlobalId::new)
            .map_err(|_| BuildError::IdSpaceExhausted)?;
        let value = self.new_value(ptr_ty, ValueOrigin::Global(id))?;
        self.globals.push(GlobalVar {
            class,
            pointee,
            ptr_ty,
            value,
            init,
            kind,
        });
        self.decls.push(Decl::Global(id));
        Ok(id)
    }

    /// Declare the descriptor binding `sym`. `ty` is the variable's data type: a `Block` struct
    /// (or descriptor array of them) for `StorageBuffer`/`Uniform`, an opaque type (or descriptor
    /// array of them) for `UniformConstant`. Link assigns its set and binding.
    pub fn resource(
        &mut self,
        sym: ResourceSlot,
        class: StorageClass,
        ty: TypeId,
    ) -> BResult<GlobalId> {
        if self.resources.contains_key(&sym) {
            return Err(BuildError::Global(GlobalRule::DuplicateResource(sym)));
        }
        let f = *self.types.facts(ty)?;
        let ok = match class {
            StorageClass::StorageBuffer | StorageClass::Uniform => {
                f.block || f.shape == Shape::DescriptorArray { opaque: false }
            }
            StorageClass::UniformConstant => {
                matches!(
                    f.shape,
                    Shape::Opaque | Shape::DescriptorArray { opaque: true }
                )
            }
            other => return Err(BuildError::Global(GlobalRule::ResourceClass(other))),
        };
        // No resource is a combined image sampler: every texture and sampler is an element of a
        // set-1 array. An input attachment is exactly an input attachment binding's
        // (`ResourceKind::InputAttachment`), which framebuffer fetch reads in place.
        let subpass = matches!(
            self.types.get(ty)?,
            Type::Image(ImageType {
                dim: Dim::SubpassData,
                ..
            })
        );
        let ok = ok
            && !matches!(self.types.get(ty)?, Type::SampledImage { .. })
            && subpass == matches!(sym.kind, ResourceKind::InputAttachment(_));
        // An acceleration structure binding is exactly one acceleration structure.
        let accel = matches!(self.types.get(ty)?, Type::AccelerationStructure);
        let ok = ok && accel == matches!(sym.kind, ResourceKind::AccelerationStructure(_));
        if !ok {
            return Err(BuildError::Global(GlobalRule::ResourceType));
        }
        let id = self.add_global(class, ty, None, GlobalKind::Resource(sym))?;
        self.resources.insert(sym, id);
        Ok(id)
    }

    /// Declare a `TileImageEXT` fragment color attachment variable at `Location(color)`.
    pub fn tile_image(&mut self, color: u32, ty: TypeId) -> BResult<GlobalId> {
        self.add_global(
            StorageClass::TileImageEXT,
            ty,
            None,
            GlobalKind::TileImage { color },
        )
    }

    /// Declare a second view of the declared `StorageBuffer` or `Uniform` binding `sym`: a
    /// variable of block type `ty` in the same storage class, bound to the same set and binding as
    /// the first, so both reach the same memory (a typed narrow view of a Metal buffer slot beside
    /// its word view; its `uvec4` view). Vulkan accepts several variables at one binding when each
    /// is compatible with its descriptor type; the serializer decorates every storage view of a
    /// Metal buffer `Aliased`, and link counts the binding once. [`resource`](Self::resource) must
    /// have declared `sym` in `class`.
    pub fn resource_view(
        &mut self,
        sym: ResourceSlot,
        class: StorageClass,
        ty: TypeId,
    ) -> BResult<GlobalId> {
        let first = self
            .resources
            .get(&sym)
            .copied()
            .ok_or(BuildError::Global(GlobalRule::ResourceType))?;
        let views = matches!(class, StorageClass::StorageBuffer | StorageClass::Uniform);
        if !views || self.global(first)?.class != class || !self.types.facts(ty)?.block {
            return Err(BuildError::Global(GlobalRule::ResourceType));
        }
        self.add_global(class, ty, None, GlobalKind::Resource(sym))
    }

    /// Declare a `Private`, `Workgroup`, or `TaskPayloadWorkgroupEXT` variable.
    pub fn plain_global(
        &mut self,
        class: StorageClass,
        ty: TypeId,
        init: Option<ConstId>,
    ) -> BResult<GlobalId> {
        match class {
            StorageClass::Workgroup if self.types.facts(ty)?.shape == Shape::Explicit => {
                // `Workgroup` memory is implicitly laid out: an explicit layout there is
                // `SPV_KHR_workgroup_memory_explicit_layout`, which no module needs.
                Err(BuildError::Type(TypeRule::PointeeForClass(class)))
            }
            StorageClass::Private | StorageClass::Workgroup => {
                self.add_global(class, ty, init, GlobalKind::Plain)
            }
            // An object function's payload: implicitly laid out, never initialized.
            StorageClass::TaskPayloadWorkgroupEXT
                if init.is_none() && self.types.facts(ty)?.shape != Shape::Explicit =>
            {
                self.add_global(class, ty, init, GlobalKind::Plain)
            }
            other => Err(BuildError::Global(GlobalRule::PlainClass(other))),
        }
    }

    /// Add push field `f` of type `ty` at byte `offset` of the push block. `select` fixes the
    /// placement; fields arrive in increasing, non-overlapping offset order, so the member index is
    /// the call order. Fails once the block is sealed by [`ModuleBuilder::push_global`].
    pub fn push_member(&mut self, f: PushField, ty: TypeId, offset: u32) -> BResult<PushMember> {
        if self.push_global.is_some() {
            return Err(BuildError::Global(GlobalRule::PushSealed));
        }
        let facts = *self.types.facts(ty)?;
        if facts.block || facts.runtime_sized || !facts.layoutable {
            return Err(BuildError::Type(TypeRule::PointeeForClass(
                StorageClass::PushConstant,
            )));
        }
        let min = match self.push.last() {
            None => 0,
            Some(prev) => {
                let size = self.types.facts(prev.ty)?.size().unwrap_or(u32::MAX);
                prev.offset.saturating_add(size)
            }
        };
        if offset < min || !offset.is_multiple_of(facts.align(LayoutRule::Scalar)) {
            return Err(BuildError::Global(GlobalRule::PushOrder { offset }));
        }
        let index = u32::try_from(self.push.len()).map_err(|_| BuildError::IdSpaceExhausted)?;
        let m = PushMember {
            field: f,
            index,
            ty,
            offset,
        };
        self.push.push(m);
        Ok(m)
    }

    /// The push-constant block variable. Seals the block: its type is interned now, under the
    /// strictest layout rule the placed offsets satisfy (std430, else scalar).
    pub fn push_global(&mut self) -> BResult<GlobalId> {
        if let Some(g) = self.push_global {
            return Ok(g);
        }
        if self.push.is_empty() {
            return Err(BuildError::Global(GlobalRule::PushEmpty));
        }
        let members: Box<[TypeId]> = self.push.iter().map(|m| m.ty).collect();
        let offsets: Box<[u32]> = self.push.iter().map(|m| m.offset).collect();
        let block = |rule| Type::Struct {
            members: members.clone(),
            layout: Some(StructLayout {
                rule,
                block: true,
                non_writable: false,
                offsets: offsets.clone(),
            }),
        };
        let ty = match self.ty(block(LayoutRule::Std430)) {
            Ok(ty) => ty,
            Err(BuildError::Layout { .. }) => self.ty(block(LayoutRule::Scalar))?,
            Err(e) => return Err(e),
        };
        let g = self.add_global(StorageClass::PushConstant, ty, None, GlobalKind::PushBlock)?;
        self.push_global = Some(g);
        Ok(g)
    }

    /// Declare the user varying `key` in direction `dir`. Link assigns its `Location` (and
    /// `Component` when packed).
    pub fn io(
        &mut self,
        key: VaryingKey,
        dir: IoDir,
        ty: TypeId,
        deco: IoDecor,
    ) -> BResult<GlobalId> {
        if self.varyings.contains_key(&(key.clone(), dir)) {
            return Err(BuildError::Global(GlobalRule::DuplicateVarying(key, dir)));
        }
        if !self.varying_type_ok(ty)? || (deco.index.is_some() && dir == IoDir::Input) {
            return Err(BuildError::Global(GlobalRule::VaryingType));
        }
        let id = self.add_global(
            dir.class(),
            ty,
            None,
            GlobalKind::Io {
                key: key.clone(),
                dir,
                deco,
            },
        )?;
        self.varyings.insert((key, dir), id);
        Ok(id)
    }

    /// Declare a user variable at the fixed `Location` `location` in direction `dir`, decorated
    /// `Patch` when `patch`: an interface between stages the crate synthesizes, which no Metal
    /// varying reaches and link does not number (the tessellation chain). A per-vertex input of a
    /// tessellation control stage is an array whose outer level is the vertex.
    pub fn fixed_io(
        &mut self,
        location: u32,
        dir: IoDir,
        ty: TypeId,
        patch: bool,
    ) -> BResult<GlobalId> {
        let taken = self.globals.iter().any(|g| {
            matches!(g.kind, GlobalKind::FixedIo { location: l, dir: d, .. } if l == location && d == dir)
        });
        if taken {
            return Err(BuildError::Global(GlobalRule::DuplicateLocation(
                location, dir,
            )));
        }
        if !self.varying_type_ok(ty)? {
            return Err(BuildError::Global(GlobalRule::VaryingType));
        }
        self.add_global(
            dir.class(),
            ty,
            None,
            GlobalKind::FixedIo {
                location,
                dir,
                patch,
            },
        )
    }

    /// A varying holds numeric scalars, vectors, matrices, and implicit-layout aggregates of
    /// them: no `bool`, pointer, or opaque value anywhere inside.
    fn varying_type_ok(&self, ty: TypeId) -> BResult<bool> {
        let (mut stack, mut met) = (vec![ty], BTreeSet::new());
        while let Some(t) = stack.pop() {
            if !met.insert(t) {
                continue;
            }
            match self.types.get(t)? {
                Type::Int { .. } | Type::Float { .. } | Type::Matrix { .. } => {}
                Type::Vector { elem, .. } => stack.push(*elem),
                Type::Array {
                    elem, stride: None, ..
                } => stack.push(*elem),
                Type::Struct {
                    members,
                    layout: None,
                } => stack.extend(members.iter().copied()),
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    /// Decorate builtin output `g` `Invariant`: SPIR-V's "expressions computing its value be
    /// computed invariantly with respect to other shaders computing the same expressions". Only
    /// the `Position` output (Metal's `[[invariant]]` position) can be invariant.
    pub fn invariant(&mut self, g: GlobalId) -> BResult<()> {
        use crate::spv::BuiltIn as B;
        match self.global(g)?.kind {
            GlobalKind::BuiltIn {
                builtin: B::Position,
                dir: IoDir::Output,
            } => {
                self.invariant.insert(g);
                Ok(())
            }
            _ => Err(BuildError::Global(GlobalRule::InvariantTarget)),
        }
    }

    /// Decorate user varying `g` `PerPrimitiveEXT`: a mesh entry's primitive output, or a fragment
    /// input that reads one. A mesh entry's primitive builtins need no call: the serializer
    /// decorates them.
    pub fn per_primitive(&mut self, g: GlobalId) -> BResult<()> {
        match self.global(g)?.kind {
            GlobalKind::Io { .. } => {
                self.per_primitive.insert(g);
                Ok(())
            }
            _ => Err(BuildError::Global(GlobalRule::PerPrimitiveTarget)),
        }
    }

    /// State that nothing in the module writes the memory bound at buffer binding `sym`: no other
    /// binding or address reaches it (its Metal argument is unaliased), and no store or atomic of
    /// the module reaches it through its own views. The serializer decorates its storage views
    /// `NonWritable` where its own walk of the module agrees (`spirv::serialize`).
    pub fn unwritten_buffer(&mut self, sym: ResourceSlot) {
        self.unwritten_buffers.insert(sym);
    }

    /// State that no other binding and no address reaches the memory bound at buffer binding `sym`
    /// (its Metal argument is unaliased). The serializer leaves `Aliased` off its storage view where
    /// the module has one of it (`spirv::serialize`).
    pub fn unaliased_buffer(&mut self, sym: ResourceSlot) {
        self.unaliased_buffers.insert(sym);
    }

    /// State that the module reaches no element of storage image array `global` through another of
    /// its arrays too, whatever their formats: the serializer decorates neither `Aliased` for the
    /// other's sake (`spirv::serialize`).
    pub fn apart(&mut self, global: GlobalId) {
        self.apart.insert(global);
    }

    /// Decorate every storage buffer and storage image resource of the module `Coherent`, those
    /// declared later included: under the `GLSL450` memory model each access through them is
    /// made available and visible at device scope, which is what an ordered fragment-interlock
    /// critical section orders its accesses by. The Vulkan memory model bans the decoration
    /// ([`ModuleBuilder::finalize`]); its accesses carry the per-access operands instead.
    pub fn coherent_resources(&mut self) {
        self.coherent = true;
    }

    /// Decorate storage-image resource `g` `Volatile`: under the `GLSL450` memory model every
    /// access to its texels is a volatile access, so a load never returns a value the invocation
    /// stored to that out-of-bounds location and the device's robustness discarded. Vulkan lets
    /// robust image and texel-buffer access return such a value, and names the decoration as what
    /// prevents it. Only a `UniformConstant` resource whose type is a storage image (a storage
    /// texel buffer included), or a descriptor array of them, can be volatile; the Vulkan memory
    /// model bans the decoration ([`ModuleBuilder::finalize`]).
    pub fn volatile(&mut self, g: GlobalId) -> BResult<()> {
        let gv = self.global(g)?;
        let ty = self.types.inside_arrays(gv.pointee)?;
        let storage = gv.class == StorageClass::UniformConstant
            && matches!(gv.kind, GlobalKind::Resource(_))
            && matches!(
                self.types.get(ty)?,
                Type::Image(ImageType {
                    usage: ImageUsage::Storage,
                    ..
                })
            );
        if !storage {
            return Err(BuildError::Global(GlobalRule::VolatileTarget));
        }
        self.volatile.insert(g);
        Ok(())
    }

    /// Declare builtin variable `g` through enabling capability `cap`, one of the alternatives
    /// the registry offers for it (`requirements::builtin_enablers`): requirement derivation then
    /// declares `cap` and its feature in place of the default alternative. Lowering chooses the
    /// alternative the profile enables; choosing a different one for the same variable again is
    /// refused. Where `g` is a builtin input's copy ([`ModuleBuilder::copy_builtin_inputs`]), the
    /// input is declared so.
    pub fn enable_builtin(&mut self, g: GlobalId, cap: crate::spv::Capability) -> BResult<()> {
        let g = (self.input_copies.iter())
            .find(|(_, copy)| *copy == g)
            .map_or(g, |(input, _)| *input);
        let GlobalKind::BuiltIn { builtin, dir } = self.global(g)?.kind else {
            return Err(BuildError::Global(GlobalRule::BuiltInEnabler(None)));
        };
        let offered = requirements::builtin_enablers(builtin, dir)
            .iter()
            .any(|(c, _)| *c == cap);
        if !offered {
            return Err(BuildError::Global(GlobalRule::BuiltInEnabler(Some(
                builtin,
            ))));
        }
        match self.enabling.insert(g, cap) {
            Some(prev) if prev != cap => Err(BuildError::Global(GlobalRule::BuiltInEnabler(Some(
                builtin,
            )))),
            _ => Ok(()),
        }
    }

    /// Declare builtin `b` in direction `dir` with data type `ty`. Declaring the same builtin and
    /// direction again returns the first variable. A mesh entry's outputs are arrays of the
    /// builtin's type, one element per vertex or primitive; a mesh-only builtin
    /// (`CullPrimitiveEXT`, the primitive indices) exists only so. A geometry entry's per-vertex
    /// inputs are arrays of the builtin's type, one element per vertex of its input primitive.
    /// Which model may declare which form is the verifier's. While the builder copies builtin
    /// inputs ([`ModuleBuilder::copy_builtin_inputs`]), an input is the variable's `Private` copy,
    /// one for each variable.
    pub fn builtin(&mut self, b: crate::spv::BuiltIn, dir: IoDir, ty: TypeId) -> BResult<GlobalId> {
        let g = self.builtin_variable(b, dir, ty)?;
        if dir != IoDir::Input || !self.copying_inputs {
            return Ok(g);
        }
        if let Some((_, copy)) = self.input_copies.iter().find(|(input, _)| *input == g) {
            return Ok(*copy);
        }
        let copy = self.plain_global(StorageClass::Private, ty, None)?;
        self.input_copies.push((g, copy));
        Ok(copy)
    }

    /// From now on, declare each builtin input as a `Private` copy of its variable
    /// ([`ModuleBuilder::builtin`]), until [`ModuleBuilder::end_input_copies`]. An entry that calls
    /// the function it wraps reads every builtin input for it: the functions it calls read the
    /// copies, which the entry stores from the variables before it calls them. NVIDIA's driver
    /// (581.57, an RTX 4060 Laptop GPU) gives a `TaskEXT` or `MeshEXT` entry's `WorkgroupId` and
    /// `NumWorkgroups` as zero in a function the entry calls where the entry reads neither
    /// itself, so every mesh threadgroup drew as the grid's first and an object function's
    /// threadgroups launched the first's grid.
    pub fn copy_builtin_inputs(&mut self) {
        self.copying_inputs = true;
    }

    /// End [`ModuleBuilder::copy_builtin_inputs`]: each builtin input declared since, with its
    /// copy, for the entry to store; a builtin input declared from now on is its variable.
    pub fn end_input_copies(&mut self) -> Vec<(GlobalId, GlobalId)> {
        self.copying_inputs = false;
        self.input_copies.clone()
    }

    /// The variable of builtin `b` in direction `dir` with data type `ty` ([`ModuleBuilder::builtin`]).
    fn builtin_variable(
        &mut self,
        b: crate::spv::BuiltIn,
        dir: IoDir,
        ty: TypeId,
    ) -> BResult<GlobalId> {
        let (dirs, shape) =
            builtin_contract(b).ok_or(BuildError::Global(GlobalRule::UnsupportedBuiltIn(b)))?;
        if !dirs.contains(&dir) {
            return Err(BuildError::Global(GlobalRule::BuiltInDirection(b, dir)));
        }
        if let Some(g) = self.builtins.get(&(b, dir)) {
            let g = *g;
            return if self.global(g)?.pointee == ty {
                Ok(g)
            } else {
                Err(BuildError::Global(GlobalRule::BuiltInType(b)))
            };
        }
        let array = mesh_array(b);
        let arrayed = (array == Some(MeshArray::Vertex)
            || (dir == IoDir::Output && array.is_some()))
            && match *self.types.get(ty)? {
                Type::Array {
                    elem, stride: None, ..
                } => self.builtin_shape_ok(shape, elem)?,
                _ => false,
            };
        let mesh_only = array.is_some() && !dirs.contains(&IoDir::Input);
        if !arrayed && (mesh_only || !self.builtin_shape_ok(shape, ty)?) {
            return Err(BuildError::Global(GlobalRule::BuiltInType(b)));
        }
        let id = self.add_global(
            dir.class(),
            ty,
            None,
            GlobalKind::BuiltIn { builtin: b, dir },
        )?;
        self.builtins.insert((b, dir), id);
        Ok(id)
    }

    fn builtin_shape_ok(&self, shape: BuiltInShape, ty: TypeId) -> BResult<bool> {
        let t = self.types.get(ty)?;
        let int32 = |id: TypeId| -> BResult<bool> {
            Ok(matches!(self.types.get(id)?, Type::Int { width: 32, .. }))
        };
        let f32 = |id: TypeId| -> BResult<bool> {
            Ok(matches!(self.types.get(id)?, Type::Float { width: 32 }))
        };
        Ok(match (shape, t) {
            (BuiltInShape::Int32, _) => int32(ty)?,
            (BuiltInShape::F32, _) => f32(ty)?,
            (BuiltInShape::Bool, Type::Bool) => true,
            (BuiltInShape::UVec3, Type::Vector { elem, len: 3 })
            | (BuiltInShape::UVec2, Type::Vector { elem, len: 2 }) => {
                matches!(
                    self.types.get(*elem)?,
                    Type::Int {
                        width: 32,
                        signed: false
                    }
                )
            }
            (BuiltInShape::Vec(n), Type::Vector { elem, len }) => *len == n && f32(*elem)?,
            (
                BuiltInShape::F32Array,
                Type::Array {
                    elem, stride: None, ..
                },
            ) => f32(*elem)?,
            (
                BuiltInShape::Int32Array,
                Type::Array {
                    elem, stride: None, ..
                },
            ) => int32(*elem)?,
            _ => false,
        })
    }

    // ---- Functions and the entry point ----

    /// Start a function returning `ret`. Its entry block is open.
    pub fn function(&mut self, ret: TypeId) -> BResult<FunctionBuilder<'_>> {
        self.start_function(ret, false)
    }

    /// Start a kept routine returning `ret`: a function the lowering defines once and calls from
    /// every site that needs it, declared `DontInline` (`OpFunction`'s function control) on every
    /// serialization (`crate::spirv::serialize::serialize`), the standard SPIR-V statement that its
    /// calls stay calls. A linear filter emulation's sum (a texel routine) and one combined
    /// binding's sample emulation (a sampling routine) are kept routines. A driver that honours the
    /// control (NVIDIA's) compiles it once where it would otherwise compile it again inside every
    /// sample that calls it, which made a fragment of a few hundred emulated samples take tens of
    /// seconds to create on an RTX 3090; one that inlines every function (Mesa's) ignores it. Its
    /// entry block is open.
    pub fn kept_routine(&mut self, ret: TypeId) -> BResult<FunctionBuilder<'_>> {
        self.start_function(ret, true)
    }

    fn start_function(&mut self, ret: TypeId, kept: bool) -> BResult<FunctionBuilder<'_>> {
        match self.types.facts(ret)?.shape {
            Shape::Plain | Shape::Implicit => {}
            Shape::NotData if matches!(self.types.get(ret)?, Type::Void) => {}
            _ => return Err(BuildError::Type(TypeRule::FunctionSignature)),
        }
        let func = u32::try_from(self.functions.len())
            .map(FuncId::new)
            .map_err(|_| BuildError::IdSpaceExhausted)?;
        let entry = self.new_block(func)?;
        self.functions.push(FunctionDraft {
            ret,
            params: Vec::new(),
            param_tys: Vec::new(),
            blocks: vec![entry],
            vars: Vec::new(),
            fn_ty: None,
            kept,
        });
        Ok(FunctionBuilder::new(self, func, entry))
    }

    pub(super) fn new_block(&mut self, func: FuncId) -> BResult<BlockId> {
        let id = u32::try_from(self.blocks.len())
            .map(BlockId::new)
            .map_err(|_| BuildError::IdSpaceExhausted)?;
        self.blocks.push(BlockDraft {
            func,
            phis: Vec::new(),
            insts: Vec::new(),
            merge: None,
            term: None,
        });
        Ok(id)
    }

    pub(super) fn draft(&self, f: FuncId) -> BResult<&FunctionDraft> {
        self.functions
            .get(f.index())
            .ok_or(BuildError::Dangling(Dangling::Func(f)))
    }

    /// Record the subgroup requirement the plan chose for the entry: its pinned size and full
    /// subgroups are stated outside the SPIR-V, so `finalize` adds what they need of the device to
    /// the derived requirements (`requirements::recorded`).
    pub fn subgroup(&mut self, requirement: SubgroupRequirement) {
        self.subgroup = Some(requirement);
    }

    /// Declare the module's entry point: finished function `f`, which takes no parameters and
    /// returns void. Fragment entries get `OriginUpperLeft` when `modes` lacks it.
    pub fn entry(&mut self, model: ExecModel, f: FuncId, mut modes: Vec<ExecMode>) -> BResult<()> {
        if self.entry.is_some() {
            return Err(BuildError::Entry(EntryRule::Duplicate));
        }
        let d = self.draft(f)?;
        if d.fn_ty.is_none() {
            return Err(BuildError::Control(ControlRule::UnfinishedFunction(f)));
        }
        if !d.params.is_empty() || !matches!(self.types.get(d.ret)?, Type::Void) {
            return Err(BuildError::Entry(EntryRule::Signature));
        }
        if model == ExecModel::Fragment && !modes.contains(&ExecMode::OriginUpperLeft) {
            modes.insert(0, ExecMode::OriginUpperLeft);
        }
        self.check_modes(model, &modes)?;
        self.entry = Some(EntryPoint {
            model,
            func: f,
            modes,
        });
        Ok(())
    }

    fn check_modes(&self, model: ExecModel, modes: &[ExecMode]) -> BResult<()> {
        let err = |r| Err(BuildError::Entry(r));
        let mut groups = BTreeSet::new();
        let mut has_local_size = false;
        let mesh = model == ExecModel::MeshEXT;
        for m in modes {
            let (group, width, models) = mode_contract(*m);
            if !models.contains(&model) {
                return err(EntryRule::ModeForModel);
            }
            if let Some(w) = width {
                if !matches!(w, 16 | 32 | 64) {
                    return err(EntryRule::FloatWidth);
                }
            }
            if !groups.insert((group, width)) {
                return err(EntryRule::ConflictingModes);
            }
            match m {
                ExecMode::LocalSize { x, y, z } => {
                    has_local_size = true;
                    if *x == 0 || *y == 0 || *z == 0 {
                        return err(EntryRule::LocalSize);
                    }
                }
                ExecMode::OutputVertices { n }
                    if model == ExecModel::TessellationControl && (*n == 0 || *n > 32) =>
                {
                    return err(EntryRule::TessellationModes);
                }
                ExecMode::OutputVertices { n: 0 } | ExecMode::OutputPrimitives { n: 0 } => {
                    return err(EntryRule::MeshModes);
                }
                _ => {}
            }
        }
        // The crate declares the domain in both tessellation stages and the output patch size in
        // the control stage, so each module is complete on its own.
        let domain = modes
            .iter()
            .any(|m| matches!(m, ExecMode::Triangles | ExecMode::Quads));
        let patch_size = modes
            .iter()
            .any(|m| matches!(m, ExecMode::OutputVertices { .. }));
        let tessellation_ok = match model {
            ExecModel::TessellationEvaluation => domain,
            ExecModel::TessellationControl => domain && patch_size,
            _ => true,
        };
        if !tessellation_ok {
            return err(EntryRule::TessellationModes);
        }
        // A mesh entry states the most vertices and primitives it writes and their kind.
        let mesh_ok = !mesh
            || (patch_size
                && modes
                    .iter()
                    .any(|m| matches!(m, ExecMode::OutputPrimitives { .. }))
                && modes.iter().any(|m| {
                    matches!(
                        m,
                        ExecMode::OutputPoints | ExecMode::OutputLines | ExecMode::OutputTriangles
                    )
                }));
        if !mesh_ok {
            return err(EntryRule::MeshModes);
        }
        let has_local_size = has_local_size || self.consts.workgroup_size_const().is_some();
        let workgroups = matches!(
            model,
            ExecModel::GLCompute | ExecModel::TaskEXT | ExecModel::MeshEXT
        );
        if workgroups && !has_local_size {
            return err(EntryRule::MissingLocalSize);
        }
        Ok(())
    }

    /// Finish the module. Every function must be finished and the entry point declared; an unsealed
    /// push block is sealed. Loop barrier facts, the entry interface, and the device requirements
    /// are derived here.
    pub fn finalize(mut self) -> BResult<TypedModule> {
        if !self.push.is_empty() {
            self.push_global()?;
        }
        let entry = self.entry.ok_or(BuildError::Entry(EntryRule::Missing))?;
        let (values, types) = (&self.values, &self.types);
        super::ops::check_entry_model(&self.blocks, &entry, |v| {
            let ty = values
                .get(v.index())
                .map(|d| d.ty)
                .ok_or(BuildError::Dangling(Dangling::Value(v)))?;
            Ok(matches!(
                types.get(ty)?,
                Type::Image(ImageType {
                    dim: Dim::SubpassData,
                    ..
                })
            ))
        })?;
        let mut functions = Vec::with_capacity(self.functions.len());
        for (i, d) in self.functions.into_iter().enumerate() {
            let fn_ty = d
                .fn_ty
                .ok_or(BuildError::Control(ControlRule::UnfinishedFunction(
                    FuncId::new(i as u32),
                )))?;
            functions.push(Function {
                ret: d.ret,
                fn_ty,
                params: d.params,
                blocks: d.blocks,
                vars: d.vars,
                kept: d.kept,
            });
        }
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for (i, b) in self.blocks.into_iter().enumerate() {
            // `finish` terminates every block of a finished function, so this only fires for a
            // block of an unfinished one, which the loop above already refused.
            let term = b
                .term
                .ok_or(BuildError::Control(ControlRule::UnterminatedBlock(
                    BlockId::new(i as u32),
                )))?;
            blocks.push(Block {
                func: b.func,
                phis: b.phis,
                insts: b.insts,
                merge: b.merge,
                term,
            });
        }
        let loops = self.loops;
        let view = requirements::ModuleView {
            types: &self.types,
            consts: &self.consts,
            values: &self.values,
            globals: &self.globals,
            functions: &functions,
            blocks: &blocks,
            entry: &entry,
            enabling: &self.enabling,
            per_primitive: &self.per_primitive,
        };
        let interface = requirements::interface(&view)?;
        let subgroup = self.subgroup.unwrap_or(SubgroupRequirement::NONE);
        let requirements = requirements::recorded(&view, &subgroup)?;
        // The Vulkan memory model bans the `Volatile` and `Coherent` decorations (its accesses
        // carry the `VolatileTexel`, `NonPrivate*`, and `Make*` operands instead).
        let vulkan = requirements::uses_vulkan_memory_model(&requirements);
        if !self.volatile.is_empty() && vulkan {
            return Err(BuildError::Global(GlobalRule::VolatileTarget));
        }
        if self.coherent && vulkan {
            return Err(BuildError::Global(GlobalRule::CoherentTarget));
        }
        let coherent = if self.coherent {
            shared_resources(&self.types, &self.globals)?
        } else {
            BTreeSet::new()
        };
        Ok(TypedModule {
            types: self.types,
            consts: self.consts,
            const_values: self.const_values,
            values: self.values,
            globals: self.globals,
            push: self.push,
            functions,
            blocks,
            vars: self.vars,
            loops,
            switches_at_use: self.switches_at_use,
            entry,
            decls: self.decls,
            interface,
            requirements,
            subgroup,
            invariant: self.invariant,
            per_primitive: self.per_primitive,
            coherent,
            volatile: self.volatile,
            unwritten_buffers: self.unwritten_buffers,
            unaliased_buffers: self.unaliased_buffers,
            apart: self.apart,
            enabling: self.enabling,
            non_uniform: self.non_uniform,
            #[cfg(test)]
            uniform_vars: self.uniform_vars,
        })
    }
}

/// The value shape a builtin variable must have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuiltInShape {
    /// A 32-bit integer of either signedness.
    Int32,
    F32,
    Bool,
    /// `uvec3`.
    UVec3,
    /// `uvec2`.
    UVec2,
    /// A `f32` vector of this length.
    Vec(u8),
    /// An array of `f32`.
    F32Array,
    /// An array of 32-bit integers.
    Int32Array,
}

/// The directions and shape of each builtin the translator declares. Stage legality is the
/// verifier's.
fn builtin_contract(b: crate::spv::BuiltIn) -> Option<(&'static [IoDir], BuiltInShape)> {
    use crate::spv::BuiltIn as B;
    const IN: &[IoDir] = &[IoDir::Input];
    const OUT: &[IoDir] = &[IoDir::Output];
    const BOTH: &[IoDir] = &[IoDir::Input, IoDir::Output];
    Some(match b {
        B::GlobalInvocationId | B::LocalInvocationId | B::WorkgroupId | B::NumWorkgroups => {
            (IN, BuiltInShape::UVec3)
        }
        B::LocalInvocationIndex
        | B::SubgroupSize
        | B::SubgroupLocalInvocationId
        | B::NumSubgroups
        | B::SubgroupId
        | B::VertexIndex
        | B::InstanceIndex
        | B::BaseVertex
        | B::BaseInstance
        | B::DrawIndex
        | B::SampleId
        | B::ViewIndex => (IN, BuiltInShape::Int32),
        // A fragment's input, or a mesh entry's per-primitive output.
        B::PrimitiveId => (BOTH, BuiltInShape::Int32),
        B::FragCoord => (IN, BuiltInShape::Vec(4)),
        // Tessellation.
        B::TessCoord => (IN, BuiltInShape::Vec(3)),
        B::InvocationId | B::PatchVertices => (IN, BuiltInShape::Int32),
        B::TessLevelOuter | B::TessLevelInner => (OUT, BuiltInShape::F32Array),
        B::PointCoord | B::SamplePosition => (IN, BuiltInShape::Vec(2)),
        B::FrontFacing | B::HelperInvocation => (IN, BuiltInShape::Bool),
        // A geometry entry's per-vertex inputs, as well as outputs.
        B::Position => (BOTH, BuiltInShape::Vec(4)),
        B::PointSize => (BOTH, BuiltInShape::F32),
        B::FragDepth => (OUT, BuiltInShape::F32),
        B::FragStencilRefEXT => (OUT, BuiltInShape::Int32),
        B::Layer | B::ViewportIndex => (BOTH, BuiltInShape::Int32),
        B::ClipDistance | B::CullDistance => (BOTH, BuiltInShape::F32Array),
        B::SampleMask => (BOTH, BuiltInShape::Int32Array),
        B::BaryCoordKHR | B::BaryCoordNoPerspKHR => (IN, BuiltInShape::Vec(3)),
        // A mesh entry's, arrayed per primitive.
        B::PrimitivePointIndicesEXT => (OUT, BuiltInShape::Int32),
        B::PrimitiveLineIndicesEXT => (OUT, BuiltInShape::UVec2),
        B::PrimitiveTriangleIndicesEXT => (OUT, BuiltInShape::UVec3),
        B::CullPrimitiveEXT => (OUT, BuiltInShape::Bool),
        _ => return None,
    })
}

/// What a mesh entry's builtin output is an array of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeshArray {
    /// One element per vertex. A geometry entry's input of the builtin is arrayed so too
    /// (Vulkan's `gl_in`).
    Vertex,
    /// One element per primitive, and so decorated `PerPrimitiveEXT`
    /// (VUID-PrimitiveId-PrimitiveId-07040, VUID-Layer-Layer-07039,
    /// VUID-ViewportIndex-ViewportIndex-07060, VUID-CullPrimitiveEXT-CullPrimitiveEXT-07038).
    Primitive,
    /// The vertices of each primitive, which take no such decoration.
    Indices,
}

/// What a mesh entry's builtin output `b` is an array of; `None` for a builtin it does not write.
pub(crate) fn mesh_array(b: crate::spv::BuiltIn) -> Option<MeshArray> {
    use crate::spv::BuiltIn as B;
    match b {
        B::Position | B::PointSize | B::ClipDistance | B::CullDistance => Some(MeshArray::Vertex),
        B::PrimitiveId | B::Layer | B::ViewportIndex | B::CullPrimitiveEXT => {
            Some(MeshArray::Primitive)
        }
        B::PrimitivePointIndicesEXT
        | B::PrimitiveLineIndicesEXT
        | B::PrimitiveTriangleIndicesEXT => Some(MeshArray::Indices),
        _ => None,
    }
}

/// For an execution mode: its exclusivity group, its float width (if any), and the models that
/// allow it. Two modes with the same (group, width) conflict.
fn mode_contract(m: ExecMode) -> (u8, Option<u8>, &'static [ExecModel]) {
    const FRAG: &[ExecModel] = &[ExecModel::Fragment];
    // The models that run in workgroups of a local size.
    const WORKGROUPS: &[ExecModel] =
        &[ExecModel::GLCompute, ExecModel::TaskEXT, ExecModel::MeshEXT];
    const MESH: &[ExecModel] = &[ExecModel::MeshEXT];
    const ALL: &[ExecModel] = &[
        ExecModel::Vertex,
        ExecModel::Fragment,
        ExecModel::GLCompute,
        ExecModel::TessellationEvaluation,
        ExecModel::TessellationControl,
        ExecModel::TaskEXT,
        ExecModel::MeshEXT,
    ];
    // Vulkan lets either tessellation stage declare the domain, spacing, and vertex order; the
    // output patch size is the control stage's.
    const TESS: &[ExecModel] = &[
        ExecModel::TessellationEvaluation,
        ExecModel::TessellationControl,
    ];
    // The output patch size, or a mesh entry's most vertices.
    const OUTPUT_VERTICES: &[ExecModel] = &[ExecModel::TessellationControl, ExecModel::MeshEXT];
    match m {
        ExecMode::OriginUpperLeft => (0, None, FRAG),
        ExecMode::EarlyFragmentTests => (1, None, FRAG),
        ExecMode::DepthReplacing => (2, None, FRAG),
        ExecMode::DepthGreater | ExecMode::DepthLess => (3, None, FRAG),
        ExecMode::StencilRefReplacing => (4, None, FRAG),
        ExecMode::PixelInterlockOrdered => (5, None, FRAG),
        ExecMode::LocalSize { .. } => (6, None, WORKGROUPS),
        ExecMode::SignedZeroInfNanPreserve { width } => (9, Some(width), ALL),
        ExecMode::DenormPreserve { width } => (8, Some(width), ALL),
        ExecMode::RoundingModeRte { width } => (10, Some(width), ALL),
        ExecMode::SubgroupUniformControlFlow => (11, None, ALL),
        ExecMode::MaximallyReconverges => (12, None, ALL),
        ExecMode::Triangles | ExecMode::Quads => (13, None, TESS),
        ExecMode::SpacingEqual
        | ExecMode::SpacingFractionalEven
        | ExecMode::SpacingFractionalOdd => (14, None, TESS),
        ExecMode::VertexOrderCw | ExecMode::VertexOrderCcw => (15, None, TESS),
        ExecMode::OutputVertices { .. } => (16, None, OUTPUT_VERTICES),
        ExecMode::OutputPrimitives { .. } => (17, None, MESH),
        ExecMode::OutputPoints | ExecMode::OutputLines | ExecMode::OutputTriangles => {
            (18, None, MESH)
        }
        ExecMode::RequireFullQuads => (19, None, FRAG),
        ExecMode::PostDepthCoverage => (20, None, FRAG),
    }
}

/// The resources other invocations may write: every `StorageBuffer` resource, and every
/// `UniformConstant` resource whose type is a storage image (a storage texel buffer
/// included) or a descriptor array of them.
fn shared_resources(types: &Types, globals: &[GlobalVar]) -> BResult<BTreeSet<GlobalId>> {
    let mut out = BTreeSet::new();
    for (i, gv) in globals.iter().enumerate() {
        if !matches!(gv.kind, GlobalKind::Resource(_)) {
            continue;
        }
        let shared = match gv.class {
            StorageClass::StorageBuffer => true,
            StorageClass::UniformConstant => {
                matches!(
                    types.get(types.inside_arrays(gv.pointee)?)?,
                    Type::Image(ImageType {
                        usage: ImageUsage::Storage,
                        dim,
                        ..
                    }) if *dim != Dim::SubpassData
                )
            }
            _ => false,
        };
        if shared {
            let id = u32::try_from(i).map_err(|_| BuildError::IdSpaceExhausted)?;
            out.insert(GlobalId::new(id));
        }
    }
    Ok(out)
}
