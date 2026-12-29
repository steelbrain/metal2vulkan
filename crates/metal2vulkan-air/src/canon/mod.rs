//! Canonicalization: entry selection, linking, function-constant baking, SCCP, inlining, unrolling.
//!
//! [`specialize_linked`] turns a decoded module, its ABI, a [`SpecRequest`], and the pipeline's
//! linked functions into one [`Entry`] ([`specialize`] links none): a
//! module with exactly one defined function, constants baked, pointer casts erased, conditional
//! constants propagated, and everything the entry does not reach pruned. Each step maps valid IR
//! to valid IR and the result is verified again. In order:
//!
//! 1. **Entry selection** by name among the ABI's entry points.
//! 2. **Linking**: each visible-function reference stub whose name one of the pipeline's linked
//!    functions has is resolved. That function is imported with everything it reaches (its own
//!    references resolved in turn) and the stub's calls are redirected to it, so inlining takes it
//!    like any other callee ([`LinkedModule`]). An entry that takes a visible-function table also
//!    imports every function a table can hold.
//! 3. **Function-constant binding**: supplied values become their globals' initializers; unsupplied
//!    constants stay undefined.
//! 4. **Static-initializer evaluation**: the `air.static_init` functions run over constants and
//!    their stores become constant initializers; a global computed from an unsupplied constant is
//!    as undefined as the constant. An entry that reads a global they compute by arithmetic no
//!    constant is folded for (a maths function) is `Unsupported{StaticInitializer}`, as Metal makes
//!    no pipeline of it, and no other entry is.
//! 5. **Pointer erasure**: casts between identical erased pointer types disappear, so typed- and
//!    opaque-pointer bitcode of one program canonicalize identically. Each function the
//!    entry reaches is erased in place before inlining, so the inlined body is built erased. Before
//!    it, each call passing a thread-memory argument `byval` makes the callee's copy (an `alloca`
//!    and an `llvm.memcpy`) and passes it plainly (`byval`), and SCCP over each function the entry
//!    reaches cuts the blocks the bound constants decide never run (`live`), so inlining copies
//!    only what is left.
//! 6. **Inlining**: every direct call to a defined function is inlined into the entry, after a
//!    memoized size pre-pass checked against `Limit::InlinedInstructions`; a call cycle is
//!    `Unsupported{Recursion}`. Between the pre-pass and building the inlined body, a value use of
//!    an unsupplied constant that the entry's own entry block makes certain is refused as SCCP
//!    would refuse it. **Devirtualization** then reads each member of a struct value that holds a
//!    pointer as the value inserted into it (`members`) and, where the program keeps functions'
//!    pointers in its thread memory, that as values, makes the inlined body's calls through
//!    constant function addresses direct, reads visible-function tables as buffers of words and the
//!    function pointers a program-scope constant holds as the words its addresses become
//!    (`function_words`), and makes each call through one a switch over the functions it may call;
//!    the direct calls this makes are inlined in turn, round after round, until none is made.
//! 7. **SCCP** over the inlined entry, including `air.is_function_constant_defined`, loads of
//!    bound constants, loads of the integer and pointer fields of a constant global whose value is
//!    its initializer (`const_loads`), the integer `llvm.*`
//!    operations on constants, and the
//!    float operations a constant operand decides whatever the others hold (a NaN operand, and a
//!    product by a zero under `nnan` and `nsz`); unreachable blocks are deleted.
//!    **Thread-memory forwarding** then reads each load of a stack allocation whose address does
//!    not escape as the value of the one store that wrote its bytes, where that store dominates
//!    it (a load of an aggregate that holds a pointer excepted), and removes an allocation no read
//!    is left of, with its stores: a lambda's closure of captured addresses, and a struct passed
//!    to a function by pointer, leave the captured objects' own addresses, and a pointer's bits
//!    read back and turned back into its pointer are the pointer (`forward`). A copy into such an
//!    allocation is first made of the fields its loads read (`copies`). A scalar or vector
//!    field several stores write is then read as the value of the store the run passed last, a PHI
//!    where ways with different stores meet (`promote`), and where such PHIs choose among structs of one
//!    constant buffer, one PHI chooses the struct's offset and its members are loaded once
//!    (`choices`). A called function's own memory is read so before its calls copy it. All run over the
//!    body SCCP specialized, and SCCP runs again where it changed one. **Constant tables**: then a
//!    pointer loaded from a constant table at an index only the run knows is the `select` chain over
//!    the table's elements, and SCCP runs again where one was (`const_tables`). A texture or sampler
//!    read through a choice of addresses in two objects is a choice of the handles read there
//!    (`handle_choices`), and at the end one copied as the integer of its bits is the handle itself
//!    (`handle_words`). **Generic
//!    pointers**: then each pointer of MSL 4.1's generic address space becomes a pointer of the
//!    one space every pointer it may hold comes from, or, where the run picks among spaces, a
//!    pointer of each and which it is; its space queries are answered, and SCCP runs again where
//!    one was. A generic pointer of a space no cast in the entry names, or of two where it is more
//!    than read, written, compared and queried, is `Unsupported{GenericPointer(..)}` (`generic`). A call whose immediates were not constants where it was
//!    decoded (`Callee::Unbound`: an internal function's parameter passed on to the intrinsic) is
//!    bound where they now are, each inlined copy with its own call site's constants. A value use of an unsupplied
//!    constant that survives is `Error::NeedsInput(FunctionConstant)`. **Unrolling**: a loop whose
//!    trip count SCCP made constant, and whose counter decides a texel offset of its body, is
//!    unrolled where it runs at most 25 times with the loops nested in it, and kept, so the
//!    offset is a constant; then one whose counter decides a branch of its body is unrolled
//!    within fixed ceilings, and SCCP runs again over the copies; that result is kept where it is
//!    no larger than the loops it replaces (`unroll`). **Private reach**: then each private array
//!    of nested arrays whose every index the constants bound (constants, and the counters of loops
//!    whose trip count they decide), and whose address reaches only element accesses, is allocated
//!    as far as those indices reach; one index with no bound keeps its declared type (`reach`).
//!    Before SCCP, each OpenCL C vector data load or store becomes its element accesses
//!    (`vector_data`), each work-group copy its threads' accesses (`group_copy`), each `shuffle` its
//!    element reads (`shuffle`), and each maths function that MSL has not its arithmetic
//!    (`opencl_math`), and in OpenCL mode each operation of
//!    a 1D image becomes the 2D texture's that Apple's OpenCL binds for it (`opencl_1d`). After
//!    the last SCCP, in OpenCL mode, each `air.wg.barrier`'s flags, bound to its call site's
//!    constants where the barrier is out of line, are read as OpenCL C's `cl_mem_fence_flags`
//!    ([`opencl`]).
//! 8. **Post-check**: no unknown or unbound intrinsic, indirect call, or call to an undefined
//!    non-intrinsic function survives, and no reachable branch tests `undef`. A table call's refused candidate,
//!    a table call no linked function answers, and a function pointer used as a value are refused
//!    here, as stubs are. Indirect calls, calls to functions of a dynamic library and intrinsics of
//!    a known family that do not decode are refused as their typed features, naming the callee; a
//!    call through a function's constant address at another type is classified by that function. A
//!    call to a visible-function reference linking did not resolve is `NeedsInput(LinkedFunction)`,
//!    or the reason the linked function of its name cannot resolve it. The one call to a
//!    declaration that stays is a post-tessellation entry's control-point fetch
//!    (`air.patch_control_point_function`, whose body Metal synthesizes from the vertex descriptor)
//!    with the entry's control-point input as its pointer operand; `lower::tessellation` lowers it.
//! 9. **Arm speculation**: a branch whose short arms Metal's backend runs in every lane of the
//!    branch's block, and whose arms hold a group operation that answers differently there, becomes
//!    a jump into its arms with a `select` for each value they join with (`speculate`). Where
//!    functions call one another, or one is not optimized, Metal decides each apart, and so is it
//!    done before step 6 joins them (`arms`). **Rasterization-rate maps**: each
//!    `air.map_*_coordinates` call, `float2` or `uint2`, becomes Apple's GPU decoder of Metal's
//!    parameter data (`rate_map_data`) in plain AIR: word loads through the call's map pointer and
//!    Apple's arithmetic. **AIR 2.7 simdgroup-matrix block loads and stores** take their AIR 2.8
//!    form, their extent, stride and origin built from the elements per row, the origin and the
//!    constant transpose flag (`legacy_matrix`). **Aggregate accesses**: a load or store of a whole
//!    array or struct in buffer, threadgroup or stack memory becomes its scalar and vector members'
//!    accesses, joined by `insertvalue` or split by `extractvalue` (`aggregates`). **Constant
//!    references**: in a kernel, each plain load of a scalar or vector from a `constant T&`
//!    parameter's object, at an offset fixed at translation time, is made in the entry block where
//!    nothing on any path before it may write device memory and no other root shares the
//!    parameter's pointer, marked speculative, as a speculated arm's load is (`const_hoist`).
//!    **Addresses in constant expressions**: an operand worked out from the integer of a
//!    program-scope object's address becomes the instructions it stands for, a buffer pointer made
//!    of a number an instruction of the entry block, and a comparison of two objects' addresses its
//!    answer, with what is chosen by it (`addresses`). **Unions of pointers**: a slot of thread
//!    memory that holds pointers into different memories, and a pointer of thread or threadgroup
//!    memory that may be another's, is the 64-bit integer until it is used (`pointer_unions`).
//!    **Interpolants chosen at run time**: in a fragment function, an interpolation function whose
//!    interpolant is a `select` or a PHI of the entry's, or loaded from thread memory that holds
//!    them, reads each it may be, and a `select` over which it is takes the answer
//!    (`interpolant_choice`). **Read samplers**: a PHI or `select` whose every side is
//!    `air.get_read_sampler`'s answer is that answer (`read_sampler`). **Program-scope bindings**:
//!    each load of the pointer or handle the global of a bound buffer, texture, sampler or
//!    threadgroup memory holds becomes a read of the entry's parameter of that argument, its own or
//!    one appended (`global_binding`). **Global built-in variables**: each `air.get_*` read of a
//!    program-scope built-in becomes a read of a built-in parameter appended to the entry
//!    (`global_builtin`); in OpenCL mode, first, the entry takes the three hidden buffers, each
//!    OpenCL C work-item read becomes a read of its built-in or of the first buffer, and each image
//!    format query a read of the third ([`opencl`]).
//! 10. **ABI resolution and pruning**: predicate-gated parameters and outputs that are off
//!     disappear from the entry point, a read of an absent argument takes its absent value (the
//!     null reference of a resource argument) or is refused, global-valued ABI integers become
//!     constants, what nothing observes is deleted (a value no side effect, branch, or output
//!     depends on, a write into a stack allocation no load reaches), and the module keeps only what
//!     the entry reaches, renumbered.
//!
//! Inlining runs before SCCP: SCCP over the one inlined body sees each call's constant arguments,
//! which per-function SCCP could not, and deletes the callees' dead paths with the caller's.

mod adapt;
mod addresses;
mod aggregates;
mod arms;
mod async_copy;
mod block_read;
mod byval;
mod choices;
mod const_hoist;
mod const_loads;
mod const_tables;
mod copies;
mod devirt;
#[cfg(test)]
mod devirt_tests;
pub mod discard_sink;
#[cfg(test)]
mod discard_sink_tests;
mod draft;
#[cfg(test)]
mod dynamic_tests;
mod ends;
mod erase;
mod fc;
mod fold;
mod folded_remainders;
mod forward;
mod function_memory;
pub mod function_table;
mod function_words;
mod generic;
mod global_binding;
mod global_builtin;
mod group_copy;
mod handle_choices;
mod handle_fields;
mod handle_loads;
mod handle_words;
mod inline;
mod interface;
mod interpolant_choice;
mod legacy_matrix;
mod link;
#[cfg(test)]
mod link_tests;
mod live;
mod matmul2d;
mod members;
mod merge;
pub mod opencl;
mod opencl_1d;
mod opencl_math;
mod out;
mod packed_numbers;
mod pieces;
mod pointer_unions;
mod pointer_words;
mod promote;
mod prune;
mod rate_map;
pub mod rate_map_data;
mod reach;
mod read_sampler;
mod reads;
mod recursion;
mod renumber;
mod rewrite;
mod routine;
mod sccp;
mod share;
mod shared_pointers;
mod shuffle;
mod speculate;
#[cfg(test)]
mod speculate_tests;
mod static_init;
mod stored;
mod table_copy;
#[cfg(test)]
mod tests;
mod unroll;
mod vector_data;
mod wide_integers;
mod wide_switch;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::abi::{AbiHandle, AbiInt, Access, AirAbi, BufferArg, CompileOptions, EntryPoint};
use crate::abi::{LanguageVersion, ParamBinding, ParamRole, PatchInput, SamplerState, Stage};
use crate::abi::{StaticSampler, StructInfo};
use crate::budget::Meter;
use crate::error::{CanonError, DiagName, InputError, InputErrorKind, IntrinsicError, Location};
use crate::error::{Error, Feature, MissingInput, RequestError, Unsupported};
use crate::graph::{Cfg, DomTree};
use crate::intrinsics::{self, AirIntrinsic};
use crate::ir::{AddrSpace, BlockId, Body, Callee, DataLayout, FuncId, GlobalId, Idx};
use crate::ir::{CastOp, InstKind, Module, TypeLayouts};
use crate::ir::{Const, ConstTable, ModuleParts, Type, TypeId, TypeTable, Value};
use crate::metal::DataType;

pub use global_binding::program_scope;
pub use link::{imports_dynamically, DynamicLinks, DynamicModule};
use link::{Item, Stub, Stubs};
pub use link::{LinkedModule, LinkedName};
pub use reads::{constants_read, ConstantRead};
use rewrite::{entry_params, hold, invariant, scoped};

/// One function-constant value: its Metal data type and its packed little-endian bytes (a
/// `float3` is 12 bytes), as `MTLFunctionConstantValues` takes them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConstValue {
    /// The value's Metal data type, which must be the declared constant's.
    pub ty: DataType,
    /// The value's packed little-endian bytes.
    pub bytes: Box<[u8]>,
}

/// What to specialize: an entry point by name and the function-constant values supplied for it
/// (by index). A declared constant without a value is undefined.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpecRequest {
    /// The entry point's function name.
    pub entry: String,
    /// The supplied function-constant values, by each constant's index
    /// (`[[function_constant(n)]]`).
    pub constants: BTreeMap<u32, ConstValue>,
    /// The pipeline's `maxCallStackDepth`: it sizes the explicit call stack of a recursion through
    /// visible functions. 0 is taken as 1, Metal's default.
    pub call_stack_depth: u32,
    /// The entry is a kernel of a compute pipeline of OpenCL mode (`openCLModeEnabled`, Apple
    /// SPI): it takes three hidden buffers before its own, each of its buffer-indexed arguments
    /// sits 3 past its index, and OpenCL C's work-item functions read the dispatch's values
    /// ([`opencl`]). Any other entry than a kernel specializes as without it.
    pub open_cl_mode: bool,
}

/// The constexpr samplers of one linked function that a pipeline state numbers
/// ([`Entry::linked_sampler_groups`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedSamplerGroup {
    /// How many of [`Entry::static_samplers`]' last entries are this group's, in order (those of
    /// its samplers the entry reaches; none for a function linking did not import).
    pub kept: usize,
    /// The sampler states the pipeline state numbers for the function, in its module's order
    /// (`!air.sampler_states`, the order of their first use).
    pub states: Vec<SamplerState>,
    /// A dynamic library symbol's, whose numbering is not measured.
    pub library: bool,
}

/// One specialized entry point.
#[derive(Clone, Debug)]
pub struct Entry {
    /// Exactly one defined function (`func`), the declarations it calls, and the globals and
    /// constants it reaches. Pointers are `Ptr{space}` only.
    pub module: Module,
    /// The entry point's function in `module`.
    pub func: FuncId,
    /// The entry point, with gated-off parameters and outputs removed, predicates resolved, and
    /// every ABI integer a constant. The body reads no gated-off parameter but those of
    /// [`Entry::absent_handles`].
    pub ep: EntryPoint,
    /// The texture and sampler parameters (texture tables included) a function constant removed
    /// that the body still reads other than as a texture call's own operand: it stores one, puts
    /// it in an aggregate, loads an element of a table, or merges one with another handle. Each
    /// binds no slot, and its integers stay unresolved; lowering follows its handle as it follows a
    /// present one's, and each texture call the handle reaches is an absent read.
    pub absent_handles: Vec<ParamBinding>,
    /// The `air.struct_type_info` layouts `ep`'s [`crate::abi::StructRef`]s index.
    pub structs: Vec<StructInfo>,
    /// `None` when the module does not state it.
    pub language: Option<LanguageVersion>,
    /// The module's `!air.compile_options`: whether it was compiled with fast math, which decides
    /// how Metal rounds an extended-range blend.
    pub compile: CompileOptions,
    /// The module's data layout.
    pub layout: DataLayout,
    /// The control-flow graph of `func`'s body.
    pub cfg: Cfg<BlockId>,
    /// The dominator tree of `cfg`.
    pub dom: DomTree<BlockId>,
    /// The constexpr samplers the entry reaches, by their global in `module`: the module's own,
    /// in its order (`!air.sampler_states`), then those linking brought
    /// ([`Entry::linked_sampler_groups`]).
    pub static_samplers: Vec<(GlobalId, SamplerState)>,
    /// The constexpr samplers of each linked function a pipeline state numbers after the
    /// module's own: one group per linking import that brought any, in the order of the imports,
    /// then one per function the pipeline can place in a visible-function table that linking did
    /// not import (nothing names it, and the entry reaches no table). Metal numbers every constexpr
    /// sampler of a function a table can hold, called or not.
    pub linked_sampler_groups: Vec<LinkedSamplerGroup>,
    /// Whether a linked function may have constexpr samplers that Metal's pipeline numbers and
    /// [`Entry::linked_sampler_groups`] lacks: a function a table can hold that linking did not
    /// import could not be planned. A function of `privateFunctions` is numbered as far as the
    /// entry reaches it, as Metal numbers it.
    pub unnumbered_linked_samplers: bool,
    /// Whether a function the pipeline can place in a table (a linked function with a handle) is
    /// an intersection function of its module (`!air.intersection`), or may be one, its module not
    /// decoded. Any other is a visible function, which an intersection function table cannot hold.
    pub intersection_candidates: bool,
    /// Whether the module declares function constants (`air.function_constants`). Metal lays
    /// out the threadgroup objects of the specialized function, whose references a constant may
    /// remove, so an integer threadgroup address is not translated in such a module.
    pub function_constants: bool,
    /// The function constants (by index) the request leaves undefined whose values the body
    /// reads: an instruction it keeps uses one (as its type's zero), or a branch or `select` was
    /// decided on one (its false way). Metal makes such a pipeline too, and its reads of the
    /// constant vary, so what a run computes from one is not Metal's answer.
    pub undefined_reads: Vec<u32>,
    /// Whether the body computes a maths function of OpenCL C that MSL has not, whose answers here
    /// are within OpenCL C's bound and not bit for bit Metal's.
    pub opencl_math: bool,
    /// The Metal buffer indices of the visible-function-table parameters read as buffers of
    /// words: `ep` states each as a read-only device `Buffer`, and the interface says the slot
    /// holds a table.
    pub function_tables: BTreeSet<u32>,
    /// The parameters of `ep` that program-scope bindings became, its own module's and its linked
    /// functions': the entry binds them all, and Metal's reflection of its pipeline lists what its
    /// own code reads ([`program_scope`]).
    pub bound_at_program_scope: BTreeSet<u32>,
    /// The call stack of the entry's recursion through visible functions: `None` when the entry has
    /// none.
    pub call_stack: Option<CallStack>,
    /// Whether the body holds a branch whose arms hold a quad or simdgroup operation that Metal's
    /// backend makes answer over the lanes of the branch's block when it speculates the arms, where
    /// no measurement says whether it speculates them (an arm of an instruction, size or shape no
    /// probe covers, a counted loop a `break` leaves). Such a branch keeps the AIR's lanes; Metal's
    /// may be the block's.
    pub unmeasured_speculation: bool,
}

/// An entry's explicit call stack: what its recursion through visible functions runs on. Its stacks
/// are allocas of the entry, whose bytes the memory plan counts with its other private memory
/// (`MemoryPlan::private_bytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallStack {
    /// The `maxCallStackDepth` the stacks are sized for, at least 1.
    pub depth: u32,
}

impl Entry {
    /// Whether the entry may encode, reset or copy indirect commands: `false` only where its
    /// metadata names no indirect command buffer it takes and its body proves it touches none.
    ///
    /// It is `true` where the metadata names one (`EntryPoint::reaches_command_buffers`, whatever
    /// the body does with it), and where the body calls an indirect-command operation (an
    /// `air.*_command` of [`intrinsics::IndirectCommand`]) on any command operand: AIR's command
    /// buffer is a device pointer, so a pointer the body casts from another argument's bytes, loads
    /// from a buffer no layout describes, or makes from an integer reaches the operation as the
    /// metadata's would, with no cast left after pointer erasure to tell them apart. Metal gives a
    /// command buffer's records no address, so an operation is the only way to them. A call the
    /// walk cannot see into counts too: an indirect call, an intrinsic outside the closed set, or a
    /// call to a declaration other than the entry's control-point functions. Canonicalization
    /// refuses each of those (its post-check), so the entry it returns holds none, but the answer
    /// does not rest on that. Linear in the module's instructions, each visited once.
    pub fn may_encode_indirect_commands(&self) -> bool {
        self.ep.reaches_command_buffers(&self.structs) || calls_commands(&self.module, &self.ep)
    }

    /// Whether the entry may write a texture: `false` only where its metadata names no texture
    /// it takes with write access and its body proves it writes none.
    ///
    /// It is `true` where the metadata names a texture it takes declared `access::write` or
    /// `access::read_write`, as a parameter or as a member of a buffer it takes at any depth
    /// (`EntryPoint::takes_writable_textures`, whatever the body does with it), and where the
    /// body calls a texture operation that stores a texel (a `write`, an imageblock slice
    /// written to a texture, or an atomic other than a load) on any handle: a parameter, an
    /// argument buffer's or a heap's handle, a resource ID, or one the body selects or loads,
    /// since the operation is the only way to a texture's texels whatever the handle's origin. A call the walk cannot see into counts too, as for
    /// [`Entry::may_encode_indirect_commands`]: an indirect call, an intrinsic outside the closed
    /// set, or a call to a declaration other than the entry's control-point functions. Writes to
    /// the bytes of a buffer a texture views, color attachment outputs, and imageblock or tile
    /// stores are no texture operation and are not counted. Linear in the module's
    /// instructions, each visited once.
    pub fn may_write_textures(&self) -> bool {
        self.ep.takes_writable_textures(&self.structs)
            || calls(&self.module, &self.ep, writes_texture)
    }
}

/// Whether a function body of `module` makes a call that may reach an indirect command buffer
/// ([`Entry::may_encode_indirect_commands`]): an indirect-command operation, or a call
/// [`calls`] cannot see into.
fn calls_commands(module: &Module, ep: &EntryPoint) -> bool {
    calls(module, ep, |op| {
        matches!(op, AirIntrinsic::IndirectCommand(_))
    })
}

/// Whether `op` stores a texel into a texture ([`Entry::may_write_textures`]): a `write`, an
/// imageblock slice written to a texture, or a texture atomic other than a load (an atomic load
/// only reads). Every texture operation is named, so a new one takes a decision here.
fn writes_texture(op: &AirIntrinsic) -> bool {
    use intrinsics::{AtomicOp, TexOp};
    let AirIntrinsic::Texture(t) = op else {
        return false;
    };
    match t.op {
        TexOp::Write | TexOp::WriteImageblockSlice => true,
        TexOp::Atomic(a) => a != AtomicOp::Load,
        TexOp::Sample { .. }
        | TexOp::SampleGrad { .. }
        | TexOp::Gather { .. }
        | TexOp::Read
        | TexOp::BlockRead
        | TexOp::Fence
        | TexOp::Query(_)
        | TexOp::IsNull
        | TexOp::GetNull
        | TexOp::CalculateLod { .. } => false,
    }
}

/// Whether a function body of `module` calls an `air.*` intrinsic `wanted` accepts, or makes a
/// call the walk cannot see into: an indirect call, an intrinsic outside the closed set, or a
/// call to a declaration that is not one of `ep`'s control-point functions. A defined callee's
/// body is a body of `module`, walked as the entry's is. Every instruction is visited once.
fn calls(module: &Module, ep: &EntryPoint, wanted: impl Fn(&AirIntrinsic) -> bool) -> bool {
    let declared = |f: FuncId| module.func(f).is_none_or(|f| f.body.is_none());
    module
        .parts()
        .funcs
        .iter()
        .filter_map(|(_, f)| f.body.as_ref())
        .flat_map(|body| body.insts.values())
        .any(|inst| match &inst.kind {
            InstKind::Call(call) => match call.callee {
                Callee::Air { op, .. } => wanted(&op),
                Callee::Indirect { .. } | Callee::UnknownIntrinsic(_) | Callee::Unbound { .. } => {
                    true
                }
                Callee::Llvm { .. } => false,
                Callee::Direct(f) => declared(f) && !ep.is_control_point_function(f),
            },
            _ => false,
        })
}

/// Specialize `module` (with its decoded `abi`) for `req`, linking no function.
pub fn specialize(
    module: Module,
    abi: &AirAbi,
    req: &SpecRequest,
    m: &mut Meter,
) -> Result<Entry, Error> {
    specialize_linked(module, abi, req, &[], m)
}

/// Specialize `module` (with its decoded `abi`) for `req`, resolving its visible-function
/// references against the pipeline's `linked` functions.
pub fn specialize_linked(
    module: Module,
    abi: &AirAbi,
    req: &SpecRequest,
    linked: &[LinkedModule],
    m: &mut Meter,
) -> Result<Entry, Error> {
    specialize_dynamic(module, abi, req, (linked, &DynamicLinks::default()), m)
}

/// Whether the linkage signature of a module (`abi`'s) has no reading: a linked-constants
/// module that still declares function constants. Any other signature describes how a closed
/// module was produced, and the module's own code is what runs, as the entry's module and as a
/// linked module alike: a stitched module (Metal's stitcher, `newLibraryWithStitchedDescriptor:`)
/// defines every stitched function, its graph's nodes inlined, and a linked-constants module was
/// specialized with the constants it lists and declares none.
fn unread_signature(abi: &AirAbi) -> bool {
    abi.linkage_signature
        .is_some_and(|s| s.kind == crate::abi::LinkageSignatureKind::LinkedConstants)
        && !abi.function_constants.is_empty()
}

/// Whether `name` is an intersection function of `code`'s module.
fn intersection_function(code: &crate::bitcode::Decoded, name: &[u8]) -> bool {
    code.abi.intersection_functions.iter().any(|i| {
        let func = code.module.func(i.func);
        func.and_then(|f| code.module.symbols().get(f.name)) == Some(name)
    })
}

/// [`specialize_linked`], resolving the module's dynamic-library imports against the stage's
/// `dynamic` libraries too.
pub fn specialize_dynamic(
    module: Module,
    abi: &AirAbi,
    req: &SpecRequest,
    (linked, dynamic): (&[LinkedModule], &DynamicLinks),
    m: &mut Meter,
) -> Result<Entry, Error> {
    // What the module still needs from outside is what any module needs (constants, linked
    // functions), refused or bound as usual.
    if unread_signature(abi) {
        let at = Location::metadata(None, None, Some("air.signature"));
        return Err(Unsupported::not_implemented(Feature::Linking).at(at).into());
    }
    let ep = select(&module, abi, &req.entry)?;
    let func = ep.func;
    let name = diag_name(&module, func);
    let (pending, mut fcs) = fc::check(&module, abi, &req.constants, m)?;

    // Linking: each stub a linked function resolves calls its imported definition, and an entry
    // that can call through a visible-function table, one it takes or one an argument buffer it
    // takes holds, imports what a table can hold. Each dynamic-library import a library exports is
    // resolved to the library's definition.
    let tables = table_params(ep);
    let intersection_candidates = linked.iter().any(|l| {
        (l.functions.iter())
            .filter(|f| f.handle.is_some())
            .any(|f| match &l.code {
                Ok(code) => intersection_function(code, &f.function),
                Err(_) => true,
            })
    });
    let (mut parts, mut stubs, linked_samplers, candidates, linked_bindings) = link::link(
        module.into_parts(),
        abi,
        (linked, dynamic),
        abi.reaches_function_tables(ep),
        m,
    )?;
    fc::bind(
        &parts.types,
        &mut parts.consts,
        &mut parts.globals,
        &pending,
        m,
    )?;

    // Static initializers: their stores become constant initializers; a global computed from an
    // unsupplied constant is tainted like the constant itself.
    let mut evaluated = static_init::evaluate(&mut parts, &fcs, m)?;
    evaluated.derive(&mut fcs, m)?;

    // Recursion through visible functions: each recursive part of the call graph becomes an
    // explicit call stack, so inlining and devirtualization take none of its calls. Each function
    // whose address is taken gets the word devirtualization carries it as: a table's handle, or a
    // word of the stage's own past every handle.
    let first_own = linked
        .iter()
        .flat_map(|l| &l.functions)
        .filter_map(|f| f.handle)
        .max()
        .map_or(Some(function_table::FIRST_FUNCTION_WORD), |h| {
            h.checked_add(1)
        })
        .ok_or_else(|| invariant("function handles past the word space"))?;
    let recursion::Prepared {
        mut recursion,
        words,
        calls,
    } = recursion::prepare(
        &mut parts,
        &stubs,
        func,
        (&candidates, first_own),
        req.call_stack_depth,
        m,
    )?;
    let groups = recursion
        .as_ref()
        .map(|r| r.groups().clone())
        .unwrap_or_default();

    // Pointer erasure, then inlining: every defined function is erased in place, one at a time, so
    // the inliner copies erased bodies and the inlined body, as large as the entry's whole call
    // tree, is never rebuilt to erase it (that copy beside the inlined body was a translation's
    // ledger peak).
    // Each `byval` argument's copy, made at its call, so the inliner takes the call.
    byval::explicit(&mut parts, m)?;
    let emap = erase::erase_consts(&mut parts.consts, m)?;
    erase::erase_globals(parts.globals.values_mut(), &emap);
    // The code the bound constants alone decide never runs goes before anything copies it: the
    // functions left are what inlining takes, and only they are erased. A recursive part's calls
    // are already recorded, so its bodies stay whole.
    let decided = scoped(m, |m, held| {
        let reached = match &calls {
            Some(calls) => Some(live::narrow(
                &mut parts,
                calls,
                (&fcs, &name),
                &emap,
                m,
                held,
            )?),
            None => None,
        };
        erase_functions(&mut parts, reached.as_deref(), &emap, m)?;
        // Integers of more than 64 bits as the 32-bit words they stand for, before any pass reads a
        // body.
        wide_integers::narrowed(&mut parts, reached.as_deref(), m)?;
        // The comparisons of addresses that are constant expressions, and the choices made on them.
        addresses::orders(&mut parts, reached.as_deref(), m)?;
        // Where functions call one another, or one is not optimized, Metal's backend speculates the
        // arms of each apart: an unoptimized one's as it lies.
        let apart = arms::apart(&parts, reached.as_deref(), m)?;
        let mut unmeasured = false;
        if apart {
            unmeasured |= arms::speculate(&mut parts, reached.as_deref(), true, m)?;
        }
        // Each called function's own thread memory read as values, and its choices among constant
        // loads as one load, before its calls copy it.
        read_values(&mut parts, reached.as_deref(), func, m)?;
        if apart {
            read_own(&mut parts, func, &mut None, m, held)?;
            unmeasured |= arms::speculate(&mut parts, reached.as_deref(), false, m)?;
        }
        Ok(apart.then_some(unmeasured))
    })?;
    if let Some(calls) = calls {
        calls.release(m);
    }
    // A kernel whose inlined body would be too large has the calls of its large functions merged,
    // or, where that is not enough, keeps those with many callers as one body each.
    if recursion.is_none() && matches!(ep.stage, Stage::Kernel { .. }) {
        scoped(m, |m, held| {
            if share::reads_immediates(&parts.funcs, (&parts.types, &parts.consts), func, m, held)?
            {
                read_own(&mut parts, func, &mut None, m, held)?;
            }
            merge::merge(&mut parts, &stubs, func, m, held)
        })?;
        recursion = scoped(m, |m, held| {
            let shared = share::choose(&parts.funcs, (&parts.types, &parts.consts), func, m, held)?;
            shared
                .map(|(shared, deep)| {
                    let shared = (shared.as_slice(), deep);
                    recursion::Recursion::shared(&mut parts, &stubs, func, shared, m, held)
                })
                .transpose()
        })?;
    }
    let enters = recursion
        .as_ref()
        .map(|r| r.enters().clone())
        .unwrap_or_default();
    let body = inlined_entry(&mut parts, func, &emap, m);
    // Devirtualization: calls through constant function addresses and visible-function tables
    // become direct calls, which inlining then takes, until none is made.
    let body = body.and_then(|body| {
        let round = Round {
            func,
            emap: &emap,
            tables: &tables,
            candidates: &candidates,
            linked,
            name: &name,
            groups: &groups,
            enters: &enters,
            passing: &recursion::Passing::default(),
            words: &words,
            fcs: &fcs,
        };
        let mut body = inline_rounds(body, &mut parts, &mut stubs, &round, m)?;
        // Each root of a recursive part gets its copies, inlined and devirtualized in turn, until
        // no root is new; then each becomes its machine.
        if let Some(rec) = recursion.as_mut() {
            let params = entry_params(&parts, func)?.to_vec();
            body = rec.reached(body, m)?;
            while let Some(next) = rec.islands(&body, &mut parts, (&params, &emap), m)? {
                body.release(m);
                let round = Round {
                    passing: rec.passing(),
                    ..round
                };
                body = rec.reached(reinline(next, &mut parts, &mut stubs, &round, m)?, m)?;
            }
            body = rec.assemble(body, &mut parts, (&stubs, &words), m)?;
        }
        // The functions' addresses a program-scope constant holds are the words the loads read.
        function_words::in_constants(&mut parts, &stubs, &words, m)?;
        let rewritten = read_as_words(&body, &tables, m)?;
        Ok((body, rewritten))
    });
    m.release(emap.len() * std::mem::size_of::<crate::ir::ConstId>());
    let (body, rewritten) = body?;
    let call_stack = recursion
        .as_ref()
        .and_then(recursion::Recursion::call_stack);
    // `matmul2d` and tensor objects: each call modeled gets a body of its own, inlined, once SCCP
    // has made the arguments that decide it literals, and before SCCP folds the sizes of the
    // storage it allocates.
    let families = inline::Families::of(&parts, m)?;
    let mut undefined_reads = BTreeSet::new();
    let (body, lanes) = if families.matmul2d {
        let body = solve(body, &mut parts, (&fcs, &name), &mut undefined_reads, m)?;
        matmul2d::expand(body, &mut parts, ep, m)?
    } else {
        (body, None)
    };
    // A kernel's simdgroup asynchronous copies complete when their calls return, shared by the
    // simdgroup's lanes, and each wait is a simdgroup barrier.
    let body = match families.async_copy {
        true => async_copy::expand(body, &mut parts, ep, m)?,
        false => body,
    };
    // OpenCL C's work-group copies are the accesses of the threadgroup's threads.
    let body = match families.group_copy {
        true => group_copy::expand(body, &mut parts, ep, m)?,
        false => body,
    };
    // Metal 4.1's block reads are the reads of their texels.
    let body = match families.block_read {
        true => block_read::expand(body, &mut parts, ep.func, m)?,
        false => body,
    };
    // OpenCL C's vector data loads and stores are their element accesses.
    let body = match families.vector_data {
        true => vector_data::expand(body, &mut parts, ep.func, m)?,
        false => body,
    };
    // OpenCL C's shuffles are reads of their operands' elements.
    let body = match families.shuffle {
        true => shuffle::expand(body, &mut parts, ep.func, m)?,
        false => body,
    };
    // OpenCL C's maths functions that MSL has not are plain arithmetic.
    let (body, opencl_math) = match families.opencl_math {
        true => opencl_math::expand(body, &mut parts, ep.func, m)?,
        false => (body, false),
    };
    // MSL 4.1's packed numbers are integer arithmetic on their lanes.
    let body = match families.packed_numbers {
        true => packed_numbers::expand(body, &mut parts, ep.func, m)?,
        false => body,
    };
    // OpenCL mode: a 1D image's operations are the 2D texture's that Apple's OpenCL binds for it,
    // but those of an image a 1D texture is bound for.
    let kernel = matches!(ep.stage, Stage::Kernel { .. });
    let body = if families.opencl_1d && req.open_cl_mode && kernel {
        opencl_1d::expand(body, &mut parts, ep, m)?
    } else {
        body
    };

    // A choice between two structs of handles, as a function that returns one of two leaves, is one
    // between each member of theirs.
    let params = entry_params(&parts, func)?.to_vec();
    let body = members::chosen(body, &mut parts, &params, m)?;

    // SCCP. The body it read is freed as soon as it has run.
    let mut body = solve(body, &mut parts, (&fcs, &name), &mut undefined_reads, m)?;
    // The constant tables that hold samplers, whose addresses have no bytes.
    let samplers = (abi.static_samplers.iter())
        .chain(linked_samplers.groups.iter().flat_map(|(group, _)| group))
        .map(|sampler| sampler.global)
        .collect::<BTreeSet<GlobalId>>();
    let tables = const_tables::of_samplers(&parts, &samplers, m)?;
    let arguments = handle_words::Arguments::of(&parts, &params, ep.params.iter(), m)?;
    let known = (&fcs, &name);
    body = memory_read(
        body,
        &mut parts,
        (func, &params, &tables, &arguments),
        known,
        &mut undefined_reads,
        m,
    )?;
    // MSL 4.1's generic pointers, each a pointer of the one space its pointers come from; SCCP
    // runs again over a body whose space queries that answered.
    let (resolved, queried) = generic::resolve(body, &mut parts, func, &name, m)?;
    body = match queried {
        Some(true) => solve(resolved, &mut parts, (&fcs, &name), &mut undefined_reads, m)?,
        _ => resolved,
    };
    // What was copied through one is thread memory's now: a struct of handles an unoptimized program
    // passes by value.
    if queried.is_some() {
        body = memory_read(
            body,
            &mut parts,
            (func, &params, &tables, &arguments),
            known,
            &mut undefined_reads,
            m,
        )?;
    }
    m.release(arguments.bytes());
    // Loops whose trip count the constants decided, unrolled where their counters decide a texel
    // offset of their body, in nests of at most `unroll::OFFSET_TRIPS` runs, and kept: every
    // offset is then a constant. SCCP after each round folds the copies' offsets.
    let mut grown = 0;
    for _ in 0..unroll::ROUNDS {
        let offsets = (&mut grown, unroll::Decides::Offset);
        let Some(unrolled) = unroll::round(&body, &mut parts, offsets, m)? else {
            break;
        };
        let folded = solve(unrolled, &mut parts, (&fcs, &name), &mut undefined_reads, m)?;
        body.release(m);
        body = folded;
    }
    // Loops whose trip count the constants decided, unrolled where their counters decide a branch
    // of their body; SCCP after each round folds what the copies decide. The unrolled body is
    // kept only where it comes out no larger than the loops it replaces (`unroll::live_size`).
    let mut trial: Option<(Body, BTreeSet<u32>)> = None;
    for _ in 0..unroll::ROUNDS {
        let current = trial.as_ref().map_or(&body, |(b, _)| b);
        let branches = (&mut grown, unroll::Decides::Branch);
        let Some(unrolled) = unroll::round(current, &mut parts, branches, m)? else {
            break;
        };
        let (old, mut reads) = trial.map_or_else(Default::default, |(b, reads)| (Some(b), reads));
        let folded = solve(unrolled, &mut parts, (&fcs, &name), &mut reads, m)?;
        if let Some(old) = old {
            old.release(m);
        }
        trial = Some((folded, reads));
    }
    if let Some((unrolled, reads)) = trial {
        if unroll::live_size(&unrolled, m)? <= unroll::live_size(&body, m)? {
            body.release(m);
            body = unrolled;
            undefined_reads.extend(reads);
        } else {
            unrolled.release(m);
        }
    }
    // Each private array of nested arrays allocated as far as its accesses reach, where the
    // constants bound every index of it.
    let body = reach::narrow(body, &mut parts, func, m)?;
    // OpenCL mode: each threadgroup barrier's flags, its call site's now where it is out of line,
    // are OpenCL's `cl_mem_fence_flags`, read again as such; the post-check refuses one with a
    // flag OpenCL does not name.
    let body = if req.open_cl_mode && matches!(ep.stage, Stage::Kernel { .. }) {
        opencl::barriers(body, &parts, m)?
    } else {
        body
    };
    if families.matmul2d {
        matmul2d::refuse_left(&body, &parts, &ep.stage, &name, m)?;
    }
    post_check(&body, &parts, &stubs, &name, &control_points(ep), m)?;
    // A branch's short arms that Metal's backend speculates, where a group operation in them
    // answers over the lanes of the branch's block: decided above where the entry is not all of its
    // program.
    let (body, unmeasured_speculation) = match decided {
        Some(unmeasured) => (body, unmeasured),
        None => {
            let f = parts
                .funcs
                .get(func)
                .ok_or_else(|| invariant("entry out of range"))?;
            let of = speculate::Of {
                param_tys: entry_params(&parts, func)?,
                params: &f.params,
                attrs: None,
                funcs: &parts.funcs,
            };
            speculate::expand(body, (&parts.types, &parts.consts), of, m)?
        }
    };
    // Rasterization-rate maps: each map call, `float2` or `uint2`, becomes Apple's GPU decoder of
    // the parameter data, word loads through its own map pointer.
    let body = rate_map::expand(body, &mut parts, m)?;
    // The AIR 2.7 simdgroup-matrix block loads and stores in their AIR 2.8 form.
    let body = legacy_matrix::expand(body, &mut parts, m)?;
    // Metal runtime routines: each `frexp` and `ilogb` call becomes the routine's measured answer
    // in plain AIR, as does each `nextafter` call and each vote of a mask, each OpenCL C `mad` call
    // its multiply and addition, and each `mul24` and `mad24` call the 32-bit product of its
    // operands' low 24 bits (and the addition).
    let body = routine::expand(body, &mut parts, m)?;
    // Switches over 64-bit integers whose literals take more than 32 bits, each on the number of
    // its case.
    let params = entry_params(&parts, func)?.to_vec();
    let body = wide_switch::expand(body, &mut parts, &params, m)?;
    // Aggregate loads and stores of buffer, threadgroup and stack memory as their members'
    // accesses.
    let body = aggregates::expand(body, &mut parts, func, m)?;
    // The choices between structs that thread memory read as a value leaves, as above, and the structs
    // too large for lowering to hold as one value.
    let body = members::chosen(body, &mut parts, &params, m)?;
    // Threadgroup pointers kept in memory threads share, held there as integers.
    let body = shared_pointers::expand(body, &mut parts, &params, m)?;
    // Pointers of a union into different memories, held as the integers they are until used.
    let body = pointer_unions::expand(body, &mut parts, &params, m)?;
    // The address of a program-scope object that a constant expression makes an integer.
    let body = addresses::expand(body, &mut parts, m)?;
    // The buffer pointers it makes of numbers, a list's end mark among them.
    let body = addresses::marks(body, &parts, m)?;
    // A kernel's plain loads of its constant references, made in its entry block where nothing
    // before them may write device memory.
    let body = if matches!(ep.stage, Stage::Kernel { .. }) {
        const_hoist::expand(body, &parts, func, &ep.params, m)?
    } else {
        body
    };
    // An interpolant chosen at run time: each interpolation function of it reads every one it may
    // be, and the choice picks among their answers.
    let body = if matches!(ep.stage, Stage::Fragment { .. }) {
        let interpolants: Vec<u32> = (ep.params.iter())
            .filter(|p| p.role.handle() == Some(AbiHandle::Interpolant))
            .map(|p| p.param)
            .collect();
        interpolant_choice::expand(body, &mut parts, (&params, &interpolants), m)?
    } else {
        body
    };
    // A choice among read samplers is the read sampler.
    let body = read_sampler::expand(body, &parts, m)?;
    // A simdgroup reduction before a discard that Metal's compiler moves past it is placed after
    // the discard, where the fragment lowering gives Metal's lanes.
    let body = if matches!(ep.stage, Stage::Fragment { .. }) {
        discard_sink::expand(body, m)?
    } else {
        body
    };
    // OpenCL mode: the three hidden buffers appended to the entry, each OpenCL work-item read a
    // read of its built-in or of the first buffer, which the global built-ins below take, and each
    // image format query a read of the third.
    let (body, hidden) = if req.open_cl_mode && matches!(ep.stage, Stage::Kernel { .. }) {
        let images = opencl::Images::of(ep, m)?;
        let (body, first) = opencl::expand(body, &mut parts, (func, images), m)?;
        (body, Some(first))
    } else {
        (body, None)
    };
    // Program-scope bindings: each load of a bound argument's pointer or handle becomes a read of
    // the entry's own parameter of that argument, or of one added to it.
    let bindings = (&abi.global_bindings[..], &linked_bindings[..]);
    let (body, bound) = global_binding::expand(body, &mut parts, ep, bindings, m)?;
    // Global built-in variables: each read becomes a read of a built-in parameter added to the
    // entry, but one Metal refuses in the entry's stage.
    let (body, global_builtins) = global_builtin::expand(body, &mut parts, func, &ep.stage, m)?;
    // The entry's body it replaces (decoded, or devirtualized before inlining) is freed.
    parts
        .funcs
        .get_mut(func)
        .ok_or_else(|| invariant("entry out of range"))?
        .set_body(body, m);

    // ABI resolution, the absent arguments' values, then pruning.
    let values = interface::Values {
        types: &parts.types,
        globals: &parts.globals,
        consts: &parts.consts,
        fcs: &fcs,
        evaluated: &evaluated,
        // The kernel's own indices, before OpenCL mode moves them past its hidden buffers.
        buffers: match hidden {
            Some(_) => u64::from(opencl::MAX_ARGUMENTS),
            None => interface::BUFFERS,
        },
    };
    let (mut ep, structs, absent) = values.entry(abi, ep)?;
    // The lane parameters `matmul2d`'s lowering added.
    if let Some(lanes) = lanes {
        ep.params.extend(lanes.bindings());
    }
    // OpenCL mode's indices and hidden buffers.
    if let Some(first) = hidden {
        ep = opencl::entry(ep, first)?;
    }
    // The parameters the program-scope bindings' reads became, each at a slot no other
    // parameter binds.
    let bound_at_program_scope = bound.iter().map(|p| p.param).collect();
    global_binding::shared_slot(&ep.name, &ep.params, &bound)?;
    ep.params.extend(bound);
    // The built-in parameters the global built-ins' reads became.
    ep.params.extend(global_builtins);
    // A table whose every use devirtualization rewrote is read as a buffer of words.
    let mut function_tables = BTreeSet::new();
    for p in &mut ep.params {
        if let ParamRole::FunctionTable(arg) = p.role {
            if rewritten.contains(&p.param) {
                if let AbiInt::Const(index) = arg.location.index {
                    function_tables.insert(index);
                }
                p.role = ParamRole::Buffer(BufferArg {
                    location: arg.location,
                    access: Access::Read,
                    space: AddrSpace::Device,
                    buffer_size: None,
                    layout: None,
                    raster_order_group: None,
                });
            }
        }
    }
    // An element `k % n` whose quotient is part of another index is read at the remainder.
    folded_remainders::expand(&mut parts, func, m)?;
    // A load a texture operation and an access both take is one of each.
    handle_loads::expand(&mut parts, func, m)?;
    // A texture or sampler moved as the integer of its bits is moved as the pointer it is.
    let types = entry_params(&parts, func)?;
    let bound = ep.params.iter().chain(&absent);
    let arguments = handle_words::Arguments::of(&parts, types, bound, m)?;
    let fields = handle_fields::Fields::of(&structs, ep.params.iter().chain(&absent), m)?;
    handle_words::expand(&mut parts, func, (&arguments, &fields), &samplers, m)?;
    m.release(fields.bytes());
    // A texture or sampler table copied into thread memory is copied handle by handle, so lowering
    // follows each handle it stores; a removed table's handles included.
    let tables = ep.params.iter().chain(&absent);
    table_copy::expand(&mut parts, func, tables, &arguments, m)?;
    m.release(arguments.bytes());
    let absent_handles = interface::absent_arguments(&mut parts, func, &ep, &absent, m)?;
    // What nothing observes goes before pruning, so nothing it alone reaches is kept.
    interface::unobserved_code(&mut parts, func, &ep, m)?;
    let pruned = prune::prune(parts, func, m)?;
    // A program-scope constant whose value is not known is refused where the entry reads it.
    evaluated.known(|g| pruned.gmap.get(g.index()).copied().flatten().is_some())?;
    if let Some(record) = pruned.parts.consts.unmodeled() {
        let at = Location::function(name.clone(), None, None);
        let feature = Feature::Constant { record };
        return Err(Unsupported::not_implemented(feature).at(at).into());
    }
    // A program-scope binding whose global the entry still reaches was read other than as a
    // parameter.
    for bindings in [&abi.global_bindings, &linked_bindings] {
        global_binding::left(&ep.name, bindings, |g| {
            pruned.gmap.get(g.index()).copied().flatten().is_some()
        })?;
    }
    // A constant that takes its value from outside the module, which nothing here gives.
    if let Some(e) = external(abi, |g| {
        pruned.gmap.get(g.index()).copied().flatten().is_some()
    }) {
        return Err(e
            .at(Location::metadata(Some(name.clone()), None, Some(EXTERNAL)))
            .into());
    }
    ep.func = pruned.func;
    remap_control_points(&mut ep, &pruned.fmap);
    // The module's constexpr samplers and those of the linked functions it imported.
    let kept = |&StaticSampler { global, state }: &StaticSampler| {
        Some((pruned.gmap.get(global.index()).copied().flatten()?, state))
    };
    let mut static_samplers: Vec<_> = abi.static_samplers.iter().filter_map(kept).collect();
    // A function a table can hold is numbered whole, what the entry reaches of it or not; a
    // private function's or a library symbol's as far as the entry reaches it, as the stage's
    // own (Metal numbers none of a private function whose call a function constant removed).
    let mut linked_sampler_groups = Vec::new();
    let unnumbered_linked_samplers = linked_samplers.unknown;
    for (group, origin) in &linked_samplers.groups {
        let at = static_samplers.len();
        static_samplers.extend(group.iter().filter_map(kept));
        let reached = static_samplers.len() - at;
        let states = match origin {
            link::SamplerOrigin::Table => group.iter().map(|s| s.state).collect(),
            _ => static_samplers
                .get(at..)
                .unwrap_or_default()
                .iter()
                .map(|&(_, state)| state)
                .collect(),
        };
        let library = *origin == link::SamplerOrigin::Library;
        if reached > 0 || *origin == link::SamplerOrigin::Table {
            linked_sampler_groups.push(LinkedSamplerGroup {
                kept: reached,
                states,
                library,
            });
        }
    }
    for states in &linked_samplers.unimported {
        linked_sampler_groups.push(LinkedSamplerGroup {
            kept: 0,
            states: states.clone(),
            library: false,
        });
    }
    // The verification of the pruned module builds the entry body's graph and dominator tree for
    // its dominance check; it hands them over rather than have them computed again here.
    let (module, graphs) = Module::new_with_graphs(pruned.parts, pruned.func, m)?;
    let (cfg, dom) = graphs.ok_or_else(|| invariant("the entry lost its body"))?;
    Ok(Entry {
        func: pruned.func,
        ep,
        absent_handles,
        structs,
        language: abi.language,
        compile: abi.compile,
        layout: module.data_layout().clone(),
        cfg,
        dom,
        static_samplers,
        linked_sampler_groups,
        unnumbered_linked_samplers,
        intersection_candidates,
        function_constants: !abi.function_constants.is_empty(),
        undefined_reads: undefined_reads.into_iter().collect(),
        opencl_math,
        function_tables,
        bound_at_program_scope,
        call_stack,
        unmeasured_speculation,
        module,
    })
}

/// What is known of the function constants, and the entry's name.
type Known<'a> = (&'a HashMap<GlobalId, sccp::FcState>, &'a DiagName);

/// The entry, its parameters' types, the constant tables that hold samplers, and the entry's texture
/// and sampler arguments.
type Handles<'a> = (
    FuncId,
    &'a [TypeId],
    &'a BTreeSet<GlobalId>,
    &'a handle_words::Arguments,
);

/// SCCP over `body` with the module's constants and the function constants `fcs`: the body it
/// leaves, its reads of undefined values added to `reads`.
fn solve(
    mut body: Body,
    parts: &mut ModuleParts,
    (fcs, name): Known<'_>,
    reads: &mut BTreeSet<u32>,
    m: &mut Meter,
) -> Result<Body, Error> {
    let mut cx = sccp::Context {
        folder: fold::Folder::new((&parts.types, &parts.data_layout), &mut parts.consts),
        globals: &parts.globals,
        fcs,
        name: name.clone(),
    };
    reads.extend(sccp::run(&mut body, &mut cx, m)?);
    Ok(body)
}

/// `body`, whose entry takes `params`, with the thread memory it reads back read as the values stored
/// there, down to the elements it copies out of the constant `tables` that hold samplers.
fn memory_read(
    mut body: Body,
    parts: &mut ModuleParts,
    (func, params, tables, arguments): Handles<'_>,
    known: Known<'_>,
    reads: &mut BTreeSet<u32>,
    m: &mut Meter,
) -> Result<Body, Error> {
    loop {
        // Thread-memory fields that one store wrote, read as its value, and the objects no read is
        // left of removed: a closure's captured addresses are the captured objects' own (`forward`).
        // It runs over the body SCCP specialized to the constants, whose size is the variant's, not
        // the whole function's; SCCP runs again over a body it changed, to fold what the values it
        // read decide.
        // The fields several stores write are read as values too, with a PHI where different ones
        // meet (`promote`), and the choices among constant loads that leaves, each as one load
        // (`choices`).
        let (forwarded, read) = forward::forward(body, parts, params, m)?;
        let forwarded = match read.values {
            true => one_load(forwarded, parts, params, m)?,
            false => forwarded,
        };
        body = match read.changed {
            true => solve(forwarded, parts, known, reads, m)?,
            false => forwarded,
        };
        // A copy of an element of a table of samplers, whose address may be one just read, is its
        // members' loads and stores, whose values are read as the others are.
        let (split, copied) = const_tables::copied(body, parts, tables, m)?;
        // A handle read through a choice between a program-scope sampler and an argument's is the
        // choice between the two handles, one of them a load of such a table.
        let (chosen, apart) = handle_choices::apart(split, parts, (params, arguments), tables, m)?;
        body = match apart {
            true => solve(chosen, parts, known, reads, m)?,
            false => chosen,
        };
        if !copied && !apart {
            break;
        }
    }
    // A pointer loaded from a constant table at an index only the run knows is the `select` chain
    // over the table's elements: a `constexpr` sampler table read at a dynamic index, through the
    // table's own address or one `forward` read back from thread memory. SCCP runs again over a
    // body that changed, to fold what the elements decide.
    let (tabled, changed) = const_tables::fold(body, parts, func, tables, m)?;
    match changed {
        true => solve(tabled, parts, known, reads, m),
        false => Ok(tabled),
    }
}

/// The entry's visible-function-table parameters.
fn table_params(ep: &EntryPoint) -> Vec<devirt::TableParam> {
    ep.params
        .iter()
        .filter_map(|p| match &p.role {
            ParamRole::FunctionTable(_) => Some(devirt::TableParam { arg: p.param }),
            _ => None,
        })
        .collect()
}

/// The entry `func`'s working body once inlining ran: `inlined`, or a copy of its own body when
/// it inlined nothing, with its no-op pointer casts erased and its constants renamed through
/// `emap`. It is rebuilt only where erasure changes something: the functions inlined were erased
/// before, so only what a later round added (a devirtualization stub's code) can be. A body
/// replaced is freed.
fn erased_entry(
    parts: &ModuleParts,
    func: FuncId,
    inlined: Option<Body>,
    emap: &[crate::ir::ConstId],
    m: &mut Meter,
) -> Result<Body, Error> {
    match inlined {
        Some(inlined) => match erased(parts, func, Some(&inlined), emap, m)? {
            Some(body) => {
                inlined.release(m);
                Ok(body)
            }
            None => Ok(inlined),
        },
        None => match erased(parts, func, None, emap, m)? {
            Some(body) => Ok(body),
            None => {
                let own = parts
                    .funcs
                    .get(func)
                    .and_then(|f| f.body.as_ref())
                    .ok_or_else(|| invariant("the entry has no body"))?;
                rewrite::copied(own, m)
            }
        },
    }
}

/// Erase in place the body of each defined function of `reached` (of every one, when `None`), one
/// at a time, each body replaced freed.
fn erase_functions(
    parts: &mut ModuleParts,
    reached: Option<&[bool]>,
    emap: &[crate::ir::ConstId],
    m: &mut Meter,
) -> Result<(), Error> {
    for index in 0..parts.funcs.len() {
        let f = FuncId::from_index(index).ok_or_else(|| invariant("function id space"))?;
        let taken = reached.is_none_or(|r| r.get(index).copied().unwrap_or(false));
        if taken && parts.funcs.get(f).is_some_and(|f| f.body.is_some()) {
            if let Some(body) = erased(parts, f, None, emap, m)? {
                let function = parts
                    .funcs
                    .get_mut(f)
                    .ok_or_else(|| invariant("function out of range"))?;
                function.set_body(body, m);
            }
        }
    }
    Ok(())
}

/// `body`, of a function of parameter types `params`, with each choice among constant loads read as
/// one load ([`choices`]).
fn one_load(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Body, Error> {
    Ok(match choices::merged(&body, parts, params, m)? {
        Some(merged) => {
            body.release(m);
            merged
        }
        None => body,
    })
}

/// The own thread memory of each function of `reached` (of every one, when `None`) but the entry
/// `func` read as values ([`promote`]), and the choices among constant loads that leaves as one
/// load each. The entry's is read once its calls are inlined.
fn read_values(
    parts: &mut ModuleParts,
    reached: Option<&[bool]>,
    func: FuncId,
    m: &mut Meter,
) -> Result<(), Error> {
    scoped(m, |m, held| {
        // The types every body names, laid out once: what a body read so far added, none names.
        let mut layouts: Option<TypeLayouts> = None;
        for index in 0..parts.funcs.len() {
            let f = FuncId::from_index(index).ok_or_else(|| invariant("function id space"))?;
            if f != func && reached.is_none_or(|r| r.get(index).copied().unwrap_or(false)) {
                read_own(parts, f, &mut layouts, m, held)?;
            }
        }
        Ok(())
    })
}

/// [`read_values`] of function `f`; `layouts` are those of the module's types once one is read.
fn read_own(
    parts: &mut ModuleParts,
    f: FuncId,
    layouts: &mut Option<TypeLayouts>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    let body = parts.funcs.get(f).and_then(|f| f.body.clone());
    let Some(body) = body.filter(|b| promote::has_memory(b)) else {
        return Ok(());
    };
    let layouts = match layouts {
        Some(layouts) => layouts,
        none => {
            let all = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
            *held += forward::layout_bytes(parts);
            none.insert(all)
        }
    };
    m.tick(1)?;
    let params = parts.params(f).unwrap_or_default().to_vec();
    let read = promote::promoted(&body, parts, (&*layouts, params.as_slice()), m)?;
    drop(body);
    let Some(read) = read else {
        return Ok(());
    };
    let read = one_load(read, parts, &params, m)?;
    if let Some(function) = parts.funcs.get_mut(f) {
        function.set_body(read, m);
    }
    Ok(())
}

/// Function `func`'s body `inlined` (its own body when `None`) with its no-op pointer casts
/// erased and its constants renamed through `emap`; `None` when there is nothing to erase or
/// rename.
fn erased(
    parts: &ModuleParts,
    func: FuncId,
    inlined: Option<&Body>,
    emap: &[crate::ir::ConstId],
    m: &mut Meter,
) -> Result<Option<Body>, Error> {
    let f = parts
        .funcs
        .get(func)
        .ok_or_else(|| invariant("entry out of range"))?;
    let body = match inlined {
        Some(b) => b,
        None => f
            .body
            .as_ref()
            .ok_or_else(|| invariant("the entry has no body"))?,
    };
    let params = parts.params(func).unwrap_or_default();
    let value_ty = |v: Value| body.value_ty(&parts.consts, params, v);
    erase::erase_body(body, emap, &parts.consts, &value_ty, m)
}

/// What the rounds of devirtualization and inlining work on.
#[derive(Clone, Copy)]
struct Round<'a> {
    func: FuncId,
    emap: &'a [crate::ir::ConstId],
    tables: &'a [devirt::TableParam],
    candidates: &'a [link::Candidate],
    linked: &'a [LinkedModule],
    name: &'a DiagName,
    /// The dispatch markers of recursive functions a table can hold.
    groups: &'a BTreeMap<FuncId, FuncId>,
    /// The enter markers of recursive functions.
    enters: &'a BTreeMap<FuncId, FuncId>,
    /// How recursive functions pass a function pointer that differs between their activations.
    passing: &'a recursion::Passing,
    /// The words of the functions whose address is taken.
    words: &'a devirt::FunctionWords,
    /// The function constants as SCCP sees them (devirtualization asks SCCP what they decide of a
    /// call through a pointer).
    fcs: &'a HashMap<GlobalId, sccp::FcState>,
}

/// Inline and devirtualize `body`, the entry's body with new copies of recursive functions, as the
/// first rounds did the entry's own.
fn reinline(
    body: Body,
    parts: &mut ModuleParts,
    stubs: &mut Stubs,
    r: &Round<'_>,
    m: &mut Meter,
) -> Result<Body, Error> {
    let body = inlined_again(body, parts, r, m)?;
    inline_rounds(body, parts, stubs, r, m)
}

/// `body`, the entry's now, with its calls inlined.
fn inlined_again(
    body: Body,
    parts: &mut ModuleParts,
    r: &Round<'_>,
    m: &mut Meter,
) -> Result<Body, Error> {
    parts
        .funcs
        .get_mut(r.func)
        .ok_or_else(|| invariant("entry out of range"))?
        .set_body(body, m);
    inlined_entry(parts, r.func, r.emap, m)
}

/// The body of entry `func` with its calls inlined, erased by `emap`.
fn inlined_entry(
    parts: &mut ModuleParts,
    func: FuncId,
    emap: &[crate::ir::ConstId],
    m: &mut Meter,
) -> Result<Body, Error> {
    let inlined = inline::inline(
        &parts.funcs,
        (&parts.types, &parts.symbols),
        &mut parts.consts,
        func,
        m,
    )?;
    erased_entry(parts, func, inlined, emap, m)
}

/// Devirtualize the inlined, erased entry `body`, inline the direct calls that makes, and repeat
/// until a round makes none, each round over the body whose members of struct values are read as
/// the values inserted ([`members`]). Returns the body.
///
/// Each round's new calls lie in code the round before inlined, so a chain of rounds longer than
/// the module's defined functions calls some function from within its own inlined body: a round
/// past that count is `Recursion`, located at a call it made, naming the callee.
fn inline_rounds(
    body: Body,
    parts: &mut ModuleParts,
    stubs: &mut Stubs,
    r: &Round<'_>,
    m: &mut Meter,
) -> Result<Body, Error> {
    let defined = parts.funcs.values().filter(|f| f.body.is_some()).count();
    let params = entry_params(parts, r.func)?.to_vec();
    let cx = devirt::Cx {
        tables: r.tables,
        candidates: r.candidates,
        linked: r.linked,
        params: &params,
        groups: r.groups,
        enters: r.enters,
        passing: r.passing,
        words: r.words,
        fcs: r.fcs,
        name: r.name,
    };
    let body = held_functions(body, parts, (&params, r.words), m)?;
    let mut body = members::read(body, parts, &params, r.tables, m)?;
    let mut rounds = 0usize;
    while let Some(pass) = devirt::pass(&body, parts, stubs, &cx, m)? {
        // Each body a round replaces is freed as the round makes its successor.
        body.release(m);
        body = pass.body;
        if !pass.calls {
            if pass.passes {
                continue;
            }
            break;
        }
        rounds += 1;
        if rounds > defined {
            return Err(recursion(&body, parts, r.name));
        }
        body = inlined_again(body, parts, r, m)?;
        body = held_functions(body, parts, (&params, r.words), m)?;
        body = members::read(body, parts, &params, r.tables, m)?;
    }
    Ok(body)
}

/// `body` with its thread memory read as values ([`forward`]) where the program takes the address of
/// a function of its own, or compares pointers that can be a table's entries: a function pointer it
/// keeps in a variable, as every one is in a library compiled without optimization, is
/// devirtualized as the function stored there.
fn held_functions(
    body: Body,
    parts: &mut ModuleParts,
    (params, words): (&[crate::ir::TypeId], &devirt::FunctionWords),
    m: &mut Meter,
) -> Result<Body, Error> {
    let held = promote::has_memory(&body)
        && (words.taken() || function_memory::compares(&body, parts, params, words.any(), m)?);
    if !held {
        return Ok(body);
    }
    Ok(forward::forward(body, parts, params, m)?.0)
}

/// The parameters among `tables` that `body` uses for nothing but their words and their address:
/// one that anything else uses keeps its role.
fn read_as_words(
    body: &Body,
    tables: &[devirt::TableParam],
    m: &mut Meter,
) -> Result<Vec<u32>, Error> {
    let mut rewritten = Vec::new();
    for t in tables {
        let arg = Value::Arg(crate::ir::ArgIdx::new(t.arg));
        let mut words_only = true;
        for inst in body.insts.values() {
            m.tick(1)?;
            let uses = |v: Value| v == arg;
            let word_use = match &inst.kind {
                InstKind::Load { ptr, .. } => *ptr == arg,
                InstKind::Gep { base, indices, .. } => {
                    *base == arg && !indices.iter().copied().any(uses)
                }
                // Its resource ID, and the same eight bytes stored.
                InstKind::Cast {
                    op: CastOp::PtrToInt,
                    ..
                }
                | InstKind::Store { .. } => true,
                _ => false,
            };
            let mut named = false;
            inst.kind.for_each_value(|v| named |= uses(v));
            if named && !word_use {
                words_only = false;
                break;
            }
        }
        if words_only {
            rewritten.push(t.arg);
        }
    }
    Ok(rewritten)
}

/// `Recursion` at the first direct call to a defined function left in `body`, naming its callee.
fn recursion(body: &Body, parts: &ModuleParts, name: &DiagName) -> Error {
    for (b, block) in body.blocks.iter() {
        for i in block.inst_ids() {
            let Some(InstKind::Call(call)) = body.insts.get(i).map(|i| &i.kind) else {
                continue;
            };
            let Callee::Direct(f) = call.callee else {
                continue;
            };
            let Some(func) = parts.funcs.get(f).filter(|f| f.body.is_some()) else {
                continue;
            };
            let callee = parts.symbols.get(func.name).unwrap_or(b"?");
            return Unsupported::not_implemented(Feature::Recursion)
                .naming(DiagName::new(String::from_utf8_lossy(callee)))
                .at(Location::function(
                    name.clone(),
                    Some(b.raw()),
                    Some(i.raw()),
                ))
                .into();
        }
    }
    Unsupported::not_implemented(Feature::Recursion)
        .at(Location::function(name.clone(), None, None))
        .into()
}

/// The integer each of `globals` holds once `constants` are bound and the static initializers
/// have run, without canonicalizing any function body: how a metadata integer or predicate that the
/// ABI states as a global ([`crate::abi::AbiInt::Global`], [`crate::abi::Predicate`]) resolves for
/// one pipeline, as step 8 resolves it.
///
/// `module` is consumed: the initializers' stores are folded into it, as [`specialize`] folds
/// them. `constants` are checked against the declarations as [`specialize`] checks them (an
/// undeclared index or a value of another type is `InvalidRequest`). With no `globals` the
/// static initializers are not run: only the constants are checked.
///
/// A `half` or `float` global, the predicate of a function constant of that type, answers its
/// truth as the predicate gates: 1 where its bits are not all zero (`-0.0` and a NaN included), 0
/// where they are or the constant is unsupplied.
///
/// Each entry of the result answers the global at the same position: `NeedsInput
/// (FunctionConstant)` when it is computed from an unsupplied constant, and
/// `Unsupported{StaticInitializer}` when it holds neither an integer nor such a predicate or is
/// computed through arithmetic the interpreter does not evaluate (a maths function). Such an
/// operation leaves unknown only the globals it reaches, and an initializer the interpreter cannot
/// follow (a branch on its result) those it stores to: a global computed without either still
/// resolves.
pub fn static_values(
    module: Module,
    abi: &AirAbi,
    constants: &BTreeMap<u32, ConstValue>,
    globals: &[GlobalId],
    m: &mut Meter,
) -> Result<Vec<Result<u64, Error>>, Error> {
    let (pending, mut fcs) = fc::check(&module, abi, constants, m)?;
    if globals.is_empty() {
        return Ok(Vec::new());
    }
    let mut parts = module.into_parts();
    fc::bind(
        &parts.types,
        &mut parts.consts,
        &mut parts.globals,
        &pending,
        m,
    )?;
    let mut evaluated = static_init::evaluate(&mut parts, &fcs, m)?;
    evaluated.derive(&mut fcs, m)?;
    let values = interface::Values {
        types: &parts.types,
        globals: &parts.globals,
        consts: &parts.consts,
        fcs: &fcs,
        evaluated: &evaluated,
        buffers: interface::BUFFERS,
    };
    Ok(globals.iter().map(|&g| values.static_value(g)).collect())
}

/// A post-tessellation entry's control-point inputs: each one's parameter and control-point
/// function.
fn control_points(ep: &EntryPoint) -> Vec<(u32, FuncId)> {
    if !matches!(ep.stage, Stage::Vertex { patch: Some(_) }) {
        return Vec::new();
    }
    ep.params
        .iter()
        .filter_map(|p| match &p.role {
            ParamRole::PatchInput(PatchInput::ControlPoints { function, .. }) => {
                function.map(|f| (p.param, f))
            }
            _ => None,
        })
        .collect()
}

/// Renumber each control-point input's function to the pruned module. A function pruning dropped
/// is one the body never calls, and the post-check lets the input reach nothing but its
/// function's calls, so no instruction reads the input: its binding goes with the function, as a
/// gated-off parameter's does (the parameter stays, known unused).
fn remap_control_points(ep: &mut EntryPoint, fmap: &[Option<FuncId>]) {
    ep.params.retain_mut(|p| {
        let ParamRole::PatchInput(PatchInput::ControlPoints { function, .. }) = &mut p.role else {
            return true;
        };
        *function = function.and_then(|f| fmap.get(f.index()).copied().flatten());
        function.is_some()
    });
}

/// The control-point input (a parameter of `control_points`) that instruction `kind` uses other
/// than as the pointer of a call to that input's own function.
fn stray_control_point_use(kind: &InstKind, control_points: &[(u32, FuncId)]) -> Option<u32> {
    let input = |v: Value| match v {
        Value::Arg(a) if control_points.iter().any(|(p, _)| *p == a.raw()) => Some(a.raw()),
        _ => None,
    };
    if let InstKind::Call(call) = kind {
        if let (Callee::Direct(f), [index, Value::Arg(a)]) = (&call.callee, call.args.as_ref()) {
            if control_points.contains(&(a.raw(), *f)) {
                return input(*index);
            }
        }
    }
    let mut found = None;
    kind.for_each_value(|v| {
        if found.is_none() {
            found = input(v);
        }
    });
    found
}

fn diag_name(module: &Module, f: FuncId) -> DiagName {
    let bytes = module
        .func(f)
        .and_then(|f| module.symbols().get(f.name))
        .unwrap_or(b"?");
    DiagName::new(String::from_utf8_lossy(bytes))
}

/// The entry point named `entry`.
pub fn select<'a>(module: &Module, abi: &'a AirAbi, entry: &str) -> Result<&'a EntryPoint, Error> {
    let mut found = abi.entries.iter().filter(|e| {
        module
            .func(e.func)
            .and_then(|f| module.symbols().get(f.name))
            == Some(entry.as_bytes())
    });
    let first = found.next();
    match (first, found.next()) {
        (Some(ep), None) => Ok(ep),
        (Some(_), Some(_)) => Err(Error::InvalidRequest(RequestError::AmbiguousEntry {
            requested: DiagName::new(entry),
        })),
        (None, _) => Err(Error::InvalidRequest(RequestError::EntryNotFound {
            requested: DiagName::new(entry),
            available: u32::try_from(abi.entries.len()).unwrap_or(u32::MAX),
        })),
    }
}

/// Each refusal carries the call's location in the inlined body (the entry's function, block, and
/// instruction) and names its callee's symbol where it has one. A call whose immediates are still
/// not constants (`Callee::Unbound`) is `InvalidInput(Intrinsic(ImmediateNotConstant))`. Indirect calls devirtualization
/// left (a function pointer loaded from memory or computed, a table that is no entry parameter),
/// calls to functions this module does not define (linking), and unknown intrinsics of a typed
/// family (`intrinsics::undecoded_feature`) are refused as their features, not implemented yet;
/// any other unknown intrinsic is `UnknownIntrinsic`. A call to a visible-function reference that
/// linking did not resolve is refused by the stub's state: `NeedsInput(LinkedFunction)` when no
/// linked function has its name, else the reason the linked function of that name cannot resolve it
/// (a typed `Unsupported` is refused at the call). The declarations devirtualization calls in place
/// of a table candidate that cannot be imported, or of a table call no candidate answers, or before
/// a function pointer's use as a value, are refused the same way. Any other declaration is a
/// function of a dynamic library: `Linking`, not implemented. A call through a function's constant
/// address at another function type is classified by that function: defined (or a stub linking
/// resolved), `InvalidInput(Canon(CallTypeMismatch))` when its arguments differ in count or shape
/// from the function's parameters, since nothing binds them, else a `DirectCall` the inliner cannot
/// take; an intrinsic, a signature mismatch; any other declaration, as a direct call to it. A
/// post-tessellation entry's control-point input may be only the pointer of a call to its own
/// function, the one call to a declaration kept; any other use is `Tessellation` at the input.
fn post_check(
    body: &Body,
    parts: &ModuleParts,
    stubs: &Stubs,
    name: &DiagName,
    control_points: &[(u32, FuncId)],
    m: &mut Meter,
) -> Result<(), Error> {
    if stubs.imports_variables() || stubs.unresolved() {
        rewrite::scoped(m, |m, held| unresolved_names(body, parts, stubs, m, held))?;
    }
    for (b, block) in body.blocks.iter() {
        for i in block.inst_ids() {
            m.tick(1)?;
            let Some(kind) = body.insts.get(i).map(|i| &i.kind) else {
                continue;
            };
            // Metal reads a control-point input only through its function: any other use, whether
            // or not the body also calls the function, is refused at the input.
            if let Some(arg) = stray_control_point_use(kind, control_points) {
                let at = Location::metadata(Some(name.clone()), Some(arg), None);
                return Err(Unsupported::not_implemented(Feature::Tessellation)
                    .at(at)
                    .into());
            }
            let InstKind::Call(call) = kind else {
                continue;
            };
            let at = Location::function(name.clone(), Some(b.raw()), Some(i.raw()));
            let symbol = |f: FuncId| {
                parts
                    .funcs
                    .get(f)
                    .and_then(|f| parts.symbols.get(f.name))
                    .unwrap_or(b"?")
            };
            let section = |f: FuncId| match parts.funcs.get(f).and_then(|f| f.section) {
                Some(crate::ir::Section::Other(s)) => parts.symbols.get(s),
                _ => None,
            };
            let diag = |bytes: &[u8]| DiagName::new(String::from_utf8_lossy(bytes));
            // A call to the declaration `f` this module does not define.
            let undefined =
                |f: FuncId| -> Result<Unsupported, Error> {
                    match stubs.get(f) {
                        Some(Stub::Missing(s)) => {
                            Err(Error::NeedsInput(MissingInput::LinkedFunction {
                                symbol: diag(&s.0),
                            }))
                        }
                        Some(Stub::Refused(Error::Unsupported(u))) => Ok(u.clone()),
                        Some(Stub::Refused(e)) => Err(e.clone()),
                        Some(Stub::Resolved { .. }) => {
                            Err(invariant("a call to a resolved stub survived linking"))
                        }
                        // A dynamic-library import, or a declaration no library can define: an
                        // unknown member of a family of Metal's runtime-library routines, which
                        // Metal supplies, is refused as its family, and any other needs linking.
                        None => match stubs.import_refusal(Item::Func(f), symbol(f)) {
                            Some(e) => Err(e),
                            None if intrinsics::is_routine_family(symbol(f)) => {
                                Ok(Unsupported::not_implemented(Feature::UnknownIntrinsic)
                                    .naming(diag(symbol(f))))
                            }
                            None if crate::tensor_ops::in_family(symbol(f), section(f)) => {
                                Ok(Unsupported::not_implemented(Feature::Tensors)
                                    .naming(diag(symbol(f))))
                            }
                            None => Ok(Unsupported::not_implemented(Feature::Linking)
                                .naming(diag(symbol(f)))),
                        },
                    }
                };
            let refusal = match call.callee {
                Callee::Air { .. } | Callee::Llvm { .. } => continue,
                // An immediate that inlining and constant propagation did not make a constant.
                Callee::Unbound { .. } => {
                    let kind = InputErrorKind::Intrinsic(IntrinsicError::ImmediateNotConstant);
                    return Err(InputError::new(kind, at).into());
                }
                // The decoder keeps a call through a function's own constant address indirect when
                // the call's function type is not the function's (`bitcode::function`): its callee
                // is still that one function, so it is classified by the function, not as dynamic.
                Callee::Indirect { callee, fn_ty } => {
                    match constant_callee(callee, &parts.consts) {
                        Some(f) => {
                            let target = stubs.target(f);
                            match parts.funcs.get(target) {
                                // A defined function called at another type whose arguments the
                                // parameters cannot receive: no rule binds them
                                // (`CanonError::CallTypeMismatch`).
                                Some(func)
                                    if func.body.is_some()
                                        && arguments_mismatch(&parts.types, fn_ty, func.ty, m)? =>
                                {
                                    let kind = InputErrorKind::Canon(CanonError::CallTypeMismatch);
                                    return Err(InputError::new(kind, at).into());
                                }
                                // Otherwise (another return type, identically shaped structs
                                // of other names, a variadic type) the inliner cannot take it,
                                // as linking does not resolve a reference of another isomorphic
                                // type.
                                Some(func) if func.body.is_some() => {
                                    Unsupported::not_implemented(Feature::DirectCall)
                                        .naming(diag(symbol(target)))
                                }
                                // An intrinsic called at a type other than its declaration's.
                                _ if intrinsics::is_intrinsic_name(symbol(f)) => {
                                    let kind = InputErrorKind::Intrinsic(
                                        IntrinsicError::SignatureMismatch,
                                    );
                                    return Err(InputError::new(kind, at).into());
                                }
                                _ => undefined(f)?,
                            }
                        }
                        None => match parts.consts.inline_asm(callee) {
                            Some(asm) => Unsupported::not_implemented(Feature::InlineAsm)
                                .naming(DiagName::new(asm.spelling())),
                            None => Unsupported::not_implemented(Feature::DynamicCall),
                        },
                    }
                }
                Callee::Direct(f) => match parts.funcs.get(f) {
                    Some(callee) if callee.body.is_some() => {
                        return Err(invariant("a call to a defined function survived inlining"));
                    }
                    // A control-point fetch: its pointer operand must be the entry's control-point
                    // input of that function (a pointer the body computes is not a patch).
                    _ if control_points.iter().any(|(_, cp)| *cp == f) => {
                        let fetch = matches!(call.args.as_ref(), [_, Value::Arg(a)]
                            if control_points.contains(&(a.raw(), f)));
                        if fetch {
                            continue;
                        }
                        Unsupported::not_implemented(Feature::Tessellation).naming(diag(symbol(f)))
                    }
                    _ => undefined(f)?,
                },
                Callee::UnknownIntrinsic(f) => {
                    let intrinsic = symbol(f);
                    let feature = intrinsics::undecoded_feature(intrinsic)
                        .unwrap_or(Feature::UnknownIntrinsic);
                    Unsupported::not_implemented(feature).naming(diag(intrinsic))
                }
            };
            return Err(refusal.at(at).into());
        }
    }
    Ok(())
}

/// The metadata list of the constants that take their values from outside a module, for error
/// locations.
const EXTERNAL: &str = "air.external_initializations";

/// The refusal of a function of the module `abi` describes that `reaches` one of its constants
/// that take their values from outside it, naming the first.
fn external(abi: &AirAbi, reaches: impl Fn(GlobalId) -> bool) -> Option<Unsupported> {
    let read = abi
        .external_initializations
        .iter()
        .find(|e| reaches(e.global))?;
    let refusal = Unsupported::not_implemented(Feature::ExternalInitialization);
    Some(refusal.naming(read.name.clone()))
}

/// Refuse the first use in `body` of a name nothing resolved: a variable import that is still a
/// declaration, as no dynamic library supplied it, and a program-scope constant that holds the
/// address of a visible function no linked function resolves, as Metal refuses the pipeline.
fn unresolved_names(
    body: &Body,
    parts: &ModuleParts,
    stubs: &Stubs,
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    let mut seen = BTreeSet::new();
    // Each constant, and whether it lies in a global's initializer.
    let mut stack = Vec::new();
    for inst in body.insts.values() {
        m.tick(1)?;
        inst.kind.for_each_value(|v| {
            if let Value::Const(c) = v {
                stack.push((c, false));
            }
        });
        while let Some((c, held_by_global)) = stack.pop() {
            m.tick(1)?;
            if !seen.insert((c, held_by_global)) {
                continue;
            }
            let Some(k) = parts.consts.get(c) else {
                continue;
            };
            hold(
                m,
                held,
                std::mem::size_of::<(crate::ir::ConstId, bool)>() * (k.value.children().len() + 3),
            )?;
            if let (Const::FuncAddr(f), true) = (&k.value, held_by_global) {
                if let Some(e) = stubs.refusal(*f) {
                    return Err(e);
                }
            }
            if let Const::GlobalAddr(g) = k.value {
                let declared = parts.globals.get(g).filter(|g| g.init.is_none());
                if let Some(global) = declared {
                    let name = parts.symbols.get(global.name).unwrap_or(b"?");
                    if let Some(e) = stubs.import_refusal(Item::Global(g), name) {
                        return Err(e);
                    }
                }
                let constant = parts.globals.get(g).filter(|g| g.constant);
                stack.extend(constant.and_then(|g| g.init).map(|c| (c, true)));
            }
            stack.extend(k.value.children().iter().map(|&c| (c, held_by_global)));
        }
    }
    Ok(())
}

/// Whether a call at function type `call` passes arguments that a function of type `def` cannot
/// receive: another parameter count, or a parameter whose type differs in shape (identified structs
/// matched by body, as linking matches them, `renumber::isomorphism`). Such a call binds no
/// argument to any parameter (`CanonError::CallTypeMismatch`). A call that differs only in its
/// return type or in the names of identically shaped structs passes every argument as a parameter
/// receives it, and a variadic type on either side is a variadic call: none of these is a mismatch.
fn arguments_mismatch(
    types: &TypeTable,
    call: TypeId,
    def: TypeId,
    m: &mut Meter,
) -> Result<bool, Error> {
    let params = |t: TypeId| match types.get(t) {
        Some(Type::Function { params, vararg, .. }) => Ok((params, *vararg)),
        _ => Err(invariant("a call's function type is not a function type")),
    };
    let ((call, call_vararg), (def, def_vararg)) = (params(call)?, params(def)?);
    if call_vararg || def_vararg {
        return Ok(false);
    }
    if call.len() != def.len() {
        return Ok(true);
    }
    for (&a, &b) in call.iter().zip(def.iter()) {
        if renumber::isomorphism((types, types), (a, b), |_| None, m)?.is_none() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The function whose constant address `callee` is, if it is one.
fn constant_callee(callee: Value, consts: &ConstTable) -> Option<FuncId> {
    match callee {
        Value::Const(c) => match consts.get(c).map(|k| &k.value) {
            Some(Const::FuncAddr(f)) => Some(*f),
            _ => None,
        },
        Value::Arg(_) | Value::Inst(_) => None,
    }
}
