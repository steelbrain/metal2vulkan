//! What a function reads and writes through anything but its bound slots, decided from the
//! specialized entry's AIR and its memory plan: `StageInterface::reads_unbound_resources`,
//! `StageInterface::writes_unbound_resources`, `StageInterface::unbound_storage_textures` and
//! `StageInterface::handle_image_writes`.
//!
//! A bound slot is what the encoder sets: a buffer, texture or sampler argument, an element of a
//! buffer-table argument, and the words of an argument buffer bound at a buffer index. An access
//! is through something else where the pointer or texture it goes through may come from memory or
//! an integer (a root set holding `Root::Dynamic`: an argument buffer's buffers and textures, an
//! address stored in a buffer, a resource ID, `inttoptr`), or from an intrinsic call
//! (`Root::Call`). Metal requires such resources to be declared with `useResource` or `useHeap`;
//! the runtime orders them by these two facts. The accesses are:
//!
//! - loads, stores and atomics of device and constant memory, and the coherent, simdgroup-matrix,
//!   asynchronous-copy and `llvm.mem*` forms of them;
//! - texture operations that touch texels: samples, gathers, reads and block reads (reads),
//!   writes and imageblock slices (writes), atomics (both). Queries, null tests and fences touch
//!   no texel;
//! - a read of a visible-function table loaded from memory, at its resource ID.
//!
//! Some operations are both, whatever their operands: an indirect command buffer's operations
//! (its records are only reached through an argument buffer), ray tracing, and a call the
//! entry cannot see into (a visible function's, an unknown intrinsic). A call of the entry's
//! control-point function, the declaration a post-tessellation vertex function's patch metadata
//! names (`air.patch_control_point_function`), whose body Metal makes from the vertex descriptor,
//! is neither, and reaches nothing past the slots: it reads the control point's attributes from
//! the stage-in buffers, which are bound vertex-buffer slots.
//!
//! Of the texture operations through such a texture, those that may reach it through its storage
//! image are storage accesses: a write, an atomic, and a read or block read the operation does
//! not declare `access::sample` or `access::read` (one that declares no access counts). An
//! intersection and a call the entry cannot see into are storage accesses too; an indirect
//! command buffer's operations and the other ray tracing operations touch no texture.
//!
//! Of the writes through such a texture, those only the texture's image serves, never its rows
//! (`StageInterface::handle_image_writes`), are an atomic, an imageblock slice write, and a write
//! of a texture that is not a plain 2D one (an array, multisampled, depth, 3D, cube or texture
//! buffer texture). An intersection and a call the entry cannot see into count too.
//!
//! What the function reaches beyond its bound slots, for any use
//! (`StageInterface::reaches_unbound_handles`), is wider than its accesses: an operation of any
//! kind (a query, a null test, a fence, a level-of-detail calculation and a sample's sampler among
//! them, which touch no texel or name the sampler alone) that takes, as an operand, a handle of a
//! class that names a resource or a device or constant pointer that may come from memory, an
//! integer or a call. The read sampler (`air.get_read_sampler`) is the call that names none: its
//! handle is the neutral sampler, the device's own. The classes that name no resource are an
//! asynchronous-copy event, an object function's mesh grid, a mesh function's output and a fragment
//! function's interpolant. Where the memory plan holds no roots for a value, an entry parameter is
//! a bound slot, an instruction's value may come from anywhere, and a constant pointer counts
//! unless it is null, undefined, a global's address or a step from one. An indirect command
//! buffer's operations, ray tracing and a call the entry cannot see into reach beyond the slots,
//! whatever their operands. A runtime frees nothing released while a command buffer of such a
//! function is in flight before that command buffer retires, since it names none of what the
//! command buffer may reach; a command buffer of functions proven to reach nothing more holds back
//! no release past the objects its encoder calls named.

use crate::air;
use crate::air::intrinsics::{
    Access, AccessKind, AirIntrinsic, AtomicOp, FunctionTable, LlvmIntrinsic, SimdMatrix, TexOp,
};
use crate::air::ir::{
    AddrSpace, Callee, CastOp, Const, ConstExpr, ConstId, Inst, InstKind, Type, Value,
};
use crate::memory::plan::MemoryPlan;
use crate::memory::provenance::{HandleClass, Repr, Root};

/// What a function reads and writes through anything but its bound slots (see the module).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Unbound {
    pub(super) reads: bool,
    pub(super) writes: bool,
    /// Some access through such a texture reaches it through its storage image.
    pub(super) storage_textures: bool,
    /// Some operation takes a resource's handle or a buffer pointer that may come from something
    /// other than a bound slot, for any use (see the module).
    pub(super) handles: bool,
    /// Some write through such a texture reaches it through its image alone, never its rows: a
    /// texture atomic, an imageblock slice write, or a write of a texture that is not a plain 2D
    /// one (`StageInterface::handle_image_writes`).
    pub(crate) image_writes: bool,
}

impl Unbound {
    const ALL: Unbound = Unbound {
        reads: true,
        writes: true,
        storage_textures: true,
        handles: true,
        image_writes: true,
    };

    fn add(&mut self, reads: bool, writes: bool) {
        self.reads |= reads;
        self.writes |= writes;
    }
}

/// What entry `e` reads and writes through anything but its bound slots (see the module).
pub(crate) fn unbound(e: &air::Entry, memory: &MemoryPlan) -> Unbound {
    let Some(body) = e.module.func(e.func).and_then(|f| f.body.as_ref()) else {
        return Unbound::default();
    };
    let space = |v: Value| match e
        .module
        .value_ty(e.func, v)
        .map(|t| e.module.types().get(t))
    {
        Some(Some(Type::Ptr { space })) => Some(*space),
        _ => None,
    };
    let buffer = |v: Value| matches!(space(v), Some(AddrSpace::Device | AddrSpace::Constant));
    let texture = |v: Value| {
        matches!(
            memory.repr(v),
            Some(Repr::Handle {
                class: HandleClass::Texture,
                ..
            })
        )
    };
    // A pointer or handle that may come from memory, an integer or an intrinsic call.
    let loaded = |v: Value| {
        memory
            .roots_of(v)
            .is_some_and(|r| r.iter().any(|r| matches!(r, Root::Dynamic | Root::Call(_))))
    };
    let through = |v: Value| buffer(v) && loaded(v);
    // A root that is no bound slot: memory, an integer, or a call other than the read sampler's.
    let unnamed = |r: &Root| match *r {
        Root::Dynamic => true,
        Root::Call(id) => !read_sampler(body.insts.get(id)),
        _ => false,
    };
    // A resource's handle or a buffer pointer that may come from something other than a bound
    // slot. Where the plan holds no roots for it, an entry parameter is a bound slot, a constant
    // counts where it is not a pointer the module states (`named_constant`), and an instruction's
    // value may come from anywhere.
    let reaching = |v: Value| {
        let candidate = match memory.repr(v) {
            Some(Repr::Handle { class, .. }) => names_resource(class),
            _ => buffer(v),
        };
        candidate
            && match (memory.roots_of(v), v) {
                (Some(roots), _) => roots.iter().any(unnamed),
                (None, Value::Arg(_)) => false,
                (None, Value::Const(c)) => !named_constant(e, c),
                (None, Value::Inst(_)) => true,
            }
    };
    let mut out = Unbound::default();
    for inst in body.insts.values() {
        if !out.handles {
            inst.kind.for_each_value(|v| out.handles |= reaching(v));
        }
        match &inst.kind {
            InstKind::Load { ptr, .. } => out.add(through(*ptr), false),
            InstKind::Store { ptr, .. } => out.add(false, through(*ptr)),
            InstKind::AtomicRmw { ptr, .. } | InstKind::CmpXchg { ptr, .. } => {
                let t = through(*ptr);
                out.add(t, t);
            }
            InstKind::Call(call) => {
                let args = &call.args;
                let any = |f: &dyn Fn(Value) -> bool| args.iter().any(|a| f(*a));
                let buffers = any(&through);
                match &call.callee {
                    Callee::Air { op, .. } => match op {
                        AirIntrinsic::Atomic(a) => {
                            out.add(buffers, buffers && a.op != AtomicOp::Load)
                        }
                        AirIntrinsic::Coherent(c) => {
                            let store = c.kind == AccessKind::Store;
                            out.add(buffers && !store, buffers && store);
                        }
                        AirIntrinsic::SimdMatrix(m) => {
                            let store = matches!(
                                m,
                                SimdMatrix::Store8x8 { .. } | SimdMatrix::Store8x8Legacy { .. }
                            );
                            out.add(buffers && !store, buffers && store);
                        }
                        AirIntrinsic::Texture(t) => {
                            let handle = any(&|a| texture(a) && loaded(a));
                            let (reads, writes) = match t.op {
                                TexOp::Write | TexOp::WriteImageblockSlice => (false, true),
                                TexOp::Atomic(_) => (true, true),
                                TexOp::Query(_)
                                | TexOp::IsNull
                                | TexOp::GetNull
                                | TexOp::Fence
                                | TexOp::CalculateLod { .. } => (false, false),
                                TexOp::Sample { .. }
                                | TexOp::SampleGrad { .. }
                                | TexOp::Gather { .. }
                                | TexOp::Read
                                | TexOp::BlockRead => (true, false),
                            };
                            out.add(handle && reads, handle && writes);
                            let storage_read = matches!(t.op, TexOp::Read | TexOp::BlockRead)
                                && !matches!(t.access, Some(Access::Sample | Access::Read));
                            out.storage_textures |= handle && (writes || storage_read);
                            // A write of a plain 2D texture may reach its rows; any other texture
                            // write, and an atomic, reaches the image alone.
                            let image = &t.image;
                            let plain = image.dim == crate::air::intrinsics::ImageDim::D2
                                && !image.array
                                && !image.ms
                                && !image.depth;
                            out.image_writes |= handle
                                && match t.op {
                                    TexOp::Write => !plain,
                                    TexOp::WriteImageblockSlice | TexOp::Atomic(_) => true,
                                    _ => false,
                                };
                        }
                        AirIntrinsic::IndirectCommand(_)
                        | AirIntrinsic::AccelerationStructure(_) => {
                            out.add(true, true);
                            out.handles = true;
                        }
                        // A visible-function table's word, read at the table's resource ID.
                        AirIntrinsic::FunctionTable(FunctionTable::Word) => {
                            out.add(true, false);
                            out.handles = true;
                        }
                        AirIntrinsic::Intersect(_) => out = Unbound::ALL,
                        // An asynchronous copy writes one side and reads the other; any other
                        // intrinsic given such a pointer may only read through it.
                        AirIntrinsic::AsyncCopy(_) => out.add(buffers, buffers),
                        _ => out.add(buffers, false),
                    },
                    Callee::Llvm { op, .. } => match op {
                        LlvmIntrinsic::Memcpy { .. } | LlvmIntrinsic::Memmove { .. } => {
                            let at = |i: usize| args.get(i).is_some_and(|a| through(*a));
                            out.add(at(1), at(0));
                        }
                        LlvmIntrinsic::Memset { .. } => {
                            out.add(false, args.first().is_some_and(|a| through(*a)))
                        }
                        _ => out.add(buffers, buffers),
                    },
                    // The control-point function the patch metadata names: its fetch reads the
                    // control point's attributes from the stage-in buffers, bound vertex-buffer
                    // slots (`lower::tessellation`), and its operands are an index and the
                    // control-point input.
                    Callee::Direct(f) if e.ep.is_control_point_function(*f) => {}
                    Callee::Direct(_)
                    | Callee::Indirect { .. }
                    | Callee::UnknownIntrinsic(_)
                    | Callee::Unbound { .. } => out = Unbound::ALL,
                }
            }
            _ => {}
        }
        if out == Unbound::ALL {
            break;
        }
    }
    out
}

/// Whether `inst` is a call of the read sampler (`air.get_read_sampler`), whose handle is the
/// neutral sampler, the device's own.
fn read_sampler(inst: Option<&Inst>) -> bool {
    inst.is_some_and(|inst| match &inst.kind {
        InstKind::Call(call) => matches!(
            call.callee,
            Callee::Air {
                op: AirIntrinsic::Sampler(_),
                ..
            }
        ),
        _ => false,
    })
}

/// Whether a handle of `class` names a resource a runtime frees: not an asynchronous-copy event,
/// an object function's mesh grid, a mesh function's output or a fragment function's interpolant.
fn names_resource(class: HandleClass) -> bool {
    !matches!(
        class,
        HandleClass::Event | HandleClass::MeshGrid | HandleClass::Mesh | HandleClass::Interpolant
    )
}

/// Whether constant `c` is a pointer the module states: null, undefined, a global's address, or a
/// `getelementptr` or bitcast of one. Any other constant, an address made from an integer among
/// them, may point anywhere.
fn named_constant(e: &air::Entry, mut c: ConstId) -> bool {
    loop {
        match e.module.consts().get(c).map(|k| &k.value) {
            Some(Const::Null | Const::Undef | Const::Poison | Const::GlobalAddr(_)) => return true,
            Some(Const::Expr(ConstExpr::Gep { ops, .. })) => match ops.first() {
                Some(&base) => c = base,
                None => return false,
            },
            Some(Const::Expr(ConstExpr::Cast {
                op: CastOp::Bitcast,
                ops: [base],
            })) => c = *base,
            _ => return false,
        }
    }
}
