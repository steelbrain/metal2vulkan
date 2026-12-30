//! What a function reads and writes through anything but its bound slots, decided from the
//! specialized entry's AIR and its memory plan: `StageInterface::reads_unbound_resources`,
//! `StageInterface::writes_unbound_resources`, `StageInterface::unbound_storage_textures` and
//! `StageInterface::writes_unbound_textures`.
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
//! command buffer's operations and the other ray tracing operations touch no texture. Of these
//! storage accesses, all but the reads and an atomic load write a texture
//! (`StageInterface::writes_unbound_textures`).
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
pub(super) struct Unbound {
    pub(super) reads: bool,
    pub(super) writes: bool,
    /// Some access through such a texture reaches it through its storage image.
    pub(super) storage_textures: bool,
    /// Some access writes such a texture.
    pub(super) texture_writes: bool,
    /// Some operation takes a resource's handle or a buffer pointer that may come from something
    /// other than a bound slot, for any use (see the module).
    pub(super) handles: bool,
}

impl Unbound {
    const ALL: Unbound = Unbound {
        reads: true,
        writes: true,
        storage_textures: true,
        texture_writes: true,
        handles: true,
    };

    fn add(&mut self, reads: bool, writes: bool) {
        self.reads |= reads;
        self.writes |= writes;
    }
}

/// What entry `e` reads and writes through anything but its bound slots (see the module).
pub(super) fn unbound(e: &air::Entry, memory: &MemoryPlan) -> Unbound {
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
                            let stores = writes && t.op != TexOp::Atomic(AtomicOp::Load);
                            out.texture_writes |= handle && stores;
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
                        LlvmIntrinsic::Memcpy { .. } => {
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

#[cfg(test)]
mod tests {
    use super::unbound;
    use crate::air::ir::{Callee, InstKind, Module};
    use crate::air::Entry;
    use crate::library::FunctionConstantValues;
    use crate::memory::plan::analyze_memory;
    use crate::pipeline::compile::LinkedSource;
    use crate::pipeline::testing::{llvm_assemble_text, meter, profile, specialized_entry};
    use std::sync::Arc;

    /// Kernel `k` with `body`. `%r` is an argument buffer whose struct declares an
    /// `access::read_write` texture and a `device uint *`; `%s` is an `access::read_write` texture
    /// at texture index 0. The body finds the handle in `%t`, the address in `%p`, the thread's
    /// position in `%i` and in `%at`, and the neutral sampler in `%n`. The visible functions
    /// `writer` and `reader` take a texture and a position: one writes a texel, one reads it.
    fn text(body: &str) -> String {
        format!(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.T = type {{ ptr addrspace(1) }}
%struct.Both = type {{ %struct.T, ptr addrspace(1) }}

define void @k(ptr addrspace(2) %r, ptr addrspace(1) %s, i32 %i) {{
entry:
  %pt = getelementptr inbounds %struct.Both, ptr addrspace(2) %r, i64 0, i32 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %pp = getelementptr inbounds %struct.Both, ptr addrspace(2) %r, i64 0, i32 1
  %p = load ptr addrspace(1), ptr addrspace(2) %pp, align 8
  %n = tail call ptr addrspace(2) @air.get_read_sampler()
  %at = insertelement <2 x i32> zeroinitializer, i32 %i, i64 0
{body}  ret void
}}

define void @writer(ptr addrspace(1) %t, <2 x i32> %at) {{
  tail call void @air.write_texture_2d.u.v4i32(ptr addrspace(1) %t, <2 x i32> %at, <4 x i32> zeroinitializer, i32 0, i32 3)
  ret void
}}

define void @reader(ptr addrspace(1) %t, <2 x i32> %at) {{
  %n = tail call ptr addrspace(2) @air.get_read_sampler()
  %v = tail call {{ <4 x i32>, i8 }} @air.read_texture_2d.u.v4i32(ptr addrspace(1) %t, ptr addrspace(2) %n, <2 x i32> %at, <2 x i32> zeroinitializer, i32 0, i32 3)
  ret void
}}

declare ptr addrspace(2) @air.get_read_sampler()
declare {{ <4 x i32>, i8 }} @air.read_texture_2d.u.v4i32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare void @air.write_texture_2d.u.v4i32(ptr addrspace(1), <2 x i32>, <4 x i32>, i32, i32)
declare <4 x i32> @air.atomic_fetch_max_explicit_texture_2d.u.v4i32(ptr addrspace(1), <2 x i32>, <2 x i32>, <4 x i32>, i32, i32)
declare <4 x i32> @air.atomic_load_explicit_texture_2d.u.v4i32(ptr addrspace(1), <2 x i32>, <2 x i32>, i32, i32)
declare void @writer.MTL_VISIBLE_FN_REF(ptr addrspace(1), <2 x i32>) section "air.externally_defined"
declare void @reader.MTL_VISIBLE_FN_REF(ptr addrspace(1), <2 x i32>) section "air.externally_defined"

!air.kernel = !{{!0}}
!air.visible = !{{!1, !2}}
!air.visible_function_references = !{{!3, !4}}
!air.version = !{{!20}}
!air.language_version = !{{!21}}
!0 = !{{ptr @k, !5, !6}}
!1 = !{{ptr @writer, !5, !13}}
!2 = !{{ptr @reader, !5, !13}}
!3 = !{{!"air.visible_function_reference", ptr @writer.MTL_VISIBLE_FN_REF, !"writer"}}
!4 = !{{!"air.visible_function_reference", ptr @reader.MTL_VISIBLE_FN_REF, !"reader"}}
!5 = !{{}}
!6 = !{{!7, !8, !9}}
!7 = !{{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !10, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Both", !"air.arg_name", !"r"}}
!8 = !{{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<uint, read_write>", !"air.arg_name", !"s"}}
!9 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}}
!10 = !{{i32 0, i32 8, i32 0, !"texture2d<uint, read_write>", !"t", !"air.indirect_argument", !11, i32 8, i32 8, i32 0, !"uint", !"p", !"air.indirect_argument", !12}}
!11 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<uint, read_write>", !"air.arg_name", !"t"}}
!12 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}}
!13 = !{{!14, !15}}
!14 = !{{i32 0, !"air.visible_input", !"air.arg_type_name", !"__metal_texture_2d_t", !"air.arg_name", !"t"}}
!15 = !{{i32 1, !"air.visible_input", !"air.arg_type_name", !"uint2", !"air.arg_name", !"at"}}
!20 = !{{i32 2, i32 8, i32 0}}
!21 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
        )
    }

    /// Stores the first component of the read `%v` through the argument buffer's address.
    const STORES: &str = "  %w = extractvalue { <4 x i32>, i8 } %v, 0\n  %x = extractelement <4 x i32> %w, i64 0\n  store i32 %x, ptr addrspace(1) %p, align 4\n";

    /// A read of the texture `%{t}` into `%v`.
    fn read(t: &str) -> String {
        format!("  %v = tail call {{ <4 x i32>, i8 }} @air.read_texture_2d.u.v4i32(ptr addrspace(1) %{t}, ptr addrspace(2) %n, <2 x i32> %at, <2 x i32> zeroinitializer, i32 0, i32 3)\n")
    }

    /// A write of a texel of the texture `%{t}`.
    fn write(t: &str) -> String {
        format!("  tail call void @air.write_texture_2d.u.v4i32(ptr addrspace(1) %{t}, <2 x i32> %at, <4 x i32> zeroinitializer, i32 0, i32 3)\n")
    }

    /// Kernel `k` of `body` as a compile specializes it, its visible functions linked.
    fn entry(name: &str, body: &str) -> Entry {
        let bc = llvm_assemble_text(&text(body));
        let none = FunctionConstantValues::defaults();
        let linked = ["writer", "reader"].map(|f| LinkedSource::new(f, &bc, &none));
        specialized_entry(&bc, "k", &none, &linked, &mut meter())
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// Whether a function writes a texture through anything but its bound slots is what its body
    /// does, not what its argument buffer declares, which holds an `access::read_write` texture in
    /// every row: a read through that handle writes none, whatever else the kernel writes, nor does
    /// a write of the texture at a slot, a visible function that only reads, or an atomic load. A
    /// write behind a branch does, as do an atomic update and a visible function that writes.
    #[test]
    fn a_texture_is_written_through_a_handle_where_the_body_writes_it() {
        let p = profile("lavapipe").expect("profile");
        let call = |f: &str| {
            format!(
                "  tail call void @{f}.MTL_VISIBLE_FN_REF(ptr addrspace(1) %t, <2 x i32> %at)\n"
            )
        };
        let max = "  %a = tail call <4 x i32> @air.atomic_fetch_max_explicit_texture_2d.u.v4i32(ptr addrspace(1) %t, <2 x i32> %at, <2 x i32> zeroinitializer, <4 x i32> zeroinitializer, i32 0, i32 3)\n";
        let load = "  %a = tail call <4 x i32> @air.atomic_load_explicit_texture_2d.u.v4i32(ptr addrspace(1) %t, <2 x i32> %at, <2 x i32> zeroinitializer, i32 0, i32 3)\n  %b = extractelement <4 x i32> %a, i64 0\n  store i32 %b, ptr addrspace(1) %p, align 4\n";
        let branch = format!(
            "  %c = icmp eq i32 %i, 3\n  br i1 %c, label %then, label %done\nthen:\n{}  br label %done\ndone:\n",
            write("t")
        );
        for (name, body, writes) in [
            ("a read through the handle", read("t") + STORES, false),
            ("a write through the handle", write("t"), true),
            ("a write behind a branch", branch, true),
            ("an atomic update", max.to_owned(), true),
            ("an atomic load", load.to_owned(), false),
            ("a write at a slot", write("s"), false),
            (
                "a read through the handle beside a write at a slot",
                read("t") + STORES + &write("s"),
                false,
            ),
            ("a visible function that writes", call("writer"), true),
            ("a visible function that reads", call("reader"), false),
        ] {
            let e = entry(name, &body);
            let memory = analyze_memory(&e, &p, &mut meter())
                .unwrap_or_else(|e| panic!("{name}: memory: {e}"));
            let u = unbound(&e, &memory);
            assert_eq!(u.texture_writes, writes, "{name}");
            // A write through a handle is one of the wider facts too.
            assert!(!writes || (u.writes && u.storage_textures), "{name}");
        }
    }

    /// A function handed a texture that the entry cannot see into may write it. Specializing
    /// refuses such an entry, so the test makes one of a read: the same call, of a function with
    /// no body.
    #[test]
    fn a_function_with_no_body_may_write_the_texture_it_is_handed() {
        let p = profile("lavapipe").expect("profile");
        let mut e = entry("a read", &(read("t") + STORES));
        let m = &mut meter();
        let memory = analyze_memory(&e, &p, m).expect("memory");
        assert!(!unbound(&e, &memory).texture_writes);
        let mut parts = e.module.into_parts();
        let function = parts.funcs.get_mut(e.func).expect("the kernel");
        let body = Arc::make_mut(function.body.as_mut().expect("a body"));
        let mut changed = 0;
        for inst in body.insts.values_mut() {
            if let InstKind::Call(call) = &mut inst.kind {
                if let Callee::Air { decl, op } = call.callee {
                    if matches!(op, crate::air::intrinsics::AirIntrinsic::Texture(_)) {
                        call.callee = Callee::Direct(decl);
                        changed += 1;
                    }
                }
            }
        }
        assert_eq!(changed, 1);
        e.module = Module::new(parts, m).expect("a module");
        assert!(unbound(&e, &memory).texture_writes);
    }
}
