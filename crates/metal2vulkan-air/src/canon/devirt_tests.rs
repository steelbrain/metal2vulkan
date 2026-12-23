//! Devirtualization tests over IR built with the typed test builder: calls through visible-function
//! tables and through constant function addresses.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::*;
use crate::abi::{
    AbiInt, Access, AirAbi, ArgTypeInfo, BufferArg, CompileOptions, EntryPoint, IndirectArg,
    Member, MemberKind, ModuleLimits, ObjectArg, ParamBinding, ParamRole, Slot, Stage, StructInfo,
    StructRef, UserKey, VisibleFunction,
};
use crate::bitcode::Decoded;
use crate::budget::{Budget, Meter};
use crate::canon::ConstValue;
use crate::error::RequestError;
use crate::intrinsics::{AirIntrinsic, FunctionTable};
use crate::ir::build::{FunctionBuilder, ModuleBuilder};
use crate::ir::print::print;
use crate::ir::{AddrSpace, Align, BinOp, CastOp, Const, FastMath, IntPredicate};
use crate::ir::{BlockId, InstId, Value};
use crate::metal::DataType;

fn meter() -> Meter {
    Meter::new(&Budget::default())
}

fn abi() -> AirAbi {
    AirAbi {
        air_version: None,
        language: None,
        compile: CompileOptions::default(),
        limits: ModuleLimits::default(),
        entries: Vec::new(),
        function_constants: Vec::new(),
        static_samplers: Vec::new(),
        global_bindings: Vec::new(),
        visible_function_refs: Vec::new(),
        visible_functions: Vec::new(),
        core_image_kernels: Vec::new(),
        linkage_signature: None,
        structs: Vec::new(),
        producer: None,
    }
}

fn slot(index: u32) -> Slot {
    Slot {
        index: AbiInt::Const(index),
        count: AbiInt::Const(1),
    }
}

fn binding(param: u32, role: ParamRole) -> ParamBinding {
    ParamBinding {
        param,
        role,
        unused: false,
        predicate: None,
        ty: ArgTypeInfo::default(),
        name: None,
    }
}

fn out(param: u32) -> ParamBinding {
    binding(
        param,
        ParamRole::Buffer(BufferArg {
            location: slot(0),
            access: Access::ReadWrite,
            space: AddrSpace::Device,
            buffer_size: None,
            layout: None,
            raster_order_group: None,
        }),
    )
}

fn table(param: u32) -> ParamBinding {
    table_at(param, 1)
}

fn table_at(param: u32, index: u32) -> ParamBinding {
    binding(
        param,
        ParamRole::FunctionTable(ObjectArg {
            location: slot(index),
            access: Some(Access::Read),
        }),
    )
}

fn kernel(func: FuncId, params: Vec<ParamBinding>) -> EntryPoint {
    EntryPoint {
        func,
        stage: Stage::Kernel {
            max_total_threads: None,
            work_group_size: None,
        },
        params,
        outputs: Vec::new(),
        name: DiagName::new("k"),
        user_annotation: None,
        mismatched_component_counts: false,
    }
}

fn call(f: &mut FunctionBuilder<'_>, ty: TypeId, callee: Callee, args: &[Value]) -> Value {
    f.push(ty, InstKind::call(callee, args))
}

fn store(f: &mut FunctionBuilder<'_>, val: Value, ptr: Value) {
    f.push_void(InstKind::store(val, ptr, Align::from_bytes(4)));
}

fn arg(i: u32) -> Value {
    Value::Arg(crate::ir::ArgIdx::new(i))
}

fn request() -> SpecRequest {
    SpecRequest {
        call_stack_depth: 1,
        open_cl_mode: false,
        entry: "k".into(),
        constants: BTreeMap::new(),
    }
}

/// `air.get_function_pointer_visible_function_table` declared in `m`.
fn lookup_decl(m: &mut ModuleBuilder) -> FuncId {
    let thread = m.ptr(AddrSpace::Thread);
    let dev = m.ptr(AddrSpace::Device);
    let i32t = m.int(32);
    let ty = m.fn_ty(thread, &[dev, i32t]);
    m.declare("air.get_function_pointer_visible_function_table", ty)
}

fn lookup(f: &mut FunctionBuilder<'_>, decl: FuncId, table: Value, index: Value) -> Value {
    let thread = f.module().ptr(AddrSpace::Thread);
    let op = AirIntrinsic::FunctionTable(FunctionTable::GetFunctionPointer);
    call(f, thread, Callee::Air { decl, op }, &[table, index])
}

/// The kernel `k(device i32* out, table t, i32 tid)`: `*out = t[tid](tid)`, the call behind
/// `br false` when `dead`.
fn table_kernel(dead: bool) -> (Module, AirAbi) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let fty = m.fn_ty(i32t, &[i32t]);
    let decl = lookup_decl(&mut m);
    let no = m.const_int(i1, 0);
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    if dead {
        let (then, done) = (k.block(), k.block());
        k.cond_br(no, then, done);
        k.switch_to(then);
        let fp = lookup(&mut k, decl, arg(1), arg(2));
        let callee = Callee::Indirect {
            callee: fp,
            fn_ty: fty,
        };
        let r = call(&mut k, i32t, callee, &[arg(2)]);
        store(&mut k, r, arg(0));
        k.br(done);
        k.switch_to(done);
    } else {
        let fp = lookup(&mut k, decl, arg(1), arg(2));
        let callee = Callee::Indirect {
            callee: fp,
            fn_ty: fty,
        };
        let r = call(&mut k, i32t, callee, &[arg(2)]);
        store(&mut k, r, arg(0));
    }
    k.ret(None);
    let k = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(k, vec![out(0), table(1)])];
    (module, abi)
}

/// A linked module defining the visible `inc: i32 (i32)` (`x + 1`), `dbl: i32 (i32)` (`x * 2`),
/// and `neg: float (float)`, each a function a table can hold (words 2, 3, 4).
fn candidates() -> LinkedModule {
    let mut m = ModuleBuilder::new();
    let i32t = m.int(32);
    let f32t = m.float();
    let ity = m.fn_ty(i32t, &[i32t]);
    let fty = m.fn_ty(f32t, &[f32t]);
    let one = m.const_int(i32t, 1);
    let two = m.const_int(i32t, 2);
    let mut f = m.define("inc", ity);
    let v = f.bin(BinOp::Add, arg(0), one);
    f.ret(Some(v));
    let inc = f.finish();
    let mut f = m.define("dbl", ity);
    let v = f.bin(BinOp::Mul, arg(0), two);
    f.ret(Some(v));
    let dbl = f.finish();
    let mut f = m.define("neg", fty);
    f.ret(Some(arg(0)));
    let neg = f.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.visible_functions = [(inc, "inc"), (dbl, "dbl"), (neg, "neg")]
        .into_iter()
        .map(|(func, name)| VisibleFunction {
            func,
            params: Vec::new(),
            outputs: Vec::new(),
            stitching: None,
            name: DiagName::new(name),
        })
        .collect();
    LinkedModule {
        functions: ["inc", "dbl", "neg"]
            .into_iter()
            .zip(2..)
            .map(|(name, word)| LinkedName {
                name: name.as_bytes().into(),
                function: name.as_bytes().into(),
                specialized: false,
                constants: BTreeMap::new(),
                handle: Some(word),
                resolves_references: true,
            })
            .collect(),
        code: Ok(Arc::new(Decoded::of(module, abi))),
    }
}

/// Devirtualization charges exactly the body it emits: the join of a table call that returns is a
/// PHI whose incoming list is charged once, by `Body::push_inst` as the PHI is pushed. The first
/// pass interns what the rewrite adds to the module (the word type, the default's zero), so the
/// second, over the same body, charges only its body.
#[test]
fn a_devirtualized_body_is_charged_exactly_its_footprint() {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let ity = m.fn_ty(i32t, &[i32t]);
    let one = m.const_int(i32t, 1);
    let two = m.const_int(i32t, 2);
    let mut f = m.define("inc", ity);
    let v = f.bin(BinOp::Add, arg(0), one);
    f.ret(Some(v));
    let inc = f.finish();
    let mut f = m.define("dbl", ity);
    let v = f.bin(BinOp::Mul, arg(0), two);
    f.ret(Some(v));
    let dbl = f.finish();
    let decl = lookup_decl(&mut m);
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let fp = lookup(&mut k, decl, arg(1), arg(2));
    let callee = Callee::Indirect {
        callee: fp,
        fn_ty: ity,
    };
    let r = call(&mut k, i32t, callee, &[arg(2)]);
    store(&mut k, r, arg(0));
    k.ret(None);
    let k = k.finish();
    let mut parts = m.finish().unwrap().into_parts();
    let body = parts
        .funcs
        .get(k)
        .and_then(|f| f.body.as_deref().cloned())
        .expect("k is defined");
    let candidates = [(2, "inc", inc), (3, "dbl", dbl)].map(|(word, name, f)| link::Candidate {
        word,
        name: name.as_bytes().into(),
        def: Ok(f),
    });
    let tables = [devirt::TableParam { arg: 1 }];
    let params = [dev, dev, i32t];
    let cx = devirt::Cx {
        tables: &tables,
        candidates: &candidates,
        linked: &[],
        params: &params,
        groups: &BTreeMap::new(),
        enters: &BTreeMap::new(),
        words: &devirt::FunctionWords::default(),
        fcs: &std::collections::HashMap::new(),
        name: &DiagName::new("k"),
    };
    let mut stubs = link::Stubs::default();
    let first = devirt::pass(&body, &mut parts, &mut stubs, &cx, &mut meter())
        .unwrap()
        .expect("the table call is rewritten");
    let mut ledger = meter();
    let pass = devirt::pass(&body, &mut parts, &mut stubs, &cx, &mut ledger)
        .unwrap()
        .expect("the table call is rewritten");
    assert_eq!(pass.body, first.body);
    let joins: Vec<usize> = pass
        .body
        .insts
        .values()
        .filter_map(|inst| match &inst.kind {
            InstKind::Phi { incoming, .. } => Some(incoming.len()),
            _ => None,
        })
        .collect();
    assert_eq!(joins, [3], "the join takes both arms and the default");
    assert_eq!(ledger.ledger(), pass.body.footprint() as u64);
}

fn refusal(r: Result<Entry, Error>) -> Unsupported {
    match r {
        Err(Error::Unsupported(u)) => u,
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("specialized"),
    }
}

/// A call through a table is a switch over the candidates of its type, each inlined, with a
/// default; the table is read as a buffer of words.
#[test]
fn a_table_call_is_a_switch_over_the_candidates_of_its_type() {
    let (module, abi) = table_kernel(false);
    let e = specialize_linked(module, &abi, &request(), &[candidates()], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    let switch = text
        .lines()
        .find(|l| l.contains("switch "))
        .unwrap_or_else(|| panic!("no switch:\n{text}"));
    assert!(
        switch.contains(" 2: bb") && switch.contains(" 3: bb"),
        "{switch}"
    );
    assert!(
        !switch.contains(" 4: bb"),
        "another type is no case: {switch}"
    );
    assert!(!text.contains("call "), "every call is inlined:\n{text}");
    assert!(
        text.contains("add i32") && text.contains("mul i32"),
        "{text}"
    );
    assert!(matches!(
        e.ep.params.get(1).map(|p| &p.role),
        Some(ParamRole::Buffer(BufferArg {
            access: Access::Read,
            space: AddrSpace::Device,
            ..
        }))
    ));
}

/// A table call no candidate of its type answers is the empty switch, not a refusal: an entry
/// holds a handle, a handle exists only for a linked function, so with nothing linked the call is
/// unreachable and only the shader's own guards on the table run, as in Metal.
#[test]
fn a_table_call_without_candidates_is_the_empty_switch() {
    let (module, abi) = table_kernel(false);
    let e = specialize_linked(module, &abi, &request(), &[], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    let switch = text
        .lines()
        .find(|l| l.contains("switch "))
        .unwrap_or_else(|| panic!("no switch:\n{text}"));
    assert!(switch.trim().ends_with("[ ]"), "no case: {switch}");
    assert!(
        text.contains("store i32 zeroinitializer"),
        "the default answers: {text}"
    );
    let (module, abi) = table_kernel(true);
    assert!(specialize_linked(module, &abi, &request(), &[], &mut meter()).is_ok());
}

/// A candidate whose module cannot be imported is refused with its reason at a surviving call
/// only.
#[test]
fn an_unimportable_candidate_is_refused_at_a_surviving_call() {
    let broken = || LinkedModule {
        functions: vec![LinkedName {
            name: b"inc".as_slice().into(),
            function: b"inc".as_slice().into(),
            specialized: false,
            constants: BTreeMap::new(),
            handle: Some(2),
            resolves_references: true,
        }],
        code: Err(Unsupported::not_implemented(Feature::Linking).into()),
    };
    let (module, abi) = table_kernel(false);
    let u = refusal(specialize_linked(
        module,
        &abi,
        &request(),
        &[broken()],
        &mut meter(),
    ));
    assert_eq!(u.feature, Feature::Linking);
    assert!(u.location.is_some());
    let (module, abi) = table_kernel(true);
    assert!(specialize_linked(module, &abi, &request(), &[broken()], &mut meter()).is_ok());
}

/// A candidate that is not imported but whose module decoded is a case only of calls of its
/// type: `neg: float (float)` unimportable leaves an `i32 (i32)` call alone, while `dbl: i32
/// (i32)` unimportable is refused with its reason at that call.
#[test]
fn an_unimportable_candidate_of_another_type_is_no_case() {
    let seven = || ConstValue {
        ty: DataType::Int,
        bytes: 7u32.to_le_bytes().into(),
    };
    let with_refused = |name: &str| {
        let mut linked = candidates();
        for f in &mut linked.functions {
            if &*f.name == name.as_bytes() {
                // Its module declares no constant of index 7.
                f.constants.insert(7, seven());
            }
        }
        let (module, abi) = table_kernel(false);
        specialize_linked(module, &abi, &request(), &[linked], &mut meter())
    };
    let e = with_refused("neg").unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(
        text.contains("add i32") && text.contains("mul i32"),
        "{text}"
    );
    let Err(e) = with_refused("dbl") else {
        panic!("specialized");
    };
    assert_eq!(
        e,
        Error::InvalidRequest(RequestError::FunctionConstantIndex { index: 7 })
    );
}

/// A candidate that calls through the table it is given calls itself: recursion, which the entry
/// runs on an explicit call stack, the candidate left in no call.
#[test]
fn a_candidate_calling_through_its_table_recurses_on_a_call_stack() {
    // Candidates: `rec: i32 (i32, ptr addrspace(1))` returning `t[0](x, t)`.
    let mut m = ModuleBuilder::new();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let rty = m.fn_ty(i32t, &[i32t, dev]);
    let decl = lookup_decl(&mut m);
    let zero = m.const_int(i32t, 0);
    let mut f = m.define("rec", rty);
    let fp = lookup(&mut f, decl, arg(1), zero);
    let r = call(
        &mut f,
        i32t,
        Callee::Indirect {
            callee: fp,
            fn_ty: rty,
        },
        &[arg(0), arg(1)],
    );
    f.ret(Some(r));
    let rec = f.finish();
    let lmodule = m.finish().unwrap();
    let mut labi = abi();
    labi.visible_functions = vec![VisibleFunction {
        func: rec,
        params: Vec::new(),
        outputs: Vec::new(),
        stitching: None,
        name: DiagName::new("rec"),
    }];
    let linked = LinkedModule {
        functions: vec![LinkedName {
            name: b"rec".as_slice().into(),
            function: b"rec".as_slice().into(),
            specialized: false,
            constants: BTreeMap::new(),
            handle: Some(2),
            resolves_references: true,
        }],
        code: Ok(Arc::new(Decoded::of(lmodule, labi))),
    };
    // The kernel: `*out = t[tid](tid, t)`.
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let rty = m.fn_ty(i32t, &[i32t, dev]);
    let decl = lookup_decl(&mut m);
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let fp = lookup(&mut k, decl, arg(1), arg(2));
    let r = call(
        &mut k,
        i32t,
        Callee::Indirect {
            callee: fp,
            fn_ty: rty,
        },
        &[arg(2), arg(1)],
    );
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0), table(1)])];
    let e = specialize_linked(module, &abi, &request(), &[linked], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert_eq!(e.module.parts().funcs.len(), 1, "{text}");
    // Metal's byte model at depth 1: one linked function's frame, so one frame.
    assert!(text.contains("= type [1 x "), "{text}");
}

/// The kernel `k(device i32* out, table t, i32 tid)` storing `t[tid]` to `out`, behind `br false`
/// when `dead`.
fn store_kernel(dead: bool) -> (Module, AirAbi) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let decl = lookup_decl(&mut m);
    let no = m.const_int(i1, 0);
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let done = k.block();
    if dead {
        let then = k.block();
        k.cond_br(no, then, done);
        k.switch_to(then);
    }
    let fp = lookup(&mut k, decl, arg(1), arg(2));
    store(&mut k, fp, arg(0));
    k.br(done);
    k.switch_to(done);
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0), table(1)])];
    (module, abi)
}

/// A function pointer stored to memory is a dynamic call the translation does not implement:
/// refused at the store when it survives SCCP (at the refused call just before it, after the
/// four instructions of the word's load), and nothing when constants remove it.
#[test]
fn a_stored_function_pointer_is_a_dynamic_call_only_if_it_survives() {
    let (module, abi) = store_kernel(false);
    let u = refusal(specialize_linked(
        module,
        &abi,
        &request(),
        &[candidates()],
        &mut meter(),
    ));
    assert_eq!(u.feature, Feature::DynamicCall);
    assert_eq!(
        u.location,
        Some(Location::function(DiagName::new("k"), Some(0), Some(4)))
    );
    let (module, abi) = store_kernel(true);
    let e = specialize_linked(module, &abi, &request(), &[candidates()], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(!text.contains("store"), "{text}");
}

/// The kernel `k(device i32* out, table t, i32 tid)`: `*out = p(tid)` for `p` a `phi` of `t[tid]`
/// and a function pointer loaded from `out`, behind `br false` when `dead`.
fn phi_kernel(dead: bool) -> (Module, AirAbi) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let thread = m.ptr(AddrSpace::Thread);
    let fty = m.fn_ty(i32t, &[i32t]);
    let decl = lookup_decl(&mut m);
    let (no, zero) = (m.const_int(i1, 0), m.const_int(i32t, 0));
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let (other, join, done) = (k.block(), k.block(), k.block());
    let here = if dead {
        let start = k.block();
        k.cond_br(no, start, done);
        k.switch_to(start);
        start
    } else {
        BlockId::new(0)
    };
    let fp = lookup(&mut k, decl, arg(1), arg(2));
    let c = k.push(
        i1,
        InstKind::ICmp {
            pred: IntPredicate::Eq,
            a: arg(2),
            b: zero,
        },
    );
    k.cond_br(c, other, join);
    k.switch_to(other);
    let loaded = k.push(thread, InstKind::load(arg(0), Align::from_bytes(8)));
    k.br(join);
    k.switch_to(join);
    let p = k.push(
        thread,
        InstKind::Phi {
            incoming: Box::new([(fp, here), (loaded, other)]),
            fmf: FastMath::NONE,
        },
    );
    let callee = Callee::Indirect {
        callee: p,
        fn_ty: fty,
    };
    let r = call(&mut k, i32t, callee, &[arg(2)]);
    store(&mut k, r, arg(0));
    k.br(done);
    k.switch_to(done);
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0), table(1)])];
    (module, abi)
}

/// A `phi` of a table word and a pointer from memory is no word: the call through it is a
/// dynamic call when it survives (refused first after the block's `phi`), and nothing when
/// constants remove it.
#[test]
fn a_phi_of_a_word_and_a_loaded_pointer_is_a_dynamic_call_only_if_it_survives() {
    let (module, abi) = phi_kernel(false);
    let u = refusal(specialize_linked(
        module,
        &abi,
        &request(),
        &[candidates()],
        &mut meter(),
    ));
    assert_eq!(u.feature, Feature::DynamicCall);
    let (module, abi) = phi_kernel(true);
    assert!(specialize_linked(module, &abi, &request(), &[candidates()], &mut meter()).is_ok());
}

/// The kernel `k(device i32* out, table a, table b, i32 tid)`: `*out = f(g, tid)` for
/// `f = a[0]` of type `i32 (ptr, i32)` and `g = b[tid]`, looked up in that order or (`swapped`)
/// the other.
fn argument_kernel(swapped: bool) -> (Module, AirAbi) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let thread = m.ptr(AddrSpace::Thread);
    let aty = m.fn_ty(i32t, &[thread, i32t]);
    let decl = lookup_decl(&mut m);
    let zero = m.const_int(i32t, 0);
    let kty = m.fn_ty(void, &[dev, dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let (f, g) = if swapped {
        let g = lookup(&mut k, decl, arg(2), arg(3));
        (lookup(&mut k, decl, arg(1), zero), g)
    } else {
        let f = lookup(&mut k, decl, arg(1), zero);
        (f, lookup(&mut k, decl, arg(2), arg(3)))
    };
    let callee = Callee::Indirect {
        callee: f,
        fn_ty: aty,
    };
    let r = call(&mut k, i32t, callee, &[g, arg(3)]);
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0), table_at(1, 1), table_at(2, 2)])];
    (module, abi)
}

/// A linked module defining the visible `is_set: i32 (ptr, i32)`, which compares its function
/// pointer with null, and `inc: i32 (i32)` (words 2 and 3).
fn pointer_candidates() -> LinkedModule {
    let mut m = ModuleBuilder::new();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let thread = m.ptr(AddrSpace::Thread);
    let sty = m.fn_ty(i32t, &[thread, i32t]);
    let ity = m.fn_ty(i32t, &[i32t]);
    let null = m.constant(thread, Const::Null);
    let (one, two) = (m.const_int(i32t, 1), m.const_int(i32t, 2));
    let mut f = m.define("is_set", sty);
    let c = f.push(
        i1,
        InstKind::ICmp {
            pred: IntPredicate::Eq,
            a: arg(0),
            b: Value::Const(null),
        },
    );
    let v = f.push(i32t, InstKind::select(c, one, two));
    f.ret(Some(v));
    let is_set = f.finish();
    let mut f = m.define("inc", ity);
    let v = f.bin(BinOp::Add, arg(0), one);
    f.ret(Some(v));
    let inc = f.finish();
    linked_pair(m.finish().unwrap(), [(is_set, "is_set"), (inc, "inc")])
}

/// `module`'s two visible `functions`, linked as words 2 and 3.
fn linked_pair(module: Module, functions: [(FuncId, &'static str); 2]) -> LinkedModule {
    let mut abi = abi();
    abi.visible_functions = functions
        .into_iter()
        .map(|(func, name)| VisibleFunction {
            func,
            params: Vec::new(),
            outputs: Vec::new(),
            stitching: None,
            name: DiagName::new(name),
        })
        .collect();
    LinkedModule {
        functions: functions
            .into_iter()
            .zip(2..)
            .map(|((_, name), word)| LinkedName {
                name: name.as_bytes().into(),
                function: name.as_bytes().into(),
                specialized: false,
                constants: BTreeMap::new(),
                handle: Some(word),
                resolves_references: true,
            })
            .collect(),
        code: Ok(Arc::new(Decoded::of(module, abi))),
    }
}

/// A function pointer passed as an argument to a call through a table is its word in the function
/// called, whichever of the two lookups comes first: `is_set`'s comparison with null compares the
/// word with 0, and no pointer is left.
#[test]
fn a_function_pointer_argument_is_its_word_in_either_order() {
    for swapped in [false, true] {
        let (module, abi) = argument_kernel(swapped);
        let linked = [pointer_candidates()];
        let e = specialize_linked(module, &abi, &request(), &linked, &mut meter())
            .unwrap_or_else(|e| panic!("{swapped}: {e}"));
        let text = print(&e.module);
        let compared: Vec<&str> = text.lines().filter(|l| l.contains("icmp ")).collect();
        assert!(
            matches!(compared[..], [one] if one.contains("icmp eq %i") && one.ends_with(", i32 0")),
            "{swapped}: {text}"
        );
        assert!(!text.contains("inttoptr"), "{swapped}: {text}");
        let switch = (text.lines().find(|l| l.contains("switch ")))
            .unwrap_or_else(|| panic!("no switch:\n{text}"));
        assert!(
            switch.contains(" 2: bb") && !switch.contains(" 3: bb"),
            "{switch}"
        );
    }
}

/// `size()` and `is_null` alone read words 1 and 0: the table becomes a buffer, and no candidate
/// is needed.
#[test]
fn table_queries_read_words() {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let sty = m.fn_ty(i32t, &[dev]);
    let nty = m.fn_ty(i1, &[dev]);
    let size = m.declare("air.get_size_visible_function_table", sty);
    let null = m.declare("air.is_null_visible_function_table", nty);
    let kty = m.fn_ty(void, &[dev, dev]);
    let mut k = m.define("k", kty);
    let op = AirIntrinsic::FunctionTable;
    let s = call(
        &mut k,
        i32t,
        Callee::Air {
            decl: size,
            op: op(FunctionTable::Size),
        },
        &[arg(1)],
    );
    let n = call(
        &mut k,
        i1,
        Callee::Air {
            decl: null,
            op: op(FunctionTable::IsNull),
        },
        &[arg(1)],
    );
    let wide = k.push(
        i32t,
        InstKind::Cast {
            op: crate::ir::CastOp::ZExt,
            v: n,
        },
    );
    let v = k.bin(BinOp::Add, s, wide);
    store(&mut k, v, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0), table(1)])];
    let e = specialize_linked(module, &abi, &request(), &[], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(!text.contains("visible_function_table"), "{text}");
    assert_eq!(text.matches("load i32").count(), 2, "{text}");
    assert!(matches!(
        e.ep.params.get(1).map(|p| &p.role),
        Some(ParamRole::Buffer(_))
    ));
}

/// The kernel `k(device i32* out, i32 tid)`: `*out = h(&target, tid)`, where `h(fp, x)` returns
/// `fp(x)`; `target` is `f: i32 (i32)`, which with `recurse` returns `h(&f, x)` itself.
fn pointer_kernel(recurse: bool) -> (Module, AirAbi) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let thread = m.ptr(AddrSpace::Thread);
    let fty = m.fn_ty(i32t, &[i32t]);
    let hty = m.fn_ty(i32t, &[thread, i32t]);
    let one = m.const_int(i32t, 1);
    let mut h = m.define("h", hty);
    let r = call(
        &mut h,
        i32t,
        Callee::Indirect {
            callee: arg(0),
            fn_ty: fty,
        },
        &[arg(1)],
    );
    h.ret(Some(r));
    let h = h.finish();
    let mut f = m.define("f", fty);
    let fid = f.id();
    let v = if recurse {
        let faddr = f.module().constant(thread, Const::FuncAddr(fid));
        call(
            &mut f,
            i32t,
            Callee::Direct(h),
            &[Value::Const(faddr), arg(0)],
        )
    } else {
        f.bin(BinOp::Add, arg(0), one)
    };
    f.ret(Some(v));
    let fid = f.finish();
    let faddr = m.constant(thread, Const::FuncAddr(fid));
    let kty = m.fn_ty(void, &[dev, i32t]);
    let mut k = m.define("k", kty);
    let r = call(
        &mut k,
        i32t,
        Callee::Direct(h),
        &[Value::Const(faddr), arg(1)],
    );
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0)])];
    (module, abi)
}

/// A call through a function's constant address at its own type, as a helper taking a function
/// pointer has once inlined, is a direct call and is inlined in turn. One that recurses through
/// its own address, passed to the helper as a value, recurses on a call stack: the helper's call
/// through its parameter may call `f`, whose address is taken, so `f` and the helper are a cycle;
/// the parameter is `f`'s address at every call, so each copy of the helper calls `f` itself.
/// Neither is linked, so the helper does not fold into `f`: two frames of 16 bytes at depth 1, both
/// of which Metal's model holds.
#[test]
fn a_call_through_a_constant_address_is_direct() {
    let (module, abi) = pointer_kernel(false);
    let e = specialize(module, &abi, &request(), &mut meter()).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(!text.contains("call "), "{text}");
    assert!(text.contains("add i32"), "{text}");
    let (module, abi) = pointer_kernel(true);
    let e = specialize(module, &abi, &request(), &mut meter()).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert_eq!(e.module.parts().funcs.len(), 1, "{text}");
    assert!(!text.contains("call "), "{text}");
    assert!(text.contains("= type [2 x "), "{text}");
}

/// The functions `a: i32 (i32)` (`x + 1`) and `b: i32 (i32)` (`x << 1`) of a kernel's own
/// module, neither visible (no table holds them), and their addresses.
fn chosen_functions(m: &mut ModuleBuilder) -> (Value, Value) {
    let i32t = m.int(32);
    let thread = m.ptr(AddrSpace::Thread);
    let fty = m.fn_ty(i32t, &[i32t]);
    let one = m.const_int(i32t, 1);
    let mut a = m.define("a", fty);
    let v = a.bin(BinOp::Add, arg(0), one);
    a.ret(Some(v));
    let a = a.finish();
    let mut b = m.define("b", fty);
    let v = b.bin(BinOp::Shl, arg(0), one);
    b.ret(Some(v));
    let b = b.finish();
    (
        Value::Const(m.constant(thread, Const::FuncAddr(a))),
        Value::Const(m.constant(thread, Const::FuncAddr(b))),
    )
}

/// `tid & 1 != 0` in `k`.
fn odd(k: &mut FunctionBuilder<'_>, tid: Value) -> Value {
    let i1 = k.module().int(1);
    let i32t = k.module().int(32);
    let (zero, one) = (k.module().const_int(i32t, 0), k.module().const_int(i32t, 1));
    let low = k.bin(BinOp::And, tid, one);
    k.push(
        i1,
        InstKind::ICmp {
            pred: IntPredicate::Ne,
            a: low,
            b: zero,
        },
    )
}

fn select(k: &mut FunctionBuilder<'_>, c: Value, t: Value, f: Value) -> Value {
    let thread = k.module().ptr(AddrSpace::Thread);
    k.push(thread, InstKind::select(c, t, f))
}

/// `kernel k(device i32* out, i32 tid)` with `body` computing `*out`.
fn chosen_kernel(
    body: impl FnOnce(&mut FunctionBuilder<'_>, (Value, Value)) -> Value,
) -> (Module, AirAbi) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let funcs = chosen_functions(&mut m);
    let kty = m.fn_ty(void, &[dev, i32t]);
    let mut k = m.define("k", kty);
    let r = body(&mut k, funcs);
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0)])];
    (module, abi)
}

/// A call through `fp`, of type `i32 (i32)`, with `tid`.
fn call_through(k: &mut FunctionBuilder<'_>, fp: Value, tid: Value) -> Value {
    let i32t = k.module().int(32);
    let fty = k.module().fn_ty(i32t, &[i32t]);
    call(
        k,
        i32t,
        Callee::Indirect {
            callee: fp,
            fn_ty: fty,
        },
        &[tid],
    )
}

/// A call through a pointer chosen at run time among functions' addresses (a `select` of two
/// constant addresses, neither a table's entry) calls the function the pointer holds: each
/// address is carried as its function's word, and the call is a switch over the two functions,
/// each inlined (measured Metal's answers). It was the compute function-pointer row's
/// tripwire (`runtime::families::features`), refused as `DynamicCall` before.
#[test]
fn a_pointer_chosen_at_run_time_calls_the_function_it_holds() {
    let (module, abi) = chosen_kernel(|k, (a, b)| {
        let c = odd(k, arg(1));
        let fp = select(k, c, a, b);
        call_through(k, fp, arg(1))
    });
    let e = specialize(module, &abi, &request(), &mut meter()).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(!text.contains("call "), "{text}");
    assert!(text.contains("add i32"), "{text}");
    assert!(text.contains("shl i32"), "{text}");
}

/// A function pointer stored to a thread's memory and loaded back is its word: the store writes
/// the word's 8 bytes and the load reads them back, so a call through the loaded pointer is a
/// switch over the functions whose address is taken at its type.
#[test]
fn a_function_pointer_kept_in_a_thread_s_memory_is_its_word() {
    let (module, abi) = chosen_kernel(|k, (a, b)| {
        let thread = k.module().ptr(AddrSpace::Thread);
        let i32t = k.module().int(32);
        let i64t = k.module().int(64);
        let pair = k.module().array(thread, 2);
        let one = k.module().const_int(i32t, 1);
        let (zero64, one64) = (k.module().const_int(i64t, 0), k.module().const_int(i64t, 1));
        let slots = k.push(
            thread,
            InstKind::Alloca {
                ty: pair,
                count: one,
                align: Align::from_bytes(8),
            },
        );
        let at = |k: &mut FunctionBuilder<'_>, i: Value| {
            k.push(
                thread,
                InstKind::Gep {
                    src_ty: pair,
                    base: slots,
                    indices: Box::new([zero64, i]),
                    inbounds: true,
                },
            )
        };
        let (first, second) = (at(k, zero64), at(k, one64));
        store(k, a, first);
        store(k, b, second);
        let low = k.bin(BinOp::And, arg(1), one);
        let wide = k.push(
            i64t,
            InstKind::Cast {
                op: CastOp::ZExt,
                v: low,
            },
        );
        let slot = at(k, wide);
        let fp = k.push(thread, InstKind::load(slot, Align::from_bytes(8)));
        call_through(k, fp, arg(1))
    });
    let e = specialize(module, &abi, &request(), &mut meter()).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(!text.contains("call "), "{text}");
    assert!(text.contains("store i64"), "{text}");
    assert!(text.contains("load i64"), "{text}");
    assert!(
        text.contains("add i32") && text.contains("shl i32"),
        "{text}"
    );
}

/// Function pointers compared for equality compare their words: a chosen pointer with a
/// function's address leaves no pointer comparison.
#[test]
fn function_pointers_compare_as_their_words() {
    let (module, abi) = chosen_kernel(|k, (a, b)| {
        let i1 = k.module().int(1);
        let i32t = k.module().int(32);
        let c = odd(k, arg(1));
        let fp = select(k, c, a, b);
        let same = k.push(
            i1,
            InstKind::ICmp {
                pred: IntPredicate::Eq,
                a: fp,
                b: a,
            },
        );
        k.push(
            i32t,
            InstKind::Cast {
                op: CastOp::ZExt,
                v: same,
            },
        )
    });
    let e = specialize(module, &abi, &request(), &mut meter()).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(!text.contains("icmp eq ptr"), "{text}");
    assert!(!text.contains("call "), "{text}");
}

/// The address of a visible function no linked function resolves is refused as a call to it
/// is, `NeedsInput(LinkedFunction)`, where it survives, even when nothing calls through it:
/// Metal refuses to make such a pipeline ("unresolved visible function reference").
#[test]
fn an_unresolved_reference_s_address_needs_its_linked_function() {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let thread = m.ptr(AddrSpace::Thread);
    let fty = m.fn_ty(i32t, &[i32t]);
    let (a, _) = chosen_functions(&mut m);
    let stub = m.declare("f.MTL_VISIBLE_FN_REF", fty);
    let f = Value::Const(m.constant(thread, Const::FuncAddr(stub)));
    let kty = m.fn_ty(void, &[dev, i32t]);
    let mut k = m.define("k", kty);
    let c = odd(&mut k, arg(1));
    let fp = select(&mut k, c, a, f);
    let same = k.push(
        i1,
        InstKind::ICmp {
            pred: IntPredicate::Eq,
            a: fp,
            b: a,
        },
    );
    let r = k.push(
        i32t,
        InstKind::Cast {
            op: CastOp::ZExt,
            v: same,
        },
    );
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0)])];
    abi.visible_function_refs = vec![crate::abi::VisibleFunctionRef {
        target: crate::abi::VisibleTarget::Function(stub),
        symbol: crate::abi::VisibleSymbol(b"f".as_slice().into()),
    }];
    match specialize(module, &abi, &request(), &mut meter()) {
        Err(Error::NeedsInput(MissingInput::LinkedFunction { symbol })) => {
            assert_eq!(symbol, DiagName::new("f"));
        }
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("specialized"),
    }
}

/// A pointer loaded from a thread's memory when no function of the call's type has its address
/// taken and no table can hold one holds no function of the stage: the call through it is
/// `DynamicCall` (Metal's answer is no defined one).
#[test]
fn a_loaded_pointer_no_function_can_answer_is_a_dynamic_call() {
    let (module, abi) = chosen_kernel(|k, _| {
        let thread = k.module().ptr(AddrSpace::Thread);
        let i32t = k.module().int(32);
        let one = k.module().const_int(i32t, 1);
        let null = Value::Const(k.module().constant(thread, Const::Null));
        let slot = k.push(
            thread,
            InstKind::Alloca {
                ty: thread,
                count: one,
                align: Align::from_bytes(8),
            },
        );
        store(k, null, slot);
        let fp = k.push(thread, InstKind::load(slot, Align::from_bytes(8)));
        call_through(k, fp, arg(1))
    });
    let u = refusal(specialize(module, &abi, &request(), &mut meter()));
    assert_eq!(u.feature, Feature::DynamicCall);
}

/// `kernel k(device i32* out, i32 tid)`: for an odd `tid`, `*out` is a call with `tid` through
/// `mode == 1 ? &a : &b` ([`chosen_functions`]), `mode` function constant 3. The call is past the
/// entry block, as in a kernel of the corpus that chooses among 162 functions by its constants,
/// behind a null check.
fn constant_chosen_kernel() -> (Module, AirAbi, GlobalId) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let mode = super::tests::fc_global(&mut m, "mode", i32t);
    let mode_addr = m.global_addr(mode);
    let one = m.const_int(i32t, 1);
    let (a, b) = chosen_functions(&mut m);
    let kty = m.fn_ty(void, &[dev, i32t]);
    let mut k = m.define("k", kty);
    let (then, exit) = (k.block(), k.block());
    let v = k.push(i32t, InstKind::load(mode_addr, Align::from_bytes(4)));
    let is = k.push(
        i1,
        InstKind::ICmp {
            pred: IntPredicate::Eq,
            a: v,
            b: one,
        },
    );
    let fp = select(&mut k, is, a, b);
    let c = odd(&mut k, arg(1));
    k.cond_br(c, then, exit);
    k.switch_to(then);
    let r = call_through(&mut k, fp, arg(1));
    store(&mut k, r, arg(0));
    k.br(exit);
    k.switch_to(exit);
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0)])];
    abi.function_constants = vec![super::tests::fc_decl(3, mode, i32t)];
    (module, abi, mode)
}

/// A call through a pointer function constants choose is decided before it becomes a switch: a
/// direct call to the function chosen, the only one inlined, and no switch inlines every function
/// the pointer might be. Supplied as 1, `mode` chooses `a`; unsupplied, the `select` on its
/// undefined comparison takes its false arm, `b`. The corpus's kernel choosing among 162 functions
/// inlined all of them, 2.5 times its memory, where a switch was built.
#[test]
fn a_pointer_function_constants_choose_is_decided_before_its_switch() {
    for supplied in [true, false] {
        let (module, abi, mode) = constant_chosen_kernel();
        let k = abi.entries[0].func;
        let mut parts = module.into_parts();
        let mut m = meter();
        if supplied {
            // As `fc::bind` binds a supplied constant: its value is the global's initializer.
            let i32t = parts.types.intern(Type::Int(32), &mut m).unwrap();
            let one = crate::ir::Constant {
                ty: i32t,
                value: Const::Int(1),
            };
            let one = parts.consts.intern(one, &mut m).unwrap();
            let g = parts.globals.get_mut(mode).expect("mode is a global");
            g.init = Some(one);
            g.externally_initialized = false;
        }
        let fcs = std::collections::HashMap::from([(
            mode,
            sccp::FcState {
                index: sccp::Undefined::Constant(3),
                supplied,
                decl: true,
                partial: false,
            },
        )]);
        let funcs = |name: &[u8]| {
            parts
                .funcs
                .iter()
                .find(|(_, f)| parts.symbols.get(f.name) == Some(name))
                .map(|(id, _)| id)
                .expect("defined")
        };
        let (a, b) = (funcs(b"a"), funcs(b"b"));
        let addressed = BTreeSet::from([a, b]);
        let words = devirt::FunctionWords::new(&parts, &[], &addressed, 2, &mut m).unwrap();
        let params = match parts.funcs.get(k).and_then(|f| parts.types.get(f.ty)) {
            Some(Type::Function { params, .. }) => params.to_vec(),
            _ => panic!("k is a function"),
        };
        let body = parts
            .funcs
            .get(k)
            .and_then(|f| f.body.as_deref().cloned())
            .expect("k is defined");
        let cx = devirt::Cx {
            tables: &[],
            candidates: &[],
            linked: &[],
            params: &params,
            groups: &BTreeMap::new(),
            enters: &BTreeMap::new(),
            words: &words,
            fcs: &fcs,
            name: &DiagName::new("k"),
        };
        let mut stubs = link::Stubs::default();
        let pass = devirt::pass(&body, &mut parts, &mut stubs, &cx, &mut m).unwrap();
        let pass = pass.expect("the call is decided");
        assert!(pass.calls);
        let mut switches = 0;
        let mut direct = Vec::new();
        for inst in pass.body.insts.values() {
            match &inst.kind {
                InstKind::Switch { .. } => switches += 1,
                InstKind::Call(c) => match c.callee {
                    Callee::Direct(f) => direct.push(f),
                    _ => panic!("a call that is not direct"),
                },
                _ => {}
            }
        }
        assert_eq!(
            switches, 0,
            "no switch over the functions the pointer might be"
        );
        let chosen = if supplied { a } else { b };
        assert_eq!(direct, vec![chosen], "the call is the chosen function's");
    }
    // Through the whole specialization: unsupplied, the call is `b`'s (`x << 1`), and `a`'s
    // `x + 1` is not inlined; supplied as 1, the call is `a`'s.
    let (module, abi, _) = constant_chosen_kernel();
    let e = specialize(module, &abi, &request(), &mut meter()).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(text.contains("shl i32"), "{text}");
    assert!(
        !text.contains("add i32") && !text.contains("call "),
        "{text}"
    );
    let (module, abi, _) = constant_chosen_kernel();
    let mut req = request();
    req.constants.insert(
        3,
        ConstValue {
            ty: crate::metal::DataType::Int,
            bytes: 1u32.to_le_bytes().into(),
        },
    );
    let e = specialize(module, &abi, &req, &mut meter()).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(text.contains("add i32"), "{text}");
    assert!(
        !text.contains("shl i32") && !text.contains("call "),
        "{text}"
    );
}

/// Inlining a candidate at every table call is charged like any inlining: over the cap it is
/// `LimitExceeded(InlinedInstructions)`, decided before the body is built.
#[test]
fn inlining_candidates_at_every_table_call_is_capped() {
    // A candidate of 2^16 instructions, called through the table at 40 sites.
    let mut m = ModuleBuilder::new();
    let i32t = m.int(32);
    let ity = m.fn_ty(i32t, &[i32t]);
    let one = m.const_int(i32t, 1);
    let mut f = m.define("big", ity);
    let mut v = arg(0);
    for _ in 0..(1u32 << 16) {
        v = f.bin(BinOp::Add, v, one);
    }
    f.ret(Some(v));
    let big = f.finish();
    let lmodule = m.finish().unwrap();
    let mut labi = abi();
    labi.visible_functions = vec![VisibleFunction {
        func: big,
        params: Vec::new(),
        outputs: Vec::new(),
        stitching: None,
        name: DiagName::new("big"),
    }];
    let linked = LinkedModule {
        functions: vec![LinkedName {
            name: b"big".as_slice().into(),
            function: b"big".as_slice().into(),
            specialized: false,
            constants: BTreeMap::new(),
            handle: Some(2),
            resolves_references: true,
        }],
        code: Ok(Arc::new(Decoded::of(lmodule, labi))),
    };
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let ity = m.fn_ty(i32t, &[i32t]);
    let decl = lookup_decl(&mut m);
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let mut r = arg(2);
    for _ in 0..40 {
        let fp = lookup(&mut k, decl, arg(1), arg(2));
        let callee = Callee::Indirect {
            callee: fp,
            fn_ty: ity,
        };
        r = call(&mut k, i32t, callee, &[r]);
    }
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0), table(1)])];
    assert_eq!(
        specialize_linked(module, &abi, &request(), &[linked], &mut meter()).map(|_| ()),
        Err(Error::LimitExceeded(
            crate::error::Limit::InlinedInstructions
        ))
    );
}

/// How [`argument_buffer_kernel`] uses the tables it loads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TableUse {
    /// `t[tid](tid)`, `size(t)`, and `is_null(t)` of the member `t`.
    Calls,
    /// The same of `tid == 0 ? t : u`, a `select` of the members `t` and `u`, or of `t` and the
    /// null table (`null`).
    Select { null: bool },
    /// `size(t)` of the member `t`, and `t` stored to `out`.
    Stored,
    /// `t[tid](tid, t)` of the member `t`.
    Passed,
    /// `size(t)` of the member `t`, and a store to the address `t` (`inttoptr` of its id is no
    /// address: the store's address is the table), behind `br false` when `dead`.
    Escaped { dead: bool },
}

/// The kernel `k(device i32* out, device Tables* args, i32 tid)` whose argument buffer holds the
/// table members `t` (offset 0) and `u` (offset 8), loaded from `args`; each result is stored to
/// `out`.
fn argument_buffer_kernel(how: TableUse) -> (Module, AirAbi) {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i8t = m.int(8);
    let i32t = m.int(32);
    let i64t = m.int(64);
    let dev = m.ptr(AddrSpace::Device);
    let fty = m.fn_ty(i32t, &[i32t]);
    let pty = m.fn_ty(i32t, &[i32t, dev]);
    let decl = lookup_decl(&mut m);
    let size_ty = m.fn_ty(i32t, &[dev]);
    let size = m.declare("air.get_size_visible_function_table", size_ty);
    let null_ty = m.fn_ty(i1, &[dev]);
    let is_null = m.declare("air.is_null_visible_function_table", null_ty);
    let (no, zero, eight) = (
        m.const_int(i1, 0),
        m.const_int(i32t, 0),
        m.const_int(i64t, 8),
    );
    let null = Value::Const(m.constant(dev, Const::Null));
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let load =
        |k: &mut FunctionBuilder<'_>, ptr| k.push(dev, InstKind::load(ptr, Align::from_bytes(8)));
    let done = k.block();
    if how == (TableUse::Escaped { dead: true }) {
        let then = k.block();
        k.cond_br(no, then, done);
        k.switch_to(then);
    }
    let t = load(&mut k, arg(1));
    let table = match how {
        TableUse::Calls | TableUse::Stored | TableUse::Passed | TableUse::Escaped { .. } => t,
        TableUse::Select { null: other_null } => {
            let other = match other_null {
                true => null,
                false => {
                    let at = k.push(
                        dev,
                        InstKind::Gep {
                            src_ty: i8t,
                            base: arg(1),
                            indices: Box::new([eight]),
                            inbounds: true,
                        },
                    );
                    load(&mut k, at)
                }
            };
            let c = k.push(
                i1,
                InstKind::ICmp {
                    pred: IntPredicate::Eq,
                    a: arg(2),
                    b: zero,
                },
            );
            k.push(dev, InstKind::select(c, other, t))
        }
    };
    let size_of = |k: &mut FunctionBuilder<'_>, table| {
        let op = AirIntrinsic::FunctionTable(FunctionTable::Size);
        let n = call(k, i32t, Callee::Air { decl: size, op }, &[table]);
        store(k, n, arg(0));
    };
    match how {
        TableUse::Stored => {
            size_of(&mut k, table);
            store(&mut k, table, arg(0));
        }
        TableUse::Passed => {
            let fp = lookup(&mut k, decl, table, arg(2));
            let callee = Callee::Indirect {
                callee: fp,
                fn_ty: pty,
            };
            let r = call(&mut k, i32t, callee, &[arg(2), table]);
            store(&mut k, r, arg(0));
        }
        TableUse::Escaped { .. } => {
            size_of(&mut k, table);
            store(&mut k, arg(2), table);
        }
        TableUse::Calls | TableUse::Select { .. } => {
            let fp = lookup(&mut k, decl, table, arg(2));
            let callee = Callee::Indirect {
                callee: fp,
                fn_ty: fty,
            };
            let r = call(&mut k, i32t, callee, &[arg(2)]);
            store(&mut k, r, arg(0));
            size_of(&mut k, table);
            let op = AirIntrinsic::FunctionTable(FunctionTable::IsNull);
            let b = call(&mut k, i1, Callee::Air { decl: is_null, op }, &[table]);
            let w = k.push(
                i32t,
                InstKind::Cast {
                    op: crate::ir::CastOp::ZExt,
                    v: b,
                },
            );
            store(&mut k, w, arg(0));
        }
    }
    k.br(done);
    k.switch_to(done);
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    let member = |offset: u32, id: u32| Member {
        offset,
        size: 8,
        array_len: 0,
        layout: None,
        kind: MemberKind::Indirect(IndirectArg {
            ordinal: id,
            role: ParamRole::FunctionTable(ObjectArg {
                location: slot(id),
                access: Some(Access::Read),
            }),
            ty: ArgTypeInfo::default(),
            name: None,
        }),
        render_target: None,
        raster_order_group: None,
        type_name: DiagName::new("visible_function_table"),
        name: DiagName::new("t"),
        key: UserKey(b"t".as_slice().into()),
    };
    abi.structs = vec![StructInfo {
        members: vec![member(0, 0), member(8, 1)],
    }];
    let args = binding(
        1,
        ParamRole::ArgumentBuffer(BufferArg {
            location: slot(1),
            access: Access::Read,
            space: AddrSpace::Device,
            buffer_size: Some(16),
            layout: Some(StructRef(0)),
            raster_order_group: None,
        }),
    );
    abi.entries = vec![kernel(kf, vec![out(0), args])];
    (module, abi)
}

/// The calls of `text` to the table word read ([`FunctionTable::Word`]).
fn word_reads(text: &str) -> usize {
    text.lines()
        .filter(|l| l.contains("call ") && l.contains("FunctionTable(Word)"))
        .count()
}

/// A table loaded from an argument buffer is carried as its `i64` resource id: its load reads an
/// `i64`, and its size, null test, and entry each read a word of the table by that id, the entry's
/// word dispatching over the candidates of the call's type as a table parameter's does. The
/// argument buffer stays an argument buffer.
#[test]
fn a_table_loaded_from_memory_reads_its_words_by_its_id() {
    let (module, abi) = argument_buffer_kernel(TableUse::Calls);
    assert!(abi.reaches_function_tables(&abi.entries[0]));
    let e = specialize_linked(module, &abi, &request(), &[candidates()], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(text.contains("load i64"), "{text}");
    assert_eq!(word_reads(&text), 3, "{text}");
    let switch = text
        .lines()
        .find(|l| l.contains("switch "))
        .unwrap_or_else(|| panic!("no switch:\n{text}"));
    assert!(
        switch.contains(" 2: bb") && switch.contains(" 3: bb") && !switch.contains(" 4: bb"),
        "{switch}"
    );
    assert!(matches!(
        e.ep.params.get(1).map(|p| &p.role),
        Some(ParamRole::ArgumentBuffer(_))
    ));
}

/// A linked module defining the visible `through: i32 (i32, ptr addrspace(1))`, which returns
/// `t[x](x)`, or with `recurse` `t[x](x, t)`, or with `varying` `t[x](x, x == 0 ? t : null)`, and
/// `inc: i32 (i32)` (words 2 and 3).
fn passing_candidates(recurse: bool, varying: bool) -> LinkedModule {
    let mut m = ModuleBuilder::new();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let tty = m.fn_ty(i32t, &[i32t, dev]);
    let ity = m.fn_ty(i32t, &[i32t]);
    let decl = lookup_decl(&mut m);
    let null = Value::Const(m.constant(dev, Const::Null));
    let (zero, one) = (m.const_int(i32t, 0), m.const_int(i32t, 1));
    let mut f = m.define("through", tty);
    let fp = lookup(&mut f, decl, arg(1), arg(0));
    let v = if recurse {
        let table = if varying {
            let c = f.push(
                i1,
                InstKind::ICmp {
                    pred: IntPredicate::Eq,
                    a: arg(0),
                    b: zero,
                },
            );
            f.push(dev, InstKind::select(c, arg(1), null))
        } else {
            arg(1)
        };
        let callee = Callee::Indirect {
            callee: fp,
            fn_ty: tty,
        };
        call(&mut f, i32t, callee, &[arg(0), table])
    } else {
        let callee = Callee::Indirect {
            callee: fp,
            fn_ty: ity,
        };
        call(&mut f, i32t, callee, &[arg(0)])
    };
    f.ret(Some(v));
    let through = f.finish();
    let mut f = m.define("inc", ity);
    let v = f.bin(BinOp::Add, arg(0), one);
    f.ret(Some(v));
    let inc = f.finish();
    linked_pair(m.finish().unwrap(), [(through, "through"), (inc, "inc")])
}

/// A table loaded from an argument buffer and passed to a call through itself is its resource id
/// in the function called: `through`'s lookup reads the table's words by the id the kernel loaded,
/// and no pointer is left. A recursion that passes it on unchanged runs on a call stack, as with a
/// table bound at a buffer index; one that passes another each time stays a dynamic call.
#[test]
fn a_loaded_table_passed_as_an_argument_is_its_id() {
    let run = |recurse, varying| {
        let (module, abi) = argument_buffer_kernel(TableUse::Passed);
        let linked = [passing_candidates(recurse, varying)];
        specialize_linked(module, &abi, &request(), &linked, &mut meter())
    };
    let e = run(false, false).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert_eq!(text.matches("load i64").count(), 1, "{text}");
    assert_eq!(word_reads(&text), 2, "{text}");
    assert_eq!(text.matches("switch ").count(), 2, "{text}");
    assert!(!text.contains("inttoptr"), "{text}");
    let e = run(true, false).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert_eq!(
        e.module
            .parts()
            .funcs
            .values()
            .filter(|f| f.body.is_some())
            .count(),
        1
    );
    assert!(text.contains("= type [1 x "), "{text}");
    assert!(!text.contains("inttoptr"), "{text}");
    assert_eq!(refusal(run(true, true)).feature, Feature::DynamicCall);
}

/// A `select` of two loaded tables, or of a loaded table and the null table, is carried as a
/// `select` of their ids (the null table's id 0), whose words are read once per operation.
#[test]
fn a_select_of_loaded_tables_selects_their_ids() {
    for null in [false, true] {
        let (module, abi) = argument_buffer_kernel(TableUse::Select { null });
        let e = specialize_linked(module, &abi, &request(), &[candidates()], &mut meter())
            .unwrap_or_else(|e| panic!("{null}: {e}"));
        let text = print(&e.module);
        assert!(
            text.lines()
                .any(|l| l.contains("select ") && l.contains("i64")),
            "{null}: {text}"
        );
        assert_eq!(word_reads(&text), 3, "{null}: {text}");
    }
}

/// A call through a loaded table that no candidate of its type answers is the empty switch too,
/// the same answer a table parameter's call gets.
#[test]
fn a_loaded_table_call_without_candidates_is_the_empty_switch() {
    let (module, abi) = argument_buffer_kernel(TableUse::Calls);
    let e = specialize_linked(module, &abi, &request(), &[], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    let switch = text
        .lines()
        .find(|l| l.contains("switch "))
        .unwrap_or_else(|| panic!("no switch:\n{text}"));
    assert!(switch.trim().ends_with("[ ]"), "no case: {switch}");
    assert!(
        text.contains("store i32 zeroinitializer"),
        "the default answers: {text}"
    );
}

/// A loaded table a table operation reads and a store copies into memory: the store stores its
/// `i64` id, the 8 bytes Metal stores.
#[test]
fn a_stored_table_stores_its_id() {
    let (module, abi) = argument_buffer_kernel(TableUse::Stored);
    let e = specialize_linked(module, &abi, &request(), &[candidates()], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert_eq!(word_reads(&text), 1, "{text}");
    let id = text
        .lines()
        .find_map(|l| l.trim().strip_suffix(" = load i64, %a1, align 8"))
        .unwrap_or_else(|| panic!("no id load:\n{text}"));
    assert!(
        text.lines()
            .any(|l| l.trim() == format!("store {id}, %a0, align 4")),
        "{text}"
    );
}

/// A loaded table used as no table operation, a store, or a carrier uses it (here the address
/// of a store) is a dynamic call the translation does not implement when the use survives, and
/// nothing when constants remove it.
#[test]
fn an_escaped_table_is_a_dynamic_call_only_if_it_survives() {
    let (module, abi) = argument_buffer_kernel(TableUse::Escaped { dead: false });
    let u = refusal(specialize_linked(
        module,
        &abi,
        &request(),
        &[candidates()],
        &mut meter(),
    ));
    assert_eq!(u.feature, Feature::DynamicCall);
    let (module, abi) = argument_buffer_kernel(TableUse::Escaped { dead: true });
    assert!(specialize_linked(module, &abi, &request(), &[candidates()], &mut meter()).is_ok());
}

/// The struct `{ { ptr }, i32 }` a helper returns, its pointer of type `ptr`.
fn held_ty(m: &mut ModuleBuilder, ptr: TypeId) -> TypeId {
    let i32t = m.int(32);
    let inner = m.struct_ty(&[ptr]);
    m.struct_ty(&[inner, i32t])
}

/// `{ { p }, x }` in `f`, chained from `poison`.
fn held(f: &mut FunctionBuilder<'_>, ty: TypeId, p: Value, x: Value) -> Value {
    let poison = Value::Const(f.module().constant(ty, Const::Poison));
    let insert = |f: &mut FunctionBuilder<'_>, agg, val, indices: &[u32]| {
        f.push(
            ty,
            InstKind::InsertValue {
                agg,
                val,
                indices: indices.into(),
            },
        )
    };
    let v = insert(f, poison, p, &[0, 0]);
    insert(f, v, x, &[1])
}

/// The member of `agg` at `indices`, of type `ty`, in `f`.
fn member(f: &mut FunctionBuilder<'_>, ty: TypeId, agg: Value, indices: &[u32]) -> Value {
    f.push(
        ty,
        InstKind::ExtractValue {
            agg,
            indices: indices.into(),
        },
    )
}

/// A function that returns a function pointer inside a struct, from one of two returns, returns it
/// as a struct value: the caller's call through its member calls the function the pointer holds,
/// a switch over the two, and the struct's other member is the value the return made. No struct
/// value is left.
#[test]
fn a_function_pointer_returned_inside_a_struct_calls_the_function_it_holds() {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let thread = m.ptr(AddrSpace::Thread);
    let (a, b) = chosen_functions(&mut m);
    let ty = held_ty(&mut m, thread);
    let three = m.const_int(i32t, 3);
    let pick_ty = m.fn_ty(ty, &[i32t]);
    let mut f = m.define("pick", pick_ty);
    let c = odd(&mut f, arg(0));
    let (then, other) = (f.block(), f.block());
    f.cond_br(c, then, other);
    f.switch_to(then);
    let v = held(&mut f, ty, a, arg(0));
    f.ret(Some(v));
    f.switch_to(other);
    let x = f.bin(BinOp::Mul, arg(0), three);
    let v = held(&mut f, ty, b, x);
    f.ret(Some(v));
    let pick = f.finish();
    let kty = m.fn_ty(void, &[dev, i32t]);
    let mut k = m.define("k", kty);
    let v = call(&mut k, ty, Callee::Direct(pick), &[arg(1)]);
    let fp = member(&mut k, thread, v, &[0, 0]);
    let x = member(&mut k, i32t, v, &[1]);
    let r = call_through(&mut k, fp, arg(1));
    let r = k.bin(BinOp::Xor, r, x);
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0)])];
    let e = specialize(module, &abi, &request(), &mut meter()).unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(!text.contains("call "), "{text}");
    for op in ["add i32", "shl i32", "mul i32", "xor i32"] {
        assert!(text.contains(op), "{op}: {text}");
    }
    assert!(!text.contains("value "), "a struct value is left: {text}");
}

/// A visible-function table returned inside a struct is the table its return put there: each of
/// the caller's operations on it, through the struct inside the struct, reads a word of the table
/// by the `i64` id loaded from the argument buffer. The struct chosen by a `select` of two such
/// structs is the `select` of their ids, and one carried around a loop their `phi`.
#[test]
fn a_table_returned_inside_a_struct_reads_its_words_by_its_id() {
    for looped in [false, true] {
        let (module, abi) = returned_table_kernel(looped);
        let e = specialize_linked(module, &abi, &request(), &[candidates()], &mut meter())
            .unwrap_or_else(|e| panic!("{looped}: {e}"));
        let text = print(&e.module);
        assert_eq!(word_reads(&text), 2, "{looped}: {text}");
        let merge = if looped { "phi " } else { "select " };
        assert!(
            text.lines().any(|l| l.contains(merge) && l.contains("i64")),
            "{looped}: {text}"
        );
        assert!(!text.contains("value "), "a struct value is left: {text}");
    }
}

/// The kernel `k(device i32* out, device Tables* args, i32 tid)` that calls entry `tid` of the
/// table in the struct `tid & 1 != 0 ? pick(args, tid) : pick(args + 8, tid)`, and stores its size:
/// `pick` returns the table at its address and its integer in a struct. `looped`: the struct is
/// instead carried around a loop of `tid` turns, each making the next from the last one's.
fn returned_table_kernel(looped: bool) -> (Module, AirAbi) {
    let (_, mut abi) = argument_buffer_kernel(TableUse::Calls);
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i8t = m.int(8);
    let i32t = m.int(32);
    let i64t = m.int(64);
    let dev = m.ptr(AddrSpace::Device);
    let (ty, inner) = (held_ty(&mut m, dev), m.struct_ty(&[dev]));
    let decl = lookup_decl(&mut m);
    let size_ty = m.fn_ty(i32t, &[dev]);
    let size = m.declare("air.get_size_visible_function_table", size_ty);
    let (zero, one, eight) = (
        m.const_int(i32t, 0),
        m.const_int(i32t, 1),
        m.const_int(i64t, 8),
    );
    let pick_ty = m.fn_ty(ty, &[dev, i32t]);
    let mut f = m.define("pick", pick_ty);
    let t = f.push(dev, InstKind::load(arg(0), Align::from_bytes(8)));
    let v = held(&mut f, ty, t, arg(1));
    f.ret(Some(v));
    let pick = f.finish();
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let next = k.push(
        dev,
        InstKind::Gep {
            src_ty: i8t,
            base: arg(1),
            indices: Box::new([eight]),
            inbounds: true,
        },
    );
    let first = call(&mut k, ty, Callee::Direct(pick), &[arg(1), arg(2)]);
    let v = if looped {
        // The loop's PHIs name instructions pushed after them, by the ids those get.
        let Value::Inst(at) = first else {
            panic!("a call's result");
        };
        let later = |n: u32| Value::Inst(InstId::new(at.raw() + n));
        let (entry, head, body, done) = (BlockId::new(0), k.block(), k.block(), k.block());
        let phi = |start: Value, next: Value| InstKind::Phi {
            incoming: Box::new([(start, entry), (next, body)]),
            fmf: FastMath::NONE,
        };
        k.br(head);
        k.switch_to(head);
        let n = k.push(i32t, phi(zero, later(8)));
        let v = k.push(ty, phi(first, later(7)));
        let more = k.push(
            i1,
            InstKind::ICmp {
                pred: IntPredicate::Ult,
                a: n,
                b: arg(2),
            },
        );
        k.cond_br(more, body, done);
        k.switch_to(body);
        let x = member(&mut k, i32t, v, &[1]);
        let turned = call(&mut k, ty, Callee::Direct(pick), &[next, x]);
        let step = k.bin(BinOp::Add, n, one);
        assert_eq!((turned, step), (later(7), later(8)));
        k.br(head);
        k.switch_to(done);
        v
    } else {
        let second = call(&mut k, ty, Callee::Direct(pick), &[next, arg(2)]);
        let c = odd(&mut k, arg(2));
        k.push(ty, InstKind::select(c, first, second))
    };
    let s = member(&mut k, inner, v, &[0]);
    let t = member(&mut k, dev, s, &[0]);
    let fp = lookup(&mut k, decl, t, arg(2));
    let r = call_through(&mut k, fp, arg(2));
    let op = AirIntrinsic::FunctionTable(FunctionTable::Size);
    let n = call(&mut k, i32t, Callee::Air { decl: size, op }, &[t]);
    let r = k.bin(BinOp::Xor, r, n);
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    abi.entries[0].func = kf;
    (module, abi)
}

/// A visible-function table bound at a buffer index, returned inside a struct by each return of a
/// helper it is passed to, is the parameter still: the caller's lookup and size through the struct inside the
/// struct read the parameter's words.
#[test]
fn a_bound_table_returned_inside_a_struct_is_its_parameter() {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let (ty, inner) = (held_ty(&mut m, dev), m.struct_ty(&[dev]));
    let decl = lookup_decl(&mut m);
    let size_ty = m.fn_ty(i32t, &[dev]);
    let size = m.declare("air.get_size_visible_function_table", size_ty);
    let three = m.const_int(i32t, 3);
    let pick_ty = m.fn_ty(ty, &[dev, i32t]);
    let mut f = m.define("pick", pick_ty);
    let c = odd(&mut f, arg(1));
    let (then, other) = (f.block(), f.block());
    f.cond_br(c, then, other);
    f.switch_to(then);
    let v = held(&mut f, ty, arg(0), arg(1));
    f.ret(Some(v));
    f.switch_to(other);
    let x = f.bin(BinOp::Mul, arg(1), three);
    let v = held(&mut f, ty, arg(0), x);
    f.ret(Some(v));
    let pick = f.finish();
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let v = call(&mut k, ty, Callee::Direct(pick), &[arg(1), arg(2)]);
    let s = member(&mut k, inner, v, &[0]);
    let t = member(&mut k, dev, s, &[0]);
    let x = member(&mut k, i32t, v, &[1]);
    let fp = lookup(&mut k, decl, t, x);
    let r = call_through(&mut k, fp, arg(2));
    let op = AirIntrinsic::FunctionTable(FunctionTable::Size);
    let n = call(&mut k, i32t, Callee::Air { decl: size, op }, &[t]);
    let r = k.bin(BinOp::Xor, r, n);
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    let mut abi = abi();
    abi.entries = vec![kernel(kf, vec![out(0), table(1)])];
    let e = specialize_linked(module, &abi, &request(), &[candidates()], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(!text.contains("call "), "{text}");
    assert!(text.contains("switch "), "{text}");
    assert!(!text.contains("value "), "a struct value is left: {text}");
}

/// The bodies the members of struct values were read out of, made again, in this thread's tests.
fn rebuilds() -> usize {
    super::members::REBUILDS.with(std::cell::Cell::get)
}

/// A body is made again to read its structs' members only where devirtualization may carry a
/// pointer they hold: a kernel that calls through a table and keeps a buffer's address in a struct
/// is not, in any round, and keeps its struct; one that keeps a table's entry in the struct is,
/// once.
#[test]
fn a_body_whose_structs_hold_data_pointers_is_not_made_again() {
    for entry in [false, true] {
        let mut m = ModuleBuilder::new();
        let void = m.void();
        let i32t = m.int(32);
        let dev = m.ptr(AddrSpace::Device);
        let thread = m.ptr(AddrSpace::Thread);
        let ptr = if entry { thread } else { dev };
        let ty = held_ty(&mut m, ptr);
        let decl = lookup_decl(&mut m);
        let kty = m.fn_ty(void, &[dev, dev, i32t]);
        let mut k = m.define("k", kty);
        let fp = lookup(&mut k, decl, arg(1), arg(2));
        let v = held(&mut k, ty, if entry { fp } else { arg(0) }, arg(2));
        let kept = member(&mut k, ptr, v, &[0, 0]);
        let (fp, place) = if entry { (kept, arg(0)) } else { (fp, kept) };
        let r = call_through(&mut k, fp, arg(2));
        store(&mut k, r, place);
        k.ret(None);
        let kf = k.finish();
        let module = m.finish().unwrap();
        let mut abi = abi();
        abi.entries = vec![kernel(kf, vec![out(0), table(1)])];
        let before = rebuilds();
        let e = specialize_linked(module, &abi, &request(), &[candidates()], &mut meter())
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(rebuilds() - before, usize::from(entry), "{entry}");
        let text = print(&e.module);
        assert!(text.contains("switch "), "{entry}: {text}");
        assert_eq!(text.contains("value "), !entry, "{entry}: {text}");
    }
}

/// A default-constructed table is the null table: joined with a table of an argument buffer, it is
/// the id 0 of the `select` that chooses between them. On its own it reads no table: it is null
/// (the kernel stores 1). No call that makes one is left.
#[test]
fn a_default_constructed_table_is_the_null_table() {
    let (_, mut abi) = argument_buffer_kernel(TableUse::Calls);
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let decl = lookup_decl(&mut m);
    let make_ty = m.fn_ty(dev, &[]);
    let make = m.declare("air.get_null_visible_function_table", make_ty);
    let null_ty = m.fn_ty(i1, &[dev]);
    let is_null = m.declare("air.is_null_visible_function_table", null_ty);
    let kty = m.fn_ty(void, &[dev, dev, i32t]);
    let mut k = m.define("k", kty);
    let op = AirIntrinsic::FunctionTable(FunctionTable::NullVisible);
    let none = call(&mut k, dev, Callee::Air { decl: make, op }, &[]);
    let t = k.push(dev, InstKind::load(arg(1), Align::from_bytes(8)));
    let c = odd(&mut k, arg(2));
    let t = k.push(dev, InstKind::select(c, t, none));
    let test = |k: &mut FunctionBuilder<'_>, table| {
        let op = AirIntrinsic::FunctionTable(FunctionTable::IsNull);
        let b = call(k, i1, Callee::Air { decl: is_null, op }, &[table]);
        let op = CastOp::ZExt;
        let w = k.push(i32t, InstKind::Cast { op, v: b });
        store(k, w, arg(0));
    };
    test(&mut k, t);
    test(&mut k, none);
    let fp = lookup(&mut k, decl, t, arg(2));
    let r = call_through(&mut k, fp, arg(2));
    store(&mut k, r, arg(0));
    k.ret(None);
    let kf = k.finish();
    let module = m.finish().unwrap();
    abi.entries[0].func = kf;
    let e = specialize_linked(module, &abi, &request(), &[candidates()], &mut meter())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = print(&e.module);
    assert!(
        text.lines()
            .any(|l| l.contains("select ") && l.contains("i64")),
        "{text}"
    );
    assert!(!text.contains("NullVisible"), "{text}");
    // The joined table's `is_null` and its entry; none of the null table's own.
    assert_eq!(word_reads(&text), 2, "{text}");
}
