//! An object function's payload (`object_data` memory), which lowering reads and writes a scalar or
//! vector at a time: whole structs of it split into their members' accesses (`canon::aggregates`),
//! and pointers into it that thread memory holds read as values (`canon::promote`), as Metal's
//! compiler leaves both where it does not optimize.

use super::*;

/// `[[object]] void k(object_data P &p [[payload]], device P *out [[buffer(0)]])`, where `P` is
/// `{ uint a; uchar c[4]; uint w[2]; }` and `body` is given the function and `P`.
fn object(body: impl FnOnce(&mut FunctionBuilder<'_>, TypeId)) -> Entry {
    let mut m = ModuleBuilder::new();
    let (void, i8t, i32t) = (m.void(), m.int(8), m.int(32));
    let (bytes, words) = (m.array(i8t, 4), m.array(i32t, 2));
    let p = m.struct_ty(&[i32t, bytes, words]);
    let (payload, dev) = (m.ptr(AddrSpace::ObjectData), m.ptr(AddrSpace::Device));
    let fty = m.fn_ty(void, &[payload, dev]);
    let mut f = m.define("k", fty);
    body(&mut f, p);
    f.ret(None);
    let k = f.finish();
    object_entry(m, k)
}

/// The object function `k` of the module `m` builds, whose arguments are a payload and buffer 0.
fn object_entry(m: ModuleBuilder, k: FuncId) -> Entry {
    let module = m.finish().unwrap();
    let params = vec![
        binding(0, ParamRole::Payload { layout: None }),
        buffer(1, 0),
    ];
    let entry = EntryPoint {
        stage: Stage::Object {
            max_total_threads: None,
            max_mesh_threadgroups: None,
        },
        ..kernel(k, params)
    };
    specialize(
        module,
        &abi(vec![entry], Vec::new()),
        &request(&[]),
        &mut meter(),
    )
    .unwrap()
}

#[test]
fn a_payloads_struct_is_read_and_written_as_its_members() {
    for (from, to) in [(0, 1), (1, 0)] {
        let e = object(|f, p| {
            let whole = load(f, p, arg(from));
            store(f, whole, arg(to));
        });
        let text = body_text(&e);
        assert!(!text.contains("load %t"), "{text}");
        assert_eq!(text.matches("= load i8").count(), 4, "{text}");
        assert_eq!(text.matches("= load i32").count(), 3, "{text}");
        assert_eq!(text.matches("store ").count(), 7, "{text}");
    }
}

/// `P held(P *p) { return *p; }`, whose answer the kernel stores: the struct as a function returns it.
#[test]
fn a_payloads_struct_a_function_returns_is_read_as_its_members() {
    let mut m = ModuleBuilder::new();
    let (void, i8t, i32t) = (m.void(), m.int(8), m.int(32));
    let (bytes, words) = (m.array(i8t, 4), m.array(i32t, 2));
    let p = m.struct_ty(&[i32t, bytes, words]);
    let (payload, dev) = (m.ptr(AddrSpace::ObjectData), m.ptr(AddrSpace::Device));
    let fty = m.fn_ty(p, &[payload]);
    let mut h = m.define("held", fty);
    let whole = load(&mut h, p, arg(0));
    h.ret(Some(whole));
    let held = h.finish();
    let fty = m.fn_ty(void, &[payload, dev]);
    let mut f = m.define("k", fty);
    let whole = call(&mut f, p, Callee::Direct(held), &[arg(0)]);
    store(&mut f, whole, arg(1));
    f.ret(None);
    let k = f.finish();
    let text = body_text(&object_entry(m, k));
    assert!(!text.contains("load %t"), "{text}");
    assert_eq!(text.matches("= load i8").count(), 4, "{text}");
    assert_eq!(text.matches("= load i32").count(), 3, "{text}");
}

#[test]
fn a_pointer_into_a_payload_that_two_stores_write_is_a_value() {
    let e = object(|f, _| {
        let (i1, i32t) = (f.module().int(1), f.module().int(32));
        let payload = f.module().ptr(AddrSpace::ObjectData);
        let thread = f.module().ptr(AddrSpace::Thread);
        let one = f.module().const_int(i32t, 1);
        let at = f.push(thread, InstKind::alloca(payload, one, None));
        store(f, arg(0), at);
        let first = load(f, i32t, arg(0));
        let odd = f.push(i1, InstKind::cast(CastOp::Trunc, first));
        let (then, after) = (f.block(), f.block());
        f.cond_br(odd, then, after);
        f.switch_to(then);
        let two = f.module().const_int(i32t, 2);
        let next = f.push(
            payload,
            InstKind::Gep {
                src_ty: i32t,
                base: arg(0),
                indices: [two].into(),
                inbounds: true,
            },
        );
        store(f, next, at);
        f.br(after);
        f.switch_to(after);
        let p = load(f, payload, at);
        let v = load(f, i32t, p);
        store(f, v, arg(1));
        // Read again: the PHI is no more than the accesses it replaces.
        let p = load(f, payload, at);
        store(f, v, p);
    });
    let text = body_text(&e);
    assert!(!text.contains("alloca"), "{text}");
    assert_eq!(text.matches("phi ").count(), 1, "{text}");
}

/// `uint *at = p; if (*p & 1) at = p + 2; while (*out & 1) at++; *out = *at;`: values meet at the
/// `if`'s end and at the loop's head, in more moves than the pointer has accesses.
#[test]
fn a_payloads_pointer_a_loop_moves_is_a_value() {
    let e = object(|f, _| {
        let (i1, i32t) = (f.module().int(1), f.module().int(32));
        let payload = f.module().ptr(AddrSpace::ObjectData);
        let thread = f.module().ptr(AddrSpace::Thread);
        let (one, two) = (f.module().const_int(i32t, 1), f.module().const_int(i32t, 2));
        let at = f.push(thread, InstKind::alloca(payload, one, None));
        let moved = |f: &mut FunctionBuilder<'_>, base, by| {
            let kind = InstKind::Gep {
                src_ty: i32t,
                base,
                indices: [by].into(),
                inbounds: true,
            };
            f.push(payload, kind)
        };
        store(f, arg(0), at);
        let first = load(f, i32t, arg(0));
        let odd = f.push(i1, InstKind::cast(CastOp::Trunc, first));
        let (then, before) = (f.block(), f.block());
        let (head, round, after) = (f.block(), f.block(), f.block());
        f.cond_br(odd, then, before);
        f.switch_to(then);
        let next = moved(f, arg(0), two);
        store(f, next, at);
        f.br(before);
        f.switch_to(before);
        f.br(head);
        f.switch_to(head);
        let now = load(f, i32t, arg(1));
        let more = f.push(i1, InstKind::cast(CastOp::Trunc, now));
        f.cond_br(more, round, after);
        f.switch_to(round);
        let p = load(f, payload, at);
        let next = moved(f, p, one);
        store(f, next, at);
        f.br(head);
        f.switch_to(after);
        let p = load(f, payload, at);
        let v = load(f, i32t, p);
        store(f, v, arg(1));
    });
    let text = body_text(&e);
    assert!(!text.contains("alloca"), "{text}");
    assert_eq!(text.matches("phi ").count(), 2, "{text}");
}
