//! Program-scope bindings become parameters: each load of the pointer or handle a bound argument's
//! global holds is a read of the entry's own parameter of that argument, or of one appended to it,
//! one per role and type; what stays a read of a bound global is refused.

use super::*;
use crate::abi::GlobalBinding;
use crate::error::Feature;
use crate::ir::Type;

/// A global as Apple's compiler writes one for a program-scope binding: a constant of the constant
/// space holding a pointer, externally initialized and `undef`.
fn bound_global(m: &mut ModuleBuilder, name: &str) -> GlobalId {
    let ptr = m.ptr(AddrSpace::Constant);
    bound_global_of(m, name, ptr)
}

/// [`bound_global`] of a value of type `value_ty`.
fn bound_global_of(m: &mut ModuleBuilder, name: &str, value_ty: TypeId) -> GlobalId {
    let undef = m.constant(value_ty, Const::Undef);
    let name = m.sym(name);
    m.global(Global {
        name,
        value_ty,
        space: AddrSpace::Constant,
        constant: true,
        init: Some(undef),
        externally_initialized: true,
        thread_local: false,
        visibility: Default::default(),
        unnamed_addr: Default::default(),
        linkage: Linkage::Internal,
        align: None,
        section: None,
    })
}

/// A binding of `global` with `role`, named `name`.
fn binding(global: GlobalId, role: ParamRole, name: &str) -> GlobalBinding {
    GlobalBinding {
        global,
        role,
        ty: ArgTypeInfo::default(),
        name: Some(DiagName::new(name)),
    }
}

/// [`buffer`]'s role at `index` in `space` with `access`.
fn buffer_role(index: u32, space: AddrSpace, access: Access) -> ParamRole {
    match buffer(0, index).role {
        ParamRole::Buffer(arg) => ParamRole::Buffer(BufferArg {
            space,
            access,
            ..arg
        }),
        _ => unreachable!(),
    }
}

/// `kernel k(device i32* out [[buffer(0)]])` reading three bound globals: `c`, a `constant i32 *`,
/// `d` and `o`, `device i32 *`s. It stores `*c + c[1]` (`c` loaded twice) to `*d`, `*c` to `*o`
/// and `c[1]` to `out`, then what `extra` adds over the globals' addresses; `roles` binds the
/// globals.
fn entry_with(
    extra: impl FnOnce(&mut FunctionBuilder<'_>, [Value; 3]),
    roles: impl FnOnce([GlobalId; 3]) -> Vec<GlobalBinding>,
) -> Result<Entry, Error> {
    let mut m = ModuleBuilder::new();
    let globals = [
        bound_global(&mut m, "c"),
        bound_global(&mut m, "d"),
        bound_global(&mut m, "o"),
    ];
    let void = m.void();
    let i32t = m.int(32);
    let dev = m.ptr(AddrSpace::Device);
    let cst = m.ptr(AddrSpace::Constant);
    let fty = m.fn_ty(void, &[dev]);
    let addrs = globals.map(|g| m.global_addr(g));
    let one = {
        let i64t = m.int(64);
        m.const_int(i64t, 1)
    };
    let mut f = m.define("k", fty);
    let c = load(&mut f, cst, addrs[0]);
    let x = load(&mut f, i32t, c);
    let c2 = load(&mut f, cst, addrs[0]);
    let at = f.push(
        cst,
        InstKind::Gep {
            src_ty: i32t,
            base: c2,
            indices: vec![one].into(),
            inbounds: true,
        },
    );
    let y = load(&mut f, i32t, at);
    let sum = f.bin(BinOp::Add, x, y);
    let d = load(&mut f, dev, addrs[1]);
    store(&mut f, sum, d);
    let o = load(&mut f, dev, addrs[2]);
    store(&mut f, x, o);
    store(&mut f, y, arg(0));
    extra(&mut f, addrs);
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let mut abi = abi(vec![kernel(k, vec![buffer(0, 0)])], Vec::new());
    abi.global_bindings = roles(globals);
    specialize(module, &abi, &request(&[]), &mut meter())
}

/// The three bindings [`entry_with`] describes.
fn standard([c, d, o]: [GlobalId; 3]) -> Vec<GlobalBinding> {
    vec![
        binding(c, buffer_role(1, AddrSpace::Constant, Access::Read), "c"),
        binding(d, buffer_role(3, AddrSpace::Device, Access::ReadWrite), "d"),
        binding(o, buffer(0, 0).role, "o"),
    ]
}

fn refusal(e: Result<Entry, Error>) -> Feature {
    match e {
        Err(Error::Unsupported(u)) => u.feature,
        other => panic!("not a refusal: {other:?}"),
    }
}

/// `c`'s two loads read one appended `constant` parameter at `buffer(1)`, `d`'s an appended
/// `device` one at `buffer(3)`, in the order the body first loads them, and `o`'s the entry's own
/// `buffer(0)`, which binds the same role and type; no global is left.
#[test]
fn bound_buffers_become_buffer_parameters() {
    let e = entry_with(|_, _| {}, standard).unwrap();
    let slots: Vec<_> =
        e.ep.params
            .iter()
            .map(|p| match &p.role {
                ParamRole::Buffer(b) => (p.param, b.location.index, b.space),
                other => panic!("{other:?}"),
            })
            .collect();
    assert_eq!(
        slots,
        [
            (0, AbiInt::Const(0), AddrSpace::Device),
            (1, AbiInt::Const(1), AddrSpace::Constant),
            (2, AbiInt::Const(3), AddrSpace::Device),
        ]
    );
    let f = e.module.func(e.func).unwrap();
    let Some(Type::Function { params, .. }) = e.module.types().get(f.ty) else {
        panic!("the entry's type is not a function");
    };
    assert_eq!(params.len(), 3);
    assert_eq!(e.module.parts().globals.len(), 0, "{}", body_text(&e));
    let text = body_text(&e);
    assert!(text.contains("%a1"), "{text}");
    assert!(text.contains("%a2"), "{text}");
}

/// Two bound buffers of two roles at one slot (`d` as a `device` buffer at `c`'s `buffer(1)`), and
/// a bound buffer at the slot of an entry parameter of another role (`o` read-only at the entry's
/// `buffer(0)`), are refused: Metal reads the one buffer bound there through both.
#[test]
fn a_bound_buffer_at_another_argument_s_slot_is_refused() {
    let two = |[c, d, o]: [GlobalId; 3]| {
        let mut b = standard([c, d, o]);
        b[1].role = buffer_role(1, AddrSpace::Device, Access::ReadWrite);
        b
    };
    assert_eq!(
        refusal(entry_with(|_, _| {}, two)),
        Feature::ProgramScopeSharedSlot
    );
    let param = |[c, d, o]: [GlobalId; 3]| {
        let mut b = standard([c, d, o]);
        b[2].role = buffer_role(0, AddrSpace::Device, Access::Read);
        b
    };
    assert_eq!(
        refusal(entry_with(|_, _| {}, param)),
        Feature::ProgramScopeSharedSlot
    );
}

/// A load through steps of zeros from a bound buffer's global, constant or not, is one of its pointer:
/// code compiled without optimization takes the one member of a bound texture so.
#[test]
fn a_bound_global_read_through_steps_of_zeros_is_its_pointer() {
    let stepped = |f: &mut FunctionBuilder<'_>, [c, _, _]: [Value; 3]| {
        let (i32t, cst, held, zero) = {
            let m = f.module();
            let (i32t, cst) = (m.int(32), m.ptr(AddrSpace::Constant));
            (i32t, cst, m.struct_ty(&[cst]), m.const_int(i32t, 0))
        };
        let kind = InstKind::Gep {
            src_ty: held,
            base: c,
            indices: Box::new([zero, zero]),
            inbounds: true,
        };
        let at = f.push(cst, kind);
        let pointer = load(f, cst, at);
        let word = load(f, i32t, pointer);
        store(f, word, arg(0));
    };
    let e = entry_with(stepped, standard).unwrap();
    assert_eq!(e.module.parts().globals.len(), 0, "{}", body_text(&e));
    assert_eq!(e.ep.params.len(), 3);
}

/// A read of a bound buffer's global other than a load of its pointer (here its bits as an
/// `i64`) is refused, as is a load of a pointer into another space than its role's.
#[test]
fn a_bound_global_read_otherwise_is_refused() {
    let bits = |f: &mut FunctionBuilder<'_>, [c, _, _]: [Value; 3]| {
        let i64t = f.module().int(64);
        let v = load(f, i64t, c);
        let i32t = f.module().int(32);
        let v = f.push(i32t, InstKind::cast(CastOp::Trunc, v));
        store(f, v, arg(0));
    };
    assert_eq!(
        refusal(entry_with(bits, standard)),
        Feature::ProgramScopeRead
    );
    let threadgroup = |[c, d, o]: [GlobalId; 3]| {
        let mut b = standard([c, d, o]);
        b[1].role = match buffer_role(0, AddrSpace::Threadgroup, Access::ReadWrite) {
            ParamRole::Buffer(arg) => ParamRole::Threadgroup(arg),
            _ => unreachable!(),
        };
        b
    };
    assert_eq!(
        refusal(entry_with(|_, _| {}, threadgroup)),
        Feature::ProgramScopeRead
    );
}

/// `kernel k(device i32* out [[buffer(0)]])` over a bound texture `t`, two bound samplers `s` and
/// bound threadgroup memory `g`. It stores to `out` whether a handle is null, of `t`, of `s[0]`,
/// `s[1]` and `s[*out]`, then `*g`, then what `extra` adds over the samplers' address.
fn handles(extra: impl FnOnce(&mut FunctionBuilder<'_>, Value)) -> Result<Entry, Error> {
    let mut m = ModuleBuilder::new();
    let (void, i1t, i32t, i64t) = (m.void(), m.int(1), m.int(32), m.int(64));
    let device = m.ptr(AddrSpace::Device);
    let constant = m.ptr(AddrSpace::Constant);
    let threadgroup = m.ptr(AddrSpace::Threadgroup);
    let two = m.array(constant, 2);
    let t = bound_global_of(&mut m, "t", device);
    let s = bound_global_of(&mut m, "s", two);
    let g = bound_global_of(&mut m, "g", threadgroup);
    let [at_t, at_s, at_g] = [t, s, g].map(|g| m.global_addr(g));
    let Value::Const(base) = at_s else {
        unreachable!()
    };
    let [zero, one] = [0, 1].map(|v| m.constant(i64t, Const::Int(v)));
    let second = Const::Expr(ConstExpr::Gep {
        src_ty: two,
        inbounds: true,
        ops: Box::new([base, zero, one]),
    });
    let second = Value::Const(m.constant(constant, second));
    let [no_texture, no_sampler] =
        [device, constant].map(|ty| Value::Const(m.constant(ty, Const::Null)));
    let fty = m.fn_ty(void, &[device]);
    let mut f = m.define("k", fty);
    let index = load(&mut f, i32t, arg(0));
    let index = f.push(i64t, InstKind::cast(CastOp::ZExt, index));
    let kind = InstKind::Gep {
        src_ty: two,
        base: at_s,
        indices: Box::new([Value::Const(zero), index]),
        inbounds: true,
    };
    let chosen = f.push(constant, kind);
    for (ty, at, null) in [
        (device, at_t, no_texture),
        (constant, at_s, no_sampler),
        (constant, second, no_sampler),
        (constant, chosen, no_sampler),
    ] {
        let handle = load(&mut f, ty, at);
        let kind = InstKind::ICmp {
            pred: IntPredicate::Eq,
            a: handle,
            b: null,
        };
        let is_null = f.push(i1t, kind);
        let word = f.push(i32t, InstKind::cast(CastOp::ZExt, is_null));
        store(&mut f, word, arg(0));
    }
    let memory = load(&mut f, threadgroup, at_g);
    let word = load(&mut f, i32t, memory);
    store(&mut f, word, arg(0));
    extra(&mut f, at_s);
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let mut abi = abi(vec![kernel(k, vec![buffer(0, 0)])], Vec::new());
    let texture = TextureArg {
        location: slot(4),
        access: Access::Sample,
        raster_order_group: None,
    };
    let samplers = Slot {
        index: AbiInt::Const(2),
        count: AbiInt::Const(2),
    };
    let ParamRole::Buffer(memory) = buffer_role(0, AddrSpace::Threadgroup, Access::ReadWrite)
    else {
        unreachable!()
    };
    abi.global_bindings = vec![
        binding(t, ParamRole::Texture(texture), "t"),
        binding(s, ParamRole::Sampler { location: samplers }, "s"),
        binding(g, ParamRole::Threadgroup(memory), "g"),
    ];
    specialize(module, &abi, &request(&[]), &mut meter())
}

/// A bound texture's handle and bound threadgroup memory's pointer are parameters of their own
/// types, and an array of bound samplers one thread pointer to its handles, which its three loads
/// read at the element each names; no global is left.
#[test]
fn bound_handles_and_threadgroup_memory_become_parameters() {
    let e = handles(|_, _| {}).unwrap();
    let f = e.module.func(e.func).unwrap();
    let types = e.module.types();
    let Some(Type::Function { params, .. }) = types.get(f.ty) else {
        panic!("the entry's type is not a function");
    };
    let spaces: Vec<_> = params.iter().map(|&p| types.ptr_space(p)).collect();
    let want = [
        AddrSpace::Device,
        AddrSpace::Device,
        AddrSpace::Thread,
        AddrSpace::Threadgroup,
    ];
    assert_eq!(spaces, want.map(Some));
    let roles: Vec<_> = e.ep.params.iter().map(|p| &p.role).collect();
    assert!(
        matches!(
            roles[..],
            [
                ParamRole::Buffer(_),
                ParamRole::Texture(_),
                ParamRole::Sampler { .. },
                ParamRole::Threadgroup(_)
            ]
        ),
        "{roles:?}"
    );
    let text = body_text(&e);
    assert_eq!(e.module.parts().globals.len(), 0, "{text}");
    let steps = text.lines().filter(|l| l.contains("getelementptr"));
    assert_eq!(steps.filter(|l| l.contains("%a2")).count(), 2, "{text}");
}

/// An array of bound samplers whose address is compared, not only loaded through, is refused.
#[test]
fn a_bound_array_whose_address_is_kept_is_refused() {
    let compared = |f: &mut FunctionBuilder<'_>, s: Value| {
        let (i1t, i32t, constant) = {
            let m = f.module();
            (m.int(1), m.int(32), m.ptr(AddrSpace::Constant))
        };
        let null = Value::Const(f.module().constant(constant, Const::Null));
        let index = load(f, i32t, arg(0));
        let kind = InstKind::Gep {
            src_ty: constant,
            base: s,
            indices: Box::new([index]),
            inbounds: true,
        };
        let at = f.push(constant, kind);
        let kind = InstKind::ICmp {
            pred: IntPredicate::Eq,
            a: at,
            b: null,
        };
        let is_null = f.push(i1t, kind);
        let word = f.push(i32t, InstKind::cast(CastOp::ZExt, is_null));
        store(f, word, arg(0));
    };
    assert_eq!(refusal(handles(compared)), Feature::ProgramScopeRead);
}
