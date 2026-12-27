//! Aggregate loads and stores of buffer, threadgroup and stack memory, split into their members'
//! accesses (`canon::aggregates`).

use super::*;

/// A constant buffer at `index`.
fn constant_buffer(param: u32, index: u32) -> ParamBinding {
    let mut b = buffer(param, index);
    if let ParamRole::Buffer(arg) = &mut b.role {
        arg.access = Access::Read;
        arg.space = AddrSpace::Constant;
    }
    b
}

/// How [`moved`]'s kernel moves its aggregate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Move {
    /// `load [4 x <4 x float>]` from 16 bytes into the constant buffer, row 2 stored to `out`.
    ConstantRows,
    /// `store { i32, <2 x float>, [2 x i16] }` of the argument's fields into `out`, align 8.
    DeviceStruct,
    /// The rows of [`Move::ConstantRows`] stored whole into `out`.
    DeviceRows,
    /// 65 loads of the rows and their stores: 520 members in all.
    ManyRows,
    /// A volatile load of the rows.
    Volatile,
    /// `load { ptr addrspace(1), i32 }` from the constant buffer, its `i32` stored to `out`.
    PointerStruct,
    /// `load [2100 x float]` from the constant buffer, element 7 stored to `out`.
    Wide,
    /// `store [2 x i32] [7, 7]` into a threadgroup array, loaded back whole, element 1 stored to
    /// `out`.
    Threadgroup,
    /// `store { <2 x float>, i32 } zeroinitializer` into a stack allocation, field 1 overwritten
    /// from the constant buffer, the whole loaded back, its field 1 stored to `out`.
    Stack,
    /// [`Move::Stack`] with a volatile whole load.
    StackVolatile,
    /// A `{ ptr addrspace(1), i32 }` stack allocation, zero-stored and loaded whole.
    StackPointer,
    /// A `[2100 x float]` stack allocation, zero-stored and loaded whole.
    StackWide,
}

/// `kernel k(constant void *in [[buffer(0)]], device void *out [[buffer(1)]])`, moving an aggregate
/// as `how` says.
fn moved(how: Move) -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i8t = m.int(8);
    let i16t = m.int(16);
    let i32t = m.int(32);
    let i64t = m.int(64);
    let f32t = m.float();
    let v2 = m.vector(f32t, 2);
    let v4 = m.vector(f32t, 4);
    let rows = m.array(v4, 4);
    let halves = m.array(i16t, 2);
    let fields = m.struct_ty(&[i32t, v2, halves]);
    let cst = m.ptr(AddrSpace::Constant);
    let dev = m.ptr(AddrSpace::Device);
    let with_ptr = m.struct_ty(&[dev, i32t]);
    let wide = m.array(f32t, 2100);
    let sixteen = m.const_int(i64t, 16);
    let seven = m.const_int(i32t, 7);
    let two = m.const_int(i16t, 2);
    let half = m.constant(f32t, Const::Float(0.5f32.to_bits().into()));
    let pair = Value::Const(m.constant(v2, Const::Aggregate([half, half].into())));
    let no_fields = Value::Const(m.constant(fields, Const::Undef));
    let tg_ty = m.array(i32t, 2);
    let tg_ptr = m.ptr(AddrSpace::Threadgroup);
    let tg_name = m.sym("tg");
    let tg_undef = m.constant(tg_ty, Const::Undef);
    let tg = m.global(Global {
        name: tg_name,
        value_ty: tg_ty,
        space: AddrSpace::Threadgroup,
        constant: false,
        init: Some(tg_undef),
        externally_initialized: false,
        thread_local: false,
        visibility: Default::default(),
        unnamed_addr: Default::default(),
        linkage: Linkage::Internal,
        align: Align::from_bytes(4),
        section: None,
    });
    let tg_at = Value::Const(m.constant(tg_ptr, Const::GlobalAddr(tg)));
    let sevens = {
        let k = m.constant(i32t, Const::Int(7));
        Value::Const(m.constant(tg_ty, Const::Aggregate([k, k].into())))
    };
    let m_thread = m.ptr(AddrSpace::Thread);
    let stack_ty = m.struct_ty(&[v2, i32t]);
    let zero_of = |m: &mut ModuleBuilder, ty| Value::Const(m.constant(ty, Const::Null));
    let (stack_zero, ptr_zero, wide_zero) = (
        zero_of(&mut m, stack_ty),
        zero_of(&mut m, with_ptr),
        zero_of(&mut m, wide),
    );
    let zero64 = m.const_int(i64t, 0);
    let one = m.const_int(i32t, 1);
    let fty = m.fn_ty(void, &[cst, dev]);
    let mut f = m.define("k", fty);
    let load_as = |f: &mut FunctionBuilder<'_>, ty: TypeId, ptr: Value, volatile: bool| {
        f.push(
            ty,
            InstKind::Load {
                ptr,
                align: Align::from_bytes(16),
                volatile,
                atomic: None,
                range: None,
                speculative: false,
            },
        )
    };
    let store_as = |f: &mut FunctionBuilder<'_>, val: Value, align: u64| {
        f.push_void(InstKind::store(val, arg(1), Align::from_bytes(align)));
    };
    let extract = |f: &mut FunctionBuilder<'_>, ty: TypeId, agg: Value, i: u32| {
        f.push(
            ty,
            InstKind::ExtractValue {
                agg,
                indices: [i].into(),
            },
        )
    };
    let at16 = f.push(
        cst,
        InstKind::Gep {
            src_ty: i8t,
            base: arg(0),
            indices: [sixteen].into(),
            inbounds: true,
        },
    );
    match how {
        Move::ConstantRows | Move::Volatile => {
            let whole = load_as(&mut f, rows, at16, how == Move::Volatile);
            let row = extract(&mut f, v4, whole, 2);
            store_as(&mut f, row, 16);
        }
        Move::DeviceRows => {
            let whole = load_as(&mut f, rows, at16, false);
            store_as(&mut f, whole, 16);
        }
        Move::ManyRows => {
            for _ in 0..65 {
                let whole = load_as(&mut f, rows, at16, false);
                store_as(&mut f, whole, 16);
            }
        }
        Move::DeviceStruct => {
            let a = f.push(
                fields,
                InstKind::InsertValue {
                    agg: no_fields,
                    val: seven,
                    indices: [0].into(),
                },
            );
            let b = f.push(
                fields,
                InstKind::InsertValue {
                    agg: a,
                    val: pair,
                    indices: [1].into(),
                },
            );
            let c = f.push(
                fields,
                InstKind::InsertValue {
                    agg: b,
                    val: two,
                    indices: [2, 1].into(),
                },
            );
            store_as(&mut f, c, 8);
        }
        Move::PointerStruct => {
            let whole = load_as(&mut f, with_ptr, arg(0), false);
            let x = extract(&mut f, i32t, whole, 1);
            store_as(&mut f, x, 4);
        }
        Move::Threadgroup => {
            f.push_void(InstKind::store(sevens, tg_at, Align::from_bytes(4)));
            let whole = load_as(&mut f, tg_ty, tg_at, false);
            let x = extract(&mut f, i32t, whole, 1);
            store_as(&mut f, x, 4);
        }
        Move::Stack | Move::StackVolatile | Move::StackPointer | Move::StackWide => {
            let ty = match how {
                Move::StackPointer => with_ptr,
                Move::StackWide => wide,
                _ => stack_ty,
            };
            let zero = match how {
                Move::StackPointer => ptr_zero,
                Move::StackWide => wide_zero,
                _ => stack_zero,
            };
            let slot = f.push(m_thread, InstKind::alloca(ty, one, None));
            f.push_void(InstKind::store(zero, slot, Align::from_bytes(8)));
            {
                let live = load_as(&mut f, i32t, arg(0), false);
                let field1 = f.push(
                    m_thread,
                    InstKind::Gep {
                        src_ty: ty,
                        base: slot,
                        indices: [zero64, one].into(),
                        inbounds: true,
                    },
                );
                f.push_void(InstKind::store(live, field1, Align::from_bytes(4)));
            }
            // The slot is 8-aligned (its zero store says so), and so is the whole load.
            let whole = f.push(
                ty,
                InstKind::Load {
                    ptr: slot,
                    align: Align::from_bytes(8),
                    volatile: how == Move::StackVolatile,
                    atomic: None,
                    range: None,
                    speculative: false,
                },
            );
            let x = match how {
                Move::StackWide => extract(&mut f, f32t, whole, 7),
                _ => extract(&mut f, i32t, whole, 1),
            };
            store_as(&mut f, x, 4);
        }
        Move::Wide => {
            let whole = load_as(&mut f, wide, arg(0), false);
            let x = extract(&mut f, f32t, whole, 7);
            store_as(&mut f, x, 4);
        }
    }
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(
        vec![kernel(k, vec![constant_buffer(0, 0), buffer(1, 1)])],
        Vec::new(),
    );
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

/// The `align` of each line of `text` that starts with `op`, in order.
fn aligns(text: &str, op: &str) -> Vec<u64> {
    text.lines()
        .map(str::trim)
        .filter(|l| l.contains(op))
        .filter_map(|l| l.rsplit("align ").next()?.parse().ok())
        .collect()
}

/// A whole array loaded from a buffer is its members' loads, each at its distance from the
/// access's pointer and at the access's alignment, joined by `insertvalue`.
#[test]
fn a_buffer_aggregate_load_is_its_members_loads() {
    let text = body_text(&moved(Move::ConstantRows));
    assert!(!text.contains("load %t"), "{text}");
    assert_eq!(aligns(&text, "= load <4 x float>"), [16; 4], "{text}");
    assert_eq!(text.matches("insertvalue").count(), 4, "{text}");
    for at in [16, 32, 48] {
        assert!(
            text.contains(&format!("getelementptr inbounds i8, %i0, i64 {at}")),
            "{at}: {text}"
        );
    }
}

/// A whole struct stored into a buffer is its members' stores, the members of a nested array
/// included; a member's alignment is the access's lowered to what its distance allows.
#[test]
fn a_buffer_aggregate_store_is_its_members_stores() {
    let text = body_text(&moved(Move::DeviceStruct));
    assert_eq!(text.matches("extractvalue").count(), 4, "{text}");
    assert!(text.contains("extractvalue i16 %t9 c6, 2, 1"), "{text}");
    assert_eq!(aligns(&text, "store "), [8, 8, 8, 2], "{text}");
    for at in [8, 16, 18] {
        assert!(text.contains(&format!("%a1, i64 {at}")), "{at}: {text}");
    }
    // A whole load stored whole: both sides split.
    let text = body_text(&moved(Move::DeviceRows));
    assert!(
        !text.contains("load %t") && !text.contains("store %i11"),
        "{text}"
    );
    assert_eq!(text.matches("= load <4 x float>").count(), 4, "{text}");
    assert_eq!(aligns(&text, "store "), [16; 4], "{text}");
}

/// The most members bounds one access: a body whose accesses hold more together has each split.
#[test]
fn every_access_of_many_is_split() {
    let text = body_text(&moved(Move::ManyRows));
    assert!(!text.contains("load %t"), "{text}");
    assert_eq!(text.matches("= load <4 x float>").count(), 260, "{text}");
    assert_eq!(aligns(&text, "store "), [16; 260], "{text}");
}

/// Threadgroup memory's aggregates are split as a buffer's are.
#[test]
fn a_threadgroup_aggregate_is_split() {
    let text = body_text(&moved(Move::Threadgroup));
    assert!(
        !text.contains("load %t") && !text.contains("store c"),
        "{text}"
    );
    assert_eq!(text.matches("= load i32").count(), 2, "{text}");
    assert_eq!(text.matches("store ").count(), 3, "{text}");
}

/// A whole struct stored to and loaded from a stack allocation, where the rest of the body
/// writes it in part, is its members' accesses as a buffer's is: the zero store is two member
/// stores (aligned 8 and 8, the second at byte 8), the whole load two member loads (8 and 8)
/// joined by two `insertvalue`s from `undef`, and no access of the whole struct is left.
#[test]
fn a_stack_aggregate_is_split() {
    let text = body_text(&moved(Move::Stack));
    let lines = |what: &str| text.lines().filter(|l| l.contains(what)).count();
    assert_eq!(lines("load %t7"), 0, "{text}");
    assert_eq!(lines("store %t7"), 0, "{text}");
    assert_eq!(lines("alloca"), 1, "{text}");
    assert_eq!(
        lines("extractvalue <2 x float> %t7 zeroinitializer, 0"),
        1,
        "{text}"
    );
    assert_eq!(
        lines("extractvalue i32 %t7 zeroinitializer, 1"),
        1,
        "{text}"
    );
    assert_eq!(lines("store %i1, %i0, align 8"), 1, "{text}");
    assert_eq!(lines("store %i3, %i4, align 8"), 1, "{text}");
    assert_eq!(lines("load <2 x float>, %i0, align 8"), 1, "{text}");
    assert_eq!(lines("load i32, %i11, align 8"), 1, "{text}");
    assert_eq!(lines("getelementptr inbounds i8, %i0, i64 8"), 2, "{text}");
    assert_eq!(lines("insertvalue"), 2, "{text}");
    assert_eq!(lines("insertvalue %t7 undef"), 1, "{text}");
}

/// A struct in a stack allocation that holds a pointer beside a number is its members' accesses too,
/// and what each member's load reads is what was stored: nothing of the allocation is left.
#[test]
fn a_stack_aggregate_with_a_pointer_is_split() {
    let text = body_text(&moved(Move::StackPointer));
    assert!(!text.contains("alloca"), "{text}");
    assert!(!text.contains("load %t"), "{text}");
    assert_eq!(text.matches("= load i32, %a0").count(), 1, "{text}");
    assert_eq!(aligns(&text, "store "), [4], "{text}");
}

/// A volatile access, a buffer's aggregate that holds a pointer, and one of more members than the
/// split takes stay whole.
#[test]
fn what_is_not_split_stays_whole() {
    for (how, whole) in [
        (Move::Volatile, "load volatile %t8"),
        (Move::PointerStruct, "load %t5"),
        (Move::Wide, "load %t5"),
        (Move::StackVolatile, "load volatile %t7"),
        (Move::StackWide, "= load %t"),
    ] {
        let text = body_text(&moved(how));
        assert!(text.contains(whole), "{how:?}: {text}");
        assert!(!text.contains("insertvalue"), "{how:?}: {text}");
    }
}

/// `kernel k(constant i32 *in, device i32 *a, device i32 *b)` writing the word of one of two structs
/// `{ device i32 *, i32 }`, of `a` and 1 or of `b` and 2 as `in[0]` decides, through its pointer: the
/// choice of a struct is one of a pointer and one of a word.
#[test]
fn a_choice_between_structs_that_hold_a_pointer_is_one_between_each_member() {
    let mut m = ModuleBuilder::new();
    let (void, i1, i32t) = (m.void(), m.int(1), m.int(32));
    let (cst, dev) = (m.ptr(AddrSpace::Constant), m.ptr(AddrSpace::Device));
    let held = m.struct_ty(&[dev, i32t]);
    let none = Value::Const(m.constant(held, Const::Poison));
    let [zero, one, two] = [0, 1, 2].map(|k| m.const_int(i32t, k));
    let fty = m.fn_ty(void, &[cst, dev, dev]);
    let mut f = m.define("k", fty);
    let word = load(&mut f, i32t, arg(0));
    let which = f.push(i1, InstKind::icmp(IntPredicate::Ne, word, zero));
    let mut of = |pointer, count| {
        [(pointer, 0), (count, 1)]
            .into_iter()
            .fold(none, |agg, (val, k)| {
                let indices = Box::new([k]);
                f.push(held, InstKind::InsertValue { agg, val, indices })
            })
    };
    let (a, b) = (of(arg(1), one), of(arg(2), two));
    let agg = f.push(held, InstKind::select(which, a, b));
    let [pointer, count] = [(dev, 0), (i32t, 1)].map(|(ty, k)| {
        let indices = Box::new([k]);
        f.push(ty, InstKind::ExtractValue { agg, indices })
    });
    store(&mut f, count, pointer);
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let params = vec![constant_buffer(0, 0), buffer(1, 1), buffer(2, 2)];
    let abi = abi(vec![kernel(k, params)], vec![]);
    let e = specialize(module, &abi, &request(&[]), &mut meter()).unwrap();
    let text = body_text(&e);
    let selects: Vec<&str> = text.lines().filter(|l| l.contains("select")).collect();
    assert_eq!(selects.len(), 2, "{text}");
    assert!(selects.iter().all(|l| !l.contains('{')), "{text}");
    assert!(
        selects.iter().any(|l| l.contains("ptr addrspace(1)")),
        "{text}"
    );
}
