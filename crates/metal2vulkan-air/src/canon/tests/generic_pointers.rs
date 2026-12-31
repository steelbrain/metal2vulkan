//! MSL 4.1's generic pointers become pointers of the one space every pointer they may hold comes
//! from, their space queries answered, and one of two spaces as the run decides a pointer of each;
//! one of a space only the run knows, or of two and stored, is refused as `GenericPointer`, naming
//! how and at which instruction.

use super::*;
use crate::error::{DiagName, GenericPointer};
use crate::intrinsics::{Elem, LlvmIntrinsic};

/// What [`queried`]'s generic pointer `p` holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    /// `in + 1`, made generic, then offset.
    Device,
    /// `in` or `in + 2` as word 0 of `in` decides: two device pointers.
    Joined,
    /// `in` or null as word 0 of `in` decides.
    Nullable,
    /// The thread's own array or null as word 0 of `in` decides; only queried (`out[0] = 0`).
    LocalOrNull,
    /// Null or the thread's own array as word 0 of `in` decides; only queried (`out[0] = 0`).
    NullOrLocal,
    /// `in` or the thread's own array as word 0 of `in` decides.
    Mixed,
    /// As `Mixed`, stored to a second array of the thread's and loaded back.
    MixedStored,
    /// `in`, made generic, stored to the thread's array and loaded back.
    Loaded,
    /// As `Loaded`, stored twice: no one store decides the load (`canon::forward`).
    LoadedTwice,
    /// As `Loaded`, `in` or null as word 0 of `in` decides.
    LoadedNullable,
    /// `in` stored at byte 0 of the thread's array and another array's address at byte 8, and
    /// byte 0 loaded back.
    TwoSlots,
    /// As `TwoSlots`, loaded back at the float `in[0]` names: either slot.
    AnySlot,
    /// As `Loaded`, the array's float 0 written over it before the load.
    Overwritten,
    /// As `Loaded`, the array's address written to `out[3]` as an integer.
    Escaped,
    /// Field 0 of a `{ptr, i32}` built from `in` and 1.
    Field,
    /// Field 0 of a `{ptr, ptr}` of `in` and the thread's array.
    Fields,
    /// Field 0 of one of two `{ptr, i32}`s, of `in` and of `in + 2`, as word 0 of `in` decides.
    FieldSelect,
    /// As `Field`, of `in` or null as word 0 of `in` decides.
    FieldNullable,
    /// Element 0 of a `[2 x ptr]` of `in` and the thread's array.
    ArrayMixed,
    /// Field 0 of a `{ptr, i32}` loaded from the thread's array.
    FieldLoaded,
    /// `in` stored at field 0 of a thread struct `{ptr, i64, ptr}` beside 7 and null, the struct
    /// copied whole (`memcpy`) into another, and field 0 of the copy loaded back.
    Copied,
    /// As `Copied`, the copy copied whole on into a third struct, whose field 0 is loaded.
    CopiedOn,
    /// As `Copied`, the copy's destination and source each made generic
    /// (`llvm.memcpy.p8.p8.i64`), as an unoptimized program passes a struct by value.
    CopiedByGeneric,
    /// As `CopiedByGeneric`, of a module whose pointers are typed: the pointees, whose names hold a
    /// `.`, are in the declaration's name.
    CopiedByTyped,
    /// As `Copied`, the copy's bytes 4 to 24 only: field 0 straddles the copy's start.
    CopiedPart,
    /// As `Copied`, the copy loaded back at the pointer-sized field the float `in[0]` names.
    CopiedAnywhere,
    /// As `Copied`, the struct one of an array's two, both filled so, that `in[0]` names.
    CopiedElement,
    /// As `CopiedElement`, field 0 of the array's second struct the thread's own array.
    CopiedMixed,
    /// As `MixedStored`, byte 0 of the second array written to `out[3]` too.
    MixedBytes,
}

/// `kernel k(device float* out, device float* in)` with a generic pointer `p` that `held` gives:
/// `out[0] = *p`, `out[1] = is_device_pointer(p)`, `out[2] = is_thread_pointer(p)`.
fn queried(held: Held) -> Result<Entry, Error> {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let f32t = m.float();
    let dev = m.ptr(AddrSpace::Device);
    let thread = m.ptr(AddrSpace::Thread);
    let generic = m.ptr(AddrSpace::Generic);
    let words = m.array(f32t, 4);
    let (zero, one, two) = (
        m.const_int(i32t, 0),
        m.const_int(i32t, 1),
        m.const_int(i32t, 2),
    );
    let (yes, no) = (
        Value::Const(m.constant(f32t, Const::Float(1.0f32.to_bits().into()))),
        Value::Const(m.constant(f32t, Const::Float(0.0f32.to_bits().into()))),
    );
    let null = Value::Const(m.constant(generic, Const::Null));
    let query_ty = m.fn_ty(i1, &[generic]);
    let queries = [AddrSpace::Device, AddrSpace::Thread].map(|space| {
        let name = format!(
            "air.is_{}_pointer",
            if space == AddrSpace::Device {
                "device"
            } else {
                "thread"
            }
        );
        let decl = m.declare(&name, query_ty);
        let op = AirIntrinsic::parse(&name).expect("a space query");
        assert_eq!(
            op,
            AirIntrinsic::PointerSpace(crate::intrinsics::PointerSpace { space })
        );
        Callee::Air { decl, op }
    });
    let fty = m.fn_ty(void, &[dev, dev]);
    let mut f = m.define("k", fty);
    let local = f.push(thread, InstKind::alloca(words, one, None));
    let cast = |f: &mut FunctionBuilder<'_>, v: Value| {
        f.push(generic, InstKind::cast(CastOp::AddrSpaceCast, v))
    };
    let at = |f: &mut FunctionBuilder<'_>, base: Value, k: Value| {
        f.push(
            generic,
            InstKind::Gep {
                src_ty: f32t,
                base,
                indices: Box::new([k]),
                inbounds: true,
            },
        )
    };
    let pick = |f: &mut FunctionBuilder<'_>, t: Value, e: Value| {
        let word = load(f, i32t, arg(1));
        let c = f.push(i1, InstKind::icmp(IntPredicate::Ne, word, zero));
        f.push(generic, InstKind::select(c, t, e))
    };
    let input = cast(&mut f, arg(1));
    let p = match held {
        Held::Device => at(&mut f, input, one),
        Held::Joined => {
            let other = at(&mut f, input, two);
            pick(&mut f, input, other)
        }
        Held::Nullable => pick(&mut f, input, null),
        Held::LocalOrNull => {
            let mine = cast(&mut f, local);
            pick(&mut f, mine, null)
        }
        Held::NullOrLocal => {
            let mine = cast(&mut f, local);
            pick(&mut f, null, mine)
        }
        Held::Mixed => {
            let mine = cast(&mut f, local);
            pick(&mut f, input, mine)
        }
        Held::MixedStored | Held::MixedBytes => {
            let mine = cast(&mut f, local);
            let either = pick(&mut f, input, mine);
            let other = f.push(thread, InstKind::alloca(words, one, None));
            store(&mut f, either, other);
            store(&mut f, either, other);
            if held == Held::MixedBytes {
                let i8t = f.module().int(8);
                let byte = load(&mut f, i8t, other);
                let three = f.module().const_int(i32t, 3);
                let o = f.push(
                    dev,
                    InstKind::Gep {
                        src_ty: f32t,
                        base: arg(0),
                        indices: Box::new([three]),
                        inbounds: true,
                    },
                );
                store(&mut f, byte, o);
            }
            load(&mut f, generic, other)
        }
        Held::Loaded => {
            store(&mut f, input, local);
            load(&mut f, generic, local)
        }
        Held::LoadedTwice => {
            store(&mut f, input, local);
            store(&mut f, input, local);
            load(&mut f, generic, local)
        }
        Held::LoadedNullable => {
            let either = pick(&mut f, input, null);
            store(&mut f, either, local);
            load(&mut f, generic, local)
        }
        Held::TwoSlots | Held::AnySlot => {
            store(&mut f, input, local);
            let other = f.push(thread, InstKind::alloca(words, one, None));
            let theirs = cast(&mut f, other);
            let second = f.push(
                thread,
                InstKind::Gep {
                    src_ty: f32t,
                    base: local,
                    indices: Box::new([two]),
                    inbounds: true,
                },
            );
            store(&mut f, theirs, second);
            let from = if held == Held::AnySlot {
                let word = load(&mut f, i32t, arg(1));
                f.push(
                    thread,
                    InstKind::Gep {
                        src_ty: f32t,
                        base: local,
                        indices: Box::new([word]),
                        inbounds: true,
                    },
                )
            } else {
                local
            };
            load(&mut f, generic, from)
        }
        Held::Overwritten => {
            store(&mut f, input, local);
            store(&mut f, yes, local);
            load(&mut f, generic, local)
        }
        Held::Escaped => {
            store(&mut f, input, local);
            let i64t = f.module().int(64);
            let bits = f.push(i64t, InstKind::cast(CastOp::PtrToInt, local));
            let three = f.module().const_int(i32t, 3);
            let o = f.push(
                dev,
                InstKind::Gep {
                    src_ty: f32t,
                    base: arg(0),
                    indices: Box::new([three]),
                    inbounds: true,
                },
            );
            store(&mut f, bits, o);
            load(&mut f, generic, local)
        }
        Held::Copied
        | Held::CopiedOn
        | Held::CopiedByGeneric
        | Held::CopiedByTyped
        | Held::CopiedPart
        | Held::CopiedAnywhere
        | Held::CopiedElement
        | Held::CopiedMixed => {
            let i8t = f.module().int(8);
            let i64t = f.module().int(64);
            let fields = f.module().struct_ty(&[generic, i64t, generic]);
            let typed = "llvm.memcpy.p8s_struct.Pairs.p8s_struct.Pairs.i64";
            let (name, space, end) = match held {
                Held::CopiedByGeneric => ("llvm.memcpy.p8.p8.i64", AddrSpace::Generic, generic),
                Held::CopiedByTyped => (typed, AddrSpace::Generic, generic),
                _ => ("llvm.memcpy.p0.p0.i64", AddrSpace::Thread, thread),
            };
            let copy_ty = f.module().fn_ty(void, &[end, end, i64t, i1]);
            let decl = f.module().declare(name, copy_ty);
            let op = LlvmIntrinsic::Memcpy {
                dst: space,
                src: space,
                len: Elem::I64,
                volatile: false,
                overlaps: false,
            };
            let object =
                |f: &mut FunctionBuilder<'_>| f.push(thread, InstKind::alloca(fields, one, None));
            // Byte `k` of `base`.
            let byte = |f: &mut FunctionBuilder<'_>, base: Value, k: u64| {
                let k = f.module().const_int(i64t, k);
                f.push(
                    thread,
                    InstKind::Gep {
                        src_ty: i8t,
                        base,
                        indices: Box::new([k]),
                        inbounds: true,
                    },
                )
            };
            let copy = |f: &mut FunctionBuilder<'_>, dst: Value, src: Value, len: u64| {
                let len = f.module().const_int(i64t, len);
                let volatile = f.module().const_int(i1, 0);
                call(
                    f,
                    void,
                    Callee::Llvm { decl, op },
                    &[dst, src, len, volatile],
                );
            };
            let elements = matches!(held, Held::CopiedElement | Held::CopiedMixed);
            let first = if elements {
                let two = f.module().array(fields, 2);
                f.push(thread, InstKind::alloca(two, one, None))
            } else {
                object(&mut f)
            };
            let mine = cast(&mut f, local);
            for k in 0..=u64::from(elements) {
                let start = byte(&mut f, first, 24 * k);
                let given = if k == 1 && held == Held::CopiedMixed {
                    mine
                } else {
                    input
                };
                store(&mut f, given, start);
                let seven = f.module().const_int(i64t, 7);
                let count = byte(&mut f, first, 24 * k + 8);
                store(&mut f, seven, count);
                let last = byte(&mut f, first, 24 * k + 16);
                store(&mut f, null, last);
            }
            let second = object(&mut f);
            let first = if elements {
                let word = load(&mut f, i32t, arg(1));
                f.push(
                    thread,
                    InstKind::Gep {
                        src_ty: fields,
                        base: first,
                        indices: Box::new([word]),
                        inbounds: true,
                    },
                )
            } else {
                first
            };
            if held == Held::CopiedPart {
                let (to, from) = (byte(&mut f, second, 4), byte(&mut f, first, 4));
                copy(&mut f, to, from, 20);
            } else if matches!(held, Held::CopiedByGeneric | Held::CopiedByTyped) {
                let (to, from) = (cast(&mut f, second), cast(&mut f, first));
                copy(&mut f, to, from, 24);
            } else {
                copy(&mut f, second, first, 24);
            }
            let read = if held == Held::CopiedOn {
                let third = object(&mut f);
                copy(&mut f, third, second, 24);
                third
            } else {
                second
            };
            let from = if held == Held::CopiedAnywhere {
                let word = load(&mut f, i32t, arg(1));
                f.push(
                    thread,
                    InstKind::Gep {
                        src_ty: generic,
                        base: read,
                        indices: Box::new([word]),
                        inbounds: true,
                    },
                )
            } else {
                read
            };
            load(&mut f, generic, from)
        }
        Held::Field
        | Held::Fields
        | Held::FieldSelect
        | Held::FieldNullable
        | Held::ArrayMixed
        | Held::FieldLoaded => {
            let pair = f.module().struct_ty(&[generic, i32t]);
            let both = f.module().struct_ty(&[generic, generic]);
            let array = f.module().array(generic, 2);
            // `val` inserted at field or element `k` of `agg`, or of the type's poison.
            let insert = |f: &mut FunctionBuilder<'_>, ty, agg: Option<Value>, val, k: u32| {
                let agg =
                    agg.unwrap_or_else(|| Value::Const(f.module().constant(ty, Const::Poison)));
                f.push(
                    ty,
                    InstKind::InsertValue {
                        agg,
                        val,
                        indices: Box::new([k]),
                    },
                )
            };
            let agg = match held {
                Held::Field => {
                    let s = insert(&mut f, pair, None, input, 0);
                    insert(&mut f, pair, Some(s), one, 1)
                }
                Held::Fields => {
                    let mine = cast(&mut f, local);
                    let s = insert(&mut f, both, None, mine, 1);
                    insert(&mut f, both, Some(s), input, 0)
                }
                Held::FieldSelect => {
                    let other = at(&mut f, input, two);
                    let a = insert(&mut f, pair, None, input, 0);
                    let b = insert(&mut f, pair, None, other, 0);
                    let word = load(&mut f, i32t, arg(1));
                    let c = f.push(i1, InstKind::icmp(IntPredicate::Ne, word, zero));
                    f.push(pair, InstKind::select(c, a, b))
                }
                Held::FieldNullable => {
                    let either = pick(&mut f, input, null);
                    insert(&mut f, pair, None, either, 0)
                }
                Held::ArrayMixed => {
                    let mine = cast(&mut f, local);
                    let s = insert(&mut f, array, None, input, 0);
                    insert(&mut f, array, Some(s), mine, 1)
                }
                _ => load(&mut f, pair, local),
            };
            f.push(
                generic,
                InstKind::ExtractValue {
                    agg,
                    indices: Box::new([0]),
                },
            )
        }
    };
    let x = match held {
        Held::LocalOrNull | Held::NullOrLocal => no,
        _ => load(&mut f, f32t, p),
    };
    store(&mut f, x, arg(0));
    for (k, callee) in queries.into_iter().enumerate() {
        let b = call(&mut f, i1, callee, &[p]);
        let v = f.push(f32t, InstKind::select(b, yes, no));
        let k = f.module().const_int(i32t, k as u64 + 1);
        let o = f.push(
            dev,
            InstKind::Gep {
                src_ty: f32t,
                base: arg(0),
                indices: Box::new([k]),
                inbounds: true,
            },
        );
        store(&mut f, v, o);
    }
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(vec![kernel(k, vec![buffer(0, 0), buffer(1, 1)])], vec![]);
    specialize(module, &abi, &request(&[]), &mut meter())
}

/// Whether any instruction of the specialized entry names the generic space in its type or in an
/// operand's, at any depth of an aggregate or a vector.
fn names_generic(e: &Entry) -> bool {
    let types = e.module.types();
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    fn holds(types: &crate::ir::TypeTable, t: TypeId) -> bool {
        match types.get(t) {
            Some(Type::Ptr { space }) => *space == AddrSpace::Generic,
            Some(Type::Array { elem, .. } | Type::Vector { elem, .. }) => holds(types, *elem),
            Some(Type::Struct { fields, .. }) => fields.iter().any(|&f| holds(types, f)),
            _ => false,
        }
    }
    let generic = |t: Option<TypeId>| t.is_some_and(|t| holds(types, t));
    body.insts.values().any(|inst| {
        let mut any = generic(Some(inst.ty));
        inst.kind.for_each_value(|v| {
            any |= match v {
                Value::Inst(i) => generic(body.insts.get(i).map(|x| x.ty)),
                Value::Const(c) => generic(e.module.consts().ty(c)),
                Value::Arg(_) => false,
            };
        });
        any
    })
}

/// The constant floats the entry stores, in order (`None` for a value the run computes).
fn stored(e: &Entry) -> Vec<Option<f32>> {
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    body.insts
        .values()
        .filter_map(|inst| match inst.kind {
            InstKind::Store { val, .. } => Some(match val {
                Value::Const(c) => match e.module.consts().get(c).map(|k| &k.value) {
                    Some(Const::Float(bits)) => Some(f32::from_bits(*bits as u32)),
                    _ => None,
                },
                _ => None,
            }),
            _ => None,
        })
        .collect()
}

/// Whether `e` refuses a generic pointer for `how`, at an instruction of the kernel.
fn refused(e: Result<Entry, Error>, how: GenericPointer) -> bool {
    match &e {
        Err(Error::Unsupported(u)) => {
            let at = u.location.as_ref().and_then(|l| l.in_function());
            u.feature == Feature::GenericPointer(how)
                && at.is_some_and(|(f, _, i)| *f == DiagName::new("k") && i.is_some())
        }
        _ => false,
    }
}

#[test]
fn a_generic_pointer_of_one_space_is_that_space_s_pointer() {
    for held in [Held::Device, Held::Joined] {
        let e = queried(held).unwrap_or_else(|e| panic!("{held:?}: {e}"));
        assert!(!names_generic(&e), "{held:?}: {}", body_text(&e));
        // `*p` is read; the queries answer device, not thread.
        assert_eq!(
            stored(&e)[1..],
            [Some(1.0), Some(0.0)],
            "{held:?}: {}",
            body_text(&e)
        );
    }
}

#[test]
fn a_query_of_a_pointer_a_null_may_reach_asks_whether_it_is_null() {
    let e = queried(Held::Nullable).unwrap_or_else(|e| panic!("{e}"));
    assert!(!names_generic(&e), "{}", body_text(&e));
    let text = body_text(&e);
    // The device query compares the device pointer with the device null.
    assert!(
        text.lines()
            .any(|l| l.contains("icmp ne") && l.contains("ptr addrspace(1) zeroinitializer")),
        "{text}"
    );
    // The device query is the run's; the thread query is false.
    assert_eq!(stored(&e)[1..], [None, Some(0.0)], "{text}");
}

/// A thread pointer or null, as a condition picks, is not null exactly where the condition picks
/// the thread pointer: the thread query is that condition, and the pointer select, read by the
/// queries alone, goes.
#[test]
fn a_query_of_a_variable_or_null_is_the_condition_that_picks() {
    for held in [Held::LocalOrNull, Held::NullOrLocal] {
        let e = queried(held).unwrap_or_else(|e| panic!("{held:?}: {e}"));
        let text = body_text(&e);
        assert!(!names_generic(&e), "{held:?}: {text}");
        assert!(
            !text
                .lines()
                .any(|l| l.contains("select") && l.contains("ptr")),
            "{held:?}: {text}"
        );
        // The device query is false; the thread query is the run's condition.
        assert_eq!(stored(&e), [Some(0.0), Some(0.0), None], "{held:?}: {text}");
    }
}

/// A device or a thread pointer, as word 0 of `in` picks, is read by one load a space, each in an
/// arm of a branch on which it is, never both; the queries are the run's.
#[test]
fn a_generic_pointer_of_two_spaces_is_read_in_the_arm_of_its_space() {
    let e = queried(Held::Mixed).unwrap_or_else(|e| panic!("{e}"));
    let text = body_text(&e);
    assert!(!names_generic(&e), "{text}");
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let reads = |at: BlockId| {
        let block = body.blocks.get(at).unwrap();
        let load = |i: InstId| match body.insts.get(i).map(|i| &i.kind) {
            Some(InstKind::Load { ptr, .. }) => body.value_ty(e.module.consts(), &[], *ptr),
            _ => None,
        };
        block.inst_ids().filter_map(load).collect::<Vec<_>>()
    };
    let arms: Vec<Vec<TypeId>> = body
        .blocks
        .ids()
        .filter_map(|b| match body.terminator(b).map(|t| &t.kind) {
            Some(InstKind::CondBr { t, f, .. }) => Some([reads(*t), reads(*f)]),
            _ => None,
        })
        .flatten()
        .collect();
    let [device, thread] = &arms[..] else {
        panic!("one branch: {text}");
    };
    let space = |t: &TypeId| match e.module.types().get(*t) {
        Some(Type::Ptr { space }) => *space,
        other => panic!("{other:?}"),
    };
    assert!(
        matches!(&device[..], [t] if space(t) == AddrSpace::Device)
            && matches!(&thread[..], [t] if space(t) == AddrSpace::Thread),
        "{text}"
    );
    assert_eq!(stored(&e), [None, None, None], "{text}");
}

#[test]
fn thread_memory_holds_a_pointer_of_two_spaces_as_its_tag_and_a_pointer_of_each() {
    for held in [
        Held::MixedStored,
        Held::MixedBytes,
        Held::AnySlot,
        Held::CopiedMixed,
    ] {
        let e = queried(held).unwrap_or_else(|e| panic!("{held:?}: {e}"));
        let text = body_text(&e);
        assert!(!names_generic(&e), "{held:?}: {text}");
        // The memory of the tags and of each space's pointers, beside the original. Where the slot is
        // known, its stores' value is read in place of it, and that memory goes.
        let known = matches!(held, Held::MixedStored | Held::MixedBytes);
        let least = if known { 2 } else { 4 };
        assert!(
            text.matches(" = alloca ").count() >= least,
            "{held:?}: {text}"
        );
        // Where its bytes are read, the pointer's address is stored for them too.
        let addresses = text.matches("ptrtoint").count();
        assert_eq!(
            addresses,
            if held == Held::MixedBytes { 4 } else { 0 },
            "{held:?}: {text}"
        );
        // Both ends of a copy have them: the tags are copied, and each of the two spaces' pointers.
        let copies = text.matches("[llvm Memcpy").count();
        assert_eq!(
            copies,
            if held == Held::CopiedMixed { 3 } else { 0 },
            "{held:?}: {text}"
        );
    }
}

#[test]
fn a_generic_pointer_of_memory_or_of_an_array_of_two_spaces_is_refused() {
    assert!(refused(queried(Held::Overwritten), GenericPointer::Memory));
    assert!(refused(queried(Held::Escaped), GenericPointer::Memory));
    // An array's elements share one space.
    assert!(refused(
        queried(Held::ArrayMixed),
        GenericPointer::TwoSpaces
    ));
    assert!(refused(queried(Held::FieldLoaded), GenericPointer::Memory));
}

/// A generic pointer an aggregate holds is in the group of what its field takes: a device
/// pointer, through one field of two of different spaces and through a `select` of two
/// aggregates. Where no null reaches the field, the queries are answered; where one may, the
/// device query compares the pointer with the device null.
#[test]
fn a_generic_pointer_an_aggregate_holds_is_its_field_s_space() {
    for (held, device) in [
        (Held::Field, Some(1.0)),
        (Held::Fields, Some(1.0)),
        (Held::FieldSelect, Some(1.0)),
        (Held::FieldNullable, None),
    ] {
        let e = queried(held).unwrap_or_else(|e| panic!("{held:?}: {e}"));
        let text = body_text(&e);
        assert!(!names_generic(&e), "{held:?}: {text}");
        let compared = text
            .lines()
            .any(|l| l.contains("icmp ne") && l.contains("ptr addrspace(1) zeroinitializer"));
        assert_eq!(compared, device.is_none(), "{held:?}: {text}");
        let words = stored(&e);
        assert_eq!(
            words[words.len().saturating_sub(2)..],
            [device, Some(0.0)],
            "{held:?}: {text}"
        );
    }
}

/// A generic pointer loaded from a slot of thread memory whose every access is visible is in the
/// group of the pointers stored there: a device pointer. Where no null is stored there, the
/// queries are answered; where one may be, the device query compares the pointer with the device
/// null. The pointer is read as the one stored, whether one store writes the slot, before the space is
/// decided, or several, once it is (`canon::forward`): no load is left.
#[test]
fn a_generic_pointer_loaded_from_a_thread_slot_is_its_stores_space_s() {
    for (held, device, kept) in [
        (Held::Loaded, Some(1.0), false),
        (Held::LoadedTwice, Some(1.0), false),
        (Held::TwoSlots, Some(1.0), false),
        (Held::LoadedNullable, None, false),
    ] {
        let e = queried(held).unwrap_or_else(|e| panic!("{held:?}: {e}"));
        let text = body_text(&e);
        assert!(!names_generic(&e), "{held:?}: {text}");
        assert_eq!(
            text.contains("load ptr addrspace(1),"),
            kept,
            "{held:?}: {text}"
        );
        let compared = text
            .lines()
            .any(|l| l.contains("icmp ne") && l.contains("ptr addrspace(1) zeroinitializer"));
        assert_eq!(compared, device.is_none(), "{held:?}: {text}");
        // The queries' words come last, after the slots' stores and `*p`'s.
        let words = stored(&e);
        assert_eq!(
            words[words.len().saturating_sub(2)..],
            [device, Some(0.0)],
            "{held:?}: {text}"
        );
    }
}

/// A generic pointer stored into a thread struct that is copied whole, and on again, is loaded
/// from the copy as the pointer stored: a device pointer, its queries answered. The null stored
/// at another field of the struct does not reach it, and neither does the integer beside it, where
/// the struct is an element the run picks of an array of them. A copy between generic pointers is
/// one between their spaces' pointers, in its declaration's name too.
#[test]
fn a_generic_pointer_in_a_struct_copied_whole_keeps_its_space() {
    for held in [
        Held::Copied,
        Held::CopiedOn,
        Held::CopiedElement,
        Held::CopiedByGeneric,
        Held::CopiedByTyped,
    ] {
        let e = queried(held).unwrap_or_else(|e| panic!("{held:?}: {e}"));
        let text = body_text(&e);
        assert!(!names_generic(&e), "{held:?}: {text}");
        assert!(text.contains("[llvm Memcpy"), "{held:?}: {text}");
        let named = |l: &&str| l.contains("\"llvm.memcpy.") && !l.contains(".p8");
        assert!(text.lines().filter(named).count() == 1, "{held:?}: {text}");
        assert!(
            text.contains("\"llvm.memcpy.p0.p0.i64\""),
            "{held:?}: {text}"
        );
        assert!(
            !text
                .lines()
                .any(|l| l.contains("icmp ne") && l.contains("ptr addrspace(1) zeroinitializer")),
            "{held:?}: {text}"
        );
        let words = stored(&e);
        assert_eq!(
            words[words.len().saturating_sub(2)..],
            [Some(1.0), Some(0.0)],
            "{held:?}: {text}"
        );
    }
}

/// A copy that splits a slot, or into a struct read at an offset only the run knows, writes
/// bytes the translation does not read as the pointer stored: the load is refused as memory.
#[test]
fn a_copy_that_splits_a_slot_or_meets_an_unknown_offset_is_refused() {
    for held in [Held::CopiedPart, Held::CopiedAnywhere] {
        assert!(
            refused(queried(held), GenericPointer::Memory),
            "{held:?}: {:?}",
            queried(held).map(|e| body_text(&e))
        );
    }
}
