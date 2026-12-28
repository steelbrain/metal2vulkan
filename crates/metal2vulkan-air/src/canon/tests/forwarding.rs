//! Thread-memory forwarding (`canon::forward`): a load of a stack allocation that one dominating
//! store wrote reads the stored value, and an allocation no read is left of goes with its stores.
//! Each kernel reads two per-thread values `a` and `b` and writes what it computes to `out`; a
//! load the pass must keep shows as a `load` in the specialized body.

use super::*;
use crate::intrinsics::{Elem, LlvmIntrinsic};
use crate::ir::{CallAttrs, ParamAttrs};

/// How [`kernel_of`]'s kernel writes and reads its private `int x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// A closure `{ int* }` holds `&x`; the read goes through the pointer loaded back from it,
    /// as a lambda capturing `x` by reference reads it once inlined.
    Closure,
    /// `x = a`, then `x = b` under a branch on `a`, then the read after the branches join.
    TwoStores,
    /// `x = a` under a branch on `a` only, then the read after the branches join.
    NotDominating,
    /// `x = a`, then `&x` also stored to `out` as an integer, then the read.
    Escaped,
    /// `x` is a `long` written whole, then read as the `int` at its offset 0.
    Part,
    /// `x = a`, then `memcpy(&x, &y, 4)` from a private `int y = b`, then the read.
    Copied,
    /// The read, then `x = a`, in the one block.
    ReadFirst,
    /// `x` is a `long` holding `out`'s bits, read back and turned back into a pointer, which `a` is
    /// stored through; the kernel's value is `b`.
    Bits,
    /// `x` is a `{ int*, int }` stored whole as `{ out, a }`, then read whole and its `int` taken.
    Pair,
    /// `x` is a `thread int*` set to null, read back and compared with null.
    NullSlot,
}

/// `kernel k(int a, int b, device int* out)` that stores and reads its private `x` as `shape`
/// says, and stores what it read to `out`.
fn kernel_of(shape: Shape) -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let i64t = m.int(64);
    let dev = m.ptr(AddrSpace::Device);
    let thread = m.ptr(AddrSpace::Thread);
    let closure_ty = m.struct_ty(&[thread]);
    let pair = m.struct_ty(&[dev, i32t]);
    let fty = m.fn_ty(void, &[i32t, i32t, dev]);
    let memcpy_ty = m.fn_ty(void, &[thread, thread, i64t, i1]);
    let memcpy = m.declare("llvm.memcpy.p0.p0.i64", memcpy_ty);
    let one = m.const_int(i32t, 1);
    let zero32 = m.const_int(i32t, 0);
    let zero = m.const_int(i64t, 0);
    let four = m.const_int(i64t, 4);
    let no = m.const_int(i1, 0);
    let mut f = m.define("k", fty);
    let alloca =
        |f: &mut FunctionBuilder<'_>, ty: TypeId| f.push(thread, InstKind::alloca(ty, one, None));
    let wide = matches!(shape, Shape::Part | Shape::Bits);
    let x = match shape {
        Shape::Pair => alloca(&mut f, pair),
        Shape::NullSlot => alloca(&mut f, thread),
        _ if wide => alloca(&mut f, i64t),
        _ => alloca(&mut f, i32t),
    };
    let read = match shape {
        Shape::Closure => {
            store(&mut f, arg(0), x);
            let cl = alloca(&mut f, closure_ty);
            let field = f.push(
                thread,
                InstKind::Gep {
                    src_ty: closure_ty,
                    base: cl,
                    indices: [zero, zero32].into(),
                    inbounds: true,
                },
            );
            store(&mut f, x, field);
            let p = load(&mut f, thread, field);
            load(&mut f, i32t, p)
        }
        Shape::TwoStores | Shape::NotDominating => {
            if shape == Shape::TwoStores {
                store(&mut f, arg(0), x);
            }
            let c = f.push(i1, InstKind::icmp(IntPredicate::Eq, arg(0), zero32));
            let (t, join) = (f.block(), f.block());
            f.cond_br(c, t, join);
            f.switch_to(t);
            let v = if shape == Shape::TwoStores {
                arg(1)
            } else {
                arg(0)
            };
            store(&mut f, v, x);
            f.br(join);
            f.switch_to(join);
            load(&mut f, i32t, x)
        }
        Shape::Escaped => {
            store(&mut f, arg(0), x);
            let a = f.push(i64t, InstKind::cast(CastOp::PtrToInt, x));
            store(&mut f, a, arg(2));
            load(&mut f, i32t, x)
        }
        Shape::Part => {
            let wide = f.push(i64t, InstKind::cast(CastOp::ZExt, arg(0)));
            store(&mut f, wide, x);
            load(&mut f, i32t, x)
        }
        Shape::Copied => {
            store(&mut f, arg(0), x);
            let y = alloca(&mut f, i32t);
            store(&mut f, arg(1), y);
            let op = LlvmIntrinsic::Memcpy {
                dst: AddrSpace::Thread,
                src: AddrSpace::Thread,
                len: Elem::I64,
                volatile: false,
                overlaps: false,
            };
            call(
                &mut f,
                void,
                Callee::Llvm { decl: memcpy, op },
                &[x, y, four, no],
            );
            load(&mut f, i32t, x)
        }
        Shape::ReadFirst => {
            let v = load(&mut f, i32t, x);
            store(&mut f, arg(0), x);
            v
        }
        Shape::Bits => {
            let bits = f.push(i64t, InstKind::cast(CastOp::PtrToInt, arg(2)));
            store(&mut f, bits, x);
            let w = load(&mut f, i64t, x);
            let q = f.push(dev, InstKind::cast(CastOp::IntToPtr, w));
            store(&mut f, arg(0), q);
            arg(1)
        }
        Shape::Pair => {
            let poison = Value::Const(f.module().constant(pair, Const::Poison));
            let mut agg = poison;
            for (val, k) in [(arg(2), 0), (arg(0), 1)] {
                agg = f.push(
                    pair,
                    InstKind::InsertValue {
                        agg,
                        val,
                        indices: Box::new([k]),
                    },
                );
            }
            store(&mut f, agg, x);
            let whole = load(&mut f, pair, x);
            f.push(
                i32t,
                InstKind::ExtractValue {
                    agg: whole,
                    indices: Box::new([1]),
                },
            )
        }
        Shape::NullSlot => {
            let null = Value::Const(f.module().constant(thread, Const::Null));
            store(&mut f, null, x);
            let p = load(&mut f, thread, x);
            let c = f.push(i1, InstKind::icmp(IntPredicate::Eq, p, null));
            f.push(i32t, InstKind::cast(CastOp::ZExt, c))
        }
    };
    store(&mut f, read, arg(2));
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let builtin = |param: u32, name: &str| ParamBinding {
        param,
        role: ParamRole::Builtin(crate::abi::Builtin::ThreadPositionInGrid),
        unused: false,
        predicate: None,
        ty: ArgTypeInfo::default(),
        name: Some(DiagName::new(name)),
    };
    let params = vec![builtin(0, "a"), builtin(1, "b"), buffer(2, 0)];
    let abi = abi(vec![kernel(k, params)], Vec::new());
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

/// A lambda's closure holding `&x`, read back through the pointer it holds, is read as `x`'s own
/// address, and `x`'s one store as its value: no allocation, load or private store is left, and
/// `out` gets `a` itself.
#[test]
fn a_closure_of_captured_addresses_reads_as_the_captured_values() {
    let text = body_text(&kernel_of(Shape::Closure));
    assert!(!text.contains("alloca"), "{text}");
    assert!(!text.contains("load"), "{text}");
    assert_eq!(text.matches("store ").count(), 1, "{text}");
    assert!(text.contains("store %a0,"), "{text}");
}

/// A pointer's bits stored, read back and turned back into a pointer of its type are the pointer
/// itself: `a` is stored to `out` directly, with no allocation or `inttoptr` left.
#[test]
fn a_pointer_s_bits_read_back_as_a_pointer_are_the_pointer() {
    let text = body_text(&kernel_of(Shape::Bits));
    assert!(!text.contains("alloca"), "{text}");
    assert!(!text.contains("inttoptr"), "{text}");
    assert!(text.contains("store %a0, %a2,"), "{text}");
    assert!(text.contains("store %a1, %a2,"), "{text}");
}

/// A load of an aggregate that holds a pointer reads what was stored of each member: the number goes
/// to `out` directly, with no allocation left.
#[test]
fn a_load_of_an_aggregate_holding_a_pointer_reads_its_members_values() {
    let text = body_text(&kernel_of(Shape::Pair));
    assert!(!text.contains("alloca"), "{text}");
    assert!(text.contains("store %a0, %a2,"), "{text}");
}

/// A load of a thread pointer one store set to null stays, and its allocation with it: lowering holds
/// a thread pointer's null only in memory.
#[test]
fn a_load_of_a_thread_null_stays() {
    let text = body_text(&kernel_of(Shape::NullSlot));
    assert!(text.contains("alloca"), "{text}");
}

/// A field two stores write is the value of the store the run passed last, a PHI where the ways
/// with either meet, and what no store wrote is zero: no allocation or private access is left.
#[test]
fn a_field_several_stores_write_reads_as_a_phi_of_their_values() {
    for (shape, reads) in [
        (Shape::TwoStores, "phi i32 [%a0, bb0], [%a1, bb1]"),
        (Shape::ReadFirst, "store i32 zeroinitializer,"),
    ] {
        let text = body_text(&kernel_of(shape));
        assert!(!text.contains("alloca"), "{shape:?}: {text}");
        assert!(!text.contains("load"), "{shape:?}: {text}");
        assert_eq!(text.matches("store ").count(), 1, "{shape:?}: {text}");
        assert!(text.contains(reads), "{shape:?}: {text}");
    }
}

/// A load neither rule covers stays a load of its allocation: one of an address that escapes, of a
/// part of a wider store, of a field a copy writes too, and of a field whose PHI would be more
/// moves than its one store and one load.
#[test]
fn a_load_of_bytes_not_read_as_a_value_stays() {
    for shape in [
        Shape::Escaped,
        Shape::Part,
        Shape::Copied,
        Shape::NotDominating,
    ] {
        let text = body_text(&kernel_of(shape));
        assert!(text.contains("alloca"), "{shape:?}: {text}");
        assert!(text.contains("load i32"), "{shape:?}: {text}");
    }
}

/// `kernel k(device i64 *out, device i64 *idx)` that stores the address of a constant global of
/// `space` in a private `{ T* }` and loads it back, then loads a sampler state's address from the
/// global and stores the `i64` that is there to `out`. The global is a `{ constant i64* }` holding
/// the address of state 0 (111), or where `table`, a `{ [2 x { constant i64* }] }` of states 0 and
/// 1 (222) read at `idx[0]`.
fn stored_global(space: AddrSpace, table: bool) -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i32t = m.int(32);
    let i64t = m.int(64);
    let dev = m.ptr(AddrSpace::Device);
    let cptr = m.ptr(AddrSpace::Constant);
    let to = m.ptr(space);
    let thread = m.ptr(AddrSpace::Thread);
    let sampler = m.struct_ty(&[cptr]);
    let elements = [111, 222].map(|state| {
        let v = m.constant(i64t, Const::Int(state));
        let g = constant_global(
            &mut m,
            &format!("state{state}"),
            i64t,
            AddrSpace::Constant,
            v,
        );
        let addr = m.constant(cptr, Const::GlobalAddr(g));
        m.constant(sampler, Const::Aggregate(Box::new([addr])))
    });
    let (ty, init) = match table {
        true => {
            let array = m.array(sampler, 2);
            let all = m.constant(array, Const::Aggregate(Box::new(elements)));
            let ty = m.struct_ty(&[array]);
            (ty, m.constant(ty, Const::Aggregate(Box::new([all]))))
        }
        false => (sampler, elements[0]),
    };
    let global = constant_global(&mut m, "samplers", ty, space, init);
    let global = m.constant(to, Const::GlobalAddr(global));
    let closure = m.struct_ty(&[to]);
    let (one, zero32, zero) = (
        m.const_int(i32t, 1),
        m.const_int(i32t, 0),
        m.const_int(i64t, 0),
    );
    let fty = m.fn_ty(void, &[dev, dev]);
    let mut f = m.define("k", fty);
    let held = f.push(thread, InstKind::alloca(closure, one, None));
    store(&mut f, Value::Const(global), held);
    let read = load(&mut f, to, held);
    let indices: Box<[Value]> = match table {
        true => {
            let i = load(&mut f, i64t, arg(1));
            [zero, zero32, i, zero32].into()
        }
        false => [zero, zero32].into(),
    };
    let field = f.push(
        to,
        InstKind::Gep {
            src_ty: ty,
            base: read,
            indices,
            inbounds: true,
        },
    );
    let state = load(&mut f, cptr, field);
    let word = load(&mut f, i64t, state);
    store(&mut f, word, arg(0));
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(
        vec![kernel(k, vec![buffer(0, 0), buffer(1, 1)])],
        Vec::new(),
    );
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

/// The address of a constant sampler struct kept in thread memory and loaded back is the struct's
/// own, and the state's address loaded from its field the field's constant: no allocation and no
/// load of a pointer is left, whichever space the struct is in. One of a table of them, at an
/// index the run reads, is the choice between the two states' addresses.
#[test]
fn a_constant_struct_reached_through_thread_memory_reads_as_its_fields_constant() {
    for space in [AddrSpace::Constant, AddrSpace::Thread] {
        let text = body_text(&stored_global(space, false));
        for gone in ["alloca", "getelementptr", "load ptr", "222"] {
            assert!(!text.contains(gone), "{space:?}: {gone}: {text}");
        }
        assert!(text.contains("111"), "{space:?}: {text}");
        let text = body_text(&stored_global(space, true));
        for gone in ["alloca", "getelementptr", "load ptr"] {
            assert!(!text.contains(gone), "a table in {space:?}: {gone}: {text}");
        }
        assert_eq!(text.matches(" = select ").count(), 1, "{space:?}: {text}");
    }
}

/// How [`copied_struct`]'s kernel fills its struct, and what else reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Copies {
    /// Two copies in a chain, each stating the struct's alignment.
    Chain,
    /// The same, with one word of the last struct written between the copy and its read.
    Changed,
    /// Two copies that state no alignment.
    Unaligned,
    /// The chain, whose last struct is copied whole into a buffer too.
    Kept,
    /// A fill of zeros, and the word read.
    Zeros,
}

/// `kernel k(device S *in, device int *out)`, `S` a `{ device int *to; int x, y; }`, that copies
/// `*in` into a private `S`, that one into another as `how` says, and stores the last one's `x`
/// through its `to`; under [`Copies::Zeros`] it stores the `x` of a private `S` of zeros to `out`.
fn copied_struct(how: Copies) -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let (i1, i8t) = (m.int(1), m.int(8));
    let i32t = m.int(32);
    let i64t = m.int(64);
    let dev = m.ptr(AddrSpace::Device);
    let thread = m.ptr(AddrSpace::Thread);
    let s = m.struct_ty(&[dev, i32t, i32t]);
    let one = m.const_int(i32t, 1);
    let sixteen = m.const_int(i64t, 16);
    let eight = m.const_int(i64t, 8);
    let (no, zero) = (m.const_int(i1, 0), m.const_int(i8t, 0));
    let [[within, into], [out_of, _]] = [AddrSpace::Thread, AddrSpace::Device].map(|space| {
        let to = m.ptr(space);
        [AddrSpace::Thread, AddrSpace::Device].map(|from| {
            let source = m.ptr(from);
            let ty = m.fn_ty(void, &[to, source, i64t, i1]);
            let name = |s| if s == AddrSpace::Thread { 0 } else { 1 };
            let decl = m.declare(
                &format!("llvm.memcpy.p{}.p{}.i64", name(space), name(from)),
                ty,
            );
            let op = LlvmIntrinsic::Memcpy {
                dst: space,
                src: from,
                len: Elem::I64,
                volatile: false,
                overlaps: false,
            };
            Callee::Llvm { decl, op }
        })
    });
    let set_ty = m.fn_ty(void, &[thread, i8t, i64t, i1]);
    let set = Callee::Llvm {
        decl: m.declare("llvm.memset.p0.i64", set_ty),
        op: LlvmIntrinsic::Memset {
            dst: AddrSpace::Thread,
            len: Elem::I64,
            volatile: false,
        },
    };
    let fty = m.fn_ty(void, &[dev, dev]);
    let mut f = m.define("k", fty);
    let whole = |f: &mut FunctionBuilder<'_>, callee: Callee, args: &[Value]| {
        let mut call = Call::plain(callee, args);
        if how != Copies::Unaligned {
            let of = |align| ParamAttrs {
                align: Align::from_bytes(align),
                ..ParamAttrs::default()
            };
            call.attrs = Some(Box::new(CallAttrs {
                params: Box::new([of(8), of(8)]),
                ..CallAttrs::default()
            }));
        }
        f.push(void, InstKind::Call(Box::new(call)));
    };
    let last = f.push(thread, InstKind::alloca(s, one, None));
    let at = |f: &mut FunctionBuilder<'_>| {
        f.push(
            thread,
            InstKind::Gep {
                src_ty: i8t,
                base: last,
                indices: [eight].into(),
                inbounds: true,
            },
        )
    };
    let to = if how == Copies::Zeros {
        whole(&mut f, set, &[last, zero, sixteen, no]);
        arg(1)
    } else {
        let first = f.push(thread, InstKind::alloca(s, one, None));
        whole(&mut f, into, &[first, arg(0), sixteen, no]);
        whole(&mut f, within, &[last, first, sixteen, no]);
        if how == Copies::Changed {
            let x = at(&mut f);
            store(&mut f, one, x);
        }
        if how == Copies::Kept {
            whole(&mut f, out_of, &[arg(1), last, sixteen, no]);
        }
        f.push(dev, InstKind::load(last, Align::from_bytes(8)))
    };
    let x = at(&mut f);
    let x = load(&mut f, i32t, x);
    store(&mut f, x, to);
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(
        vec![kernel(k, vec![buffer(0, 0), buffer(1, 1)])],
        Vec::new(),
    );
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

/// A struct handed on by copies from a buffer through two private ones reads as the buffer's own
/// fields: each field that is read is loaded where the first copy was, with the alignment its place
/// has, and no copy, no private struct and no load of the word nothing reads is left. A word written
/// after the copy reads as what was written, and a struct of zeros as zero.
#[test]
fn copies_of_a_struct_read_as_the_fields_of_their_source() {
    let text = body_text(&copied_struct(Copies::Chain));
    for gone in ["alloca", "memcpy"] {
        assert!(!text.contains(gone), "{gone}: {text}");
    }
    assert_eq!(text.matches("= load ").count(), 2, "{text}");
    assert_eq!(text.matches("store ").count(), 1, "{text}");
    let text = body_text(&copied_struct(Copies::Changed));
    for gone in ["alloca", "memcpy", "load i32"] {
        assert!(!text.contains(gone), "{gone}: {text}");
    }
    assert!(text.contains("store i32 1,"), "{text}");
    let text = body_text(&copied_struct(Copies::Zeros));
    for gone in ["alloca", "memset", "load"] {
        assert!(!text.contains(gone), "{gone}: {text}");
    }
}

/// A copy that states no alignment stays, as a load of a word of it would assume one, and so does one
/// into a struct that is copied whole into a buffer, whose every byte is read.
#[test]
fn a_copy_stays_where_its_fields_are_not_all_that_is_read() {
    for how in [Copies::Unaligned, Copies::Kept] {
        let text = body_text(&copied_struct(how));
        assert!(text.contains("alloca"), "{how:?}: {text}");
        assert!(text.contains("memcpy"), "{how:?}: {text}");
    }
}

/// What [`beside_an_array`]'s kernel does with the elements of the array beside its pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Elements {
    /// It writes one the run picks and reads it back.
    Numbers,
    /// As `Numbers`, by an index nothing bounds.
    Anywhere,
    /// As `Anywhere`, without the write.
    Read,
    /// As `Read`, the pointer first another.
    Changed,
    /// They are pointers a copy from a buffer fills, and a copy takes one the run picks.
    Copied,
}

/// `kernel k(device int *in, device int *pick)`, `at` being `*pick`: under [`Elements::Numbers`], a
/// private `{ device int *to; int each[4]; }` whose `to` is `in`, whose element `at & 3` is written
/// and read, and that is read back through `to`; under [`Elements::Anywhere`], the same of element
/// `at`, which [`Elements::Read`] reads alone, and [`Elements::Changed`] where `to` was `pick` before;
/// under [`Elements::Copied`], a private
/// `device int *each[2]` copied from `in`, of which element `at` is copied to a private pointer that
/// is read.
fn beside_an_array(how: Elements) -> Entry {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let i1 = m.int(1);
    let i32t = m.int(32);
    let i64t = m.int(64);
    let dev = m.ptr(AddrSpace::Device);
    let thread = m.ptr(AddrSpace::Thread);
    let numbers = m.array(i32t, 4);
    let beside = m.struct_ty(&[dev, numbers]);
    let pointers = m.array(dev, 2);
    let holds = m.struct_ty(&[pointers]);
    let one = m.const_int(i32t, 1);
    let zero = m.const_int(i32t, 0);
    let three = m.const_int(i32t, 3);
    let (eight, sixteen) = (m.const_int(i64t, 8), m.const_int(i64t, 16));
    let no = m.const_int(i1, 0);
    let mut copy = |from: AddrSpace, name: &str| {
        let source = m.ptr(from);
        let ty = m.fn_ty(void, &[thread, source, i64t, i1]);
        let op = LlvmIntrinsic::Memcpy {
            dst: AddrSpace::Thread,
            src: from,
            len: Elem::I64,
            volatile: false,
            overlaps: false,
        };
        let decl = m.declare(name, ty);
        Callee::Llvm { decl, op }
    };
    let within = copy(AddrSpace::Thread, "llvm.memcpy.p0.p0.i64");
    let into = copy(AddrSpace::Device, "llvm.memcpy.p0.p1.i64");
    let fty = m.fn_ty(void, &[dev, dev]);
    let mut f = m.define("k", fty);
    let whole = |f: &mut FunctionBuilder<'_>, callee: Callee, args: &[Value]| {
        let mut call = Call::plain(callee, args);
        let of = || ParamAttrs {
            align: Align::from_bytes(8),
            ..ParamAttrs::default()
        };
        call.attrs = Some(Box::new(CallAttrs {
            params: Box::new([of(), of()]),
            ..CallAttrs::default()
        }));
        f.push(void, InstKind::Call(Box::new(call)));
    };
    let element = |f: &mut FunctionBuilder<'_>, src_ty, base, indices: &[Value]| {
        let kind = InstKind::Gep {
            src_ty,
            base,
            indices: indices.into(),
            inbounds: true,
        };
        f.push(thread, kind)
    };
    let at = load(&mut f, i32t, arg(1));
    match how {
        Elements::Numbers | Elements::Anywhere | Elements::Read | Elements::Changed => {
            let at = match how {
                Elements::Numbers => f.bin(BinOp::And, at, three),
                _ => at,
            };
            let it = f.push(thread, InstKind::alloca(beside, one, None));
            if how == Elements::Changed {
                store(&mut f, arg(1), it);
            }
            store(&mut f, arg(0), it);
            let each = element(&mut f, beside, it, &[zero, one]);
            let picked = element(&mut f, numbers, each, &[zero, at]);
            if !matches!(how, Elements::Read | Elements::Changed) {
                store(&mut f, one, picked);
            }
            let again = element(&mut f, beside, it, &[zero, one, at]);
            let x = load(&mut f, i32t, again);
            let to = f.push(dev, InstKind::load(it, Align::from_bytes(8)));
            store(&mut f, x, to);
        }
        Elements::Copied => {
            let all = f.push(thread, InstKind::alloca(holds, one, None));
            whole(&mut f, into, &[all, arg(0), sixteen, no]);
            let last = f.push(thread, InstKind::alloca(dev, one, None));
            let picked = element(&mut f, holds, all, &[zero, zero, at]);
            whole(&mut f, within, &[last, picked, eight, no]);
            let to = f.push(dev, InstKind::load(last, Align::from_bytes(8)));
            store(&mut f, one, to);
        }
    }
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let abi = abi(
        vec![kernel(k, vec![buffer(0, 0), buffer(1, 1)])],
        Vec::new(),
    );
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

/// A pointer kept in a struct beside an array the run indexes is read as the pointer that was
/// stored, and the store goes; the array stays in memory.
#[test]
fn a_pointer_beside_an_array_the_run_indexes_is_read_as_what_was_stored() {
    let text = body_text(&beside_an_array(Elements::Numbers));
    assert!(text.contains("alloca"), "{text}");
    assert!(!text.contains("load ptr"), "{text}");
    assert_eq!(text.matches("store ").count(), 2, "{text}");
}

/// The compiler walks a struct's bytes, or its numbers of one type, as an index into its first array
/// that runs on past that array's end. So a store by an index nothing bounds may write the pointer,
/// which is loaded, and a load by one may read it, so its store stays.
#[test]
fn an_index_nothing_bounds_reaches_what_is_beside_the_array() {
    let text = body_text(&beside_an_array(Elements::Anywhere));
    assert_eq!(text.matches("load ptr").count(), 1, "{text}");
    assert_eq!(text.matches("store ").count(), 3, "{text}");
    let text = body_text(&beside_an_array(Elements::Read));
    assert!(!text.contains("load ptr"), "{text}");
    assert_eq!(text.matches("store ").count(), 2, "{text}");
    let text = body_text(&beside_an_array(Elements::Changed));
    assert_eq!(text.matches("store ").count(), 3, "{text}");
}

/// A copy of an element the run picks reads every element, so the copy that wrote them stays.
#[test]
fn a_copy_of_an_element_the_run_picks_keeps_what_was_copied() {
    let text = body_text(&beside_an_array(Elements::Copied));
    assert_eq!(text.matches("memcpy").count(), 1, "{text}");
    assert_eq!(text.matches("load ptr").count(), 1, "{text}");
}
