//! Choices among constant loads (`canon::choices`): `a == 0 ? A : b == 0 ? B : C` over structs of
//! two `int`s that lie in one constant buffer, each way copied member by member into a private
//! struct.

use super::*;

/// Where [`chosen`]'s three structs lie, and what else reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// Words 10, 20 and 33 of one buffer, the second member a word past the first.
    OneBuffer,
    /// `A` in another buffer.
    AnotherBuffer,
    /// `B`'s second member two words past its first.
    AnotherLayout,
    /// The way of `B` also stores its first member to `out`.
    ReadOnItsWay,
    /// The buffer is a device one, which another thread may write.
    Device,
}

/// `kernel k(int a, int b, T int* in, T int* other, device int* out)` that stores the chosen
/// struct's two members to `out`, `T` being constant but for [`Shape::Device`]; what is left of it.
fn chosen(shape: Shape) -> String {
    let mut m = ModuleBuilder::new();
    let void = m.void();
    let (i1, i32t) = (m.int(1), m.int(32));
    let space = match shape {
        Shape::Device => AddrSpace::Device,
        _ => AddrSpace::Constant,
    };
    let (from, dev, thread) = (
        m.ptr(space),
        m.ptr(AddrSpace::Device),
        m.ptr(AddrSpace::Thread),
    );
    let pair = m.struct_ty(&[i32t, i32t]);
    let index = |m: &mut ModuleBuilder, n| m.const_int(i32t, n);
    let (zero, one) = (index(&mut m, 0), index(&mut m, 1));
    let [a0, a1, b0, b1, c0, c1] = [10, 11, 20, 21, 33, 34].map(|n| index(&mut m, n));
    let b1 = match shape {
        Shape::AnotherLayout => index(&mut m, 22),
        _ => b1,
    };
    let fty = m.fn_ty(void, &[i32t, i32t, from, from, dev]);
    let mut f = m.define("k", fty);
    let [outer, inner] = [(); 2].map(|()| f.push(thread, InstKind::alloca(pair, one, None)));
    let at = |f: &mut FunctionBuilder<'_>, ty, src_ty, base, indices: &[Value]| {
        let gep = InstKind::Gep {
            src_ty,
            base,
            indices: indices.into(),
            inbounds: true,
        };
        f.push(ty, gep)
    };
    let take = |f: &mut FunctionBuilder<'_>, to, buffer, words: [Value; 2]| {
        let mut first = None;
        for (word, member) in words.into_iter().zip([zero, one]) {
            let p = at(f, from, i32t, buffer, &[word]);
            let v = load(f, i32t, p);
            let q = at(f, thread, pair, to, &[zero, member]);
            store(f, v, q);
            first.get_or_insert(v);
        }
        first
    };
    let is_zero =
        |f: &mut FunctionBuilder<'_>, v| f.push(i1, InstKind::icmp(IntPredicate::Eq, v, zero));
    let [a, other, b, c, met, joined] = [(); 6].map(|()| f.block());
    let first = is_zero(&mut f, arg(0));
    f.cond_br(first, a, other);
    f.switch_to(a);
    let buffer_of_a = match shape {
        Shape::AnotherBuffer => arg(3),
        _ => arg(2),
    };
    take(&mut f, outer, buffer_of_a, [a0, a1]);
    f.br(joined);
    f.switch_to(other);
    let second = is_zero(&mut f, arg(1));
    f.cond_br(second, b, c);
    f.switch_to(b);
    let v = take(&mut f, inner, arg(2), [b0, b1]);
    if let (Shape::ReadOnItsWay, Some(v)) = (shape, v) {
        store(&mut f, v, arg(4));
    }
    f.br(met);
    f.switch_to(c);
    take(&mut f, inner, arg(2), [c0, c1]);
    f.br(met);
    f.switch_to(met);
    for member in [zero, one] {
        let p = at(&mut f, thread, pair, inner, &[zero, member]);
        let v = load(&mut f, i32t, p);
        let q = at(&mut f, thread, pair, outer, &[zero, member]);
        store(&mut f, v, q);
    }
    f.br(joined);
    f.switch_to(joined);
    for member in [zero, one] {
        let p = at(&mut f, thread, pair, outer, &[zero, member]);
        let v = load(&mut f, i32t, p);
        let q = at(&mut f, dev, i32t, arg(4), &[member]);
        store(&mut f, v, q);
    }
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let builtin = |param| {
        let role = ParamRole::Builtin(crate::abi::Builtin::ThreadPositionInGrid);
        binding(param, role)
    };
    let read = |param, index| binding(param, ParamRole::Buffer(buffer_arg(slot(index), space)));
    let params = vec![builtin(0), builtin(1), read(2, 0), read(3, 1), buffer(4, 2)];
    let abi = abi(vec![kernel(k, params)], Vec::new());
    body_text(&specialize(module, &abi, &request(&[]), &mut meter()).unwrap())
}

/// A chain of choices among structs of one constant buffer is one PHI a choice, of where the
/// struct starts, and one load of each member after the last.
#[test]
fn structs_of_one_constant_buffer_are_chosen_by_where_they_start() {
    let text = chosen(Shape::OneBuffer);
    assert!(!text.contains("alloca"), "{text}");
    assert_eq!(text.matches(" = phi ").count(), 2, "{text}");
    assert_eq!(text.matches(" = load ").count(), 2, "{text}");
    for starts in ["[i32 20, ", "[i32 33, ", "[i32 10, "] {
        assert_eq!(text.matches(starts).count(), 1, "{starts}: {text}");
    }
}

/// Only what one start decides is read so: a struct of another buffer keeps its way's loads and a
/// PHI of each member; members at another distance have a start of their own; a member read on its
/// way too is loaded there; and a device buffer's loads stay where they are.
#[test]
fn a_member_its_ways_do_not_load_alike_keeps_its_loads() {
    for (shape, phis, loads) in [
        (Shape::AnotherBuffer, 3, 4),
        (Shape::AnotherLayout, 4, 2),
        (Shape::ReadOnItsWay, 4, 4),
        (Shape::Device, 4, 6),
    ] {
        let text = chosen(shape);
        assert!(!text.contains("alloca"), "{shape:?}: {text}");
        let counts = [" = phi ", " = load "].map(|what| text.matches(what).count());
        assert_eq!(counts, [phis, loads], "{shape:?}: {text}");
    }
}
