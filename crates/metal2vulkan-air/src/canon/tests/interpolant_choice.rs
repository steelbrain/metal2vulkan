//! An interpolant chosen at run time: each interpolation function of it reads every interpolant it
//! may be, and a `select` over which it is takes the answer (`canon::interpolant_choice`).

use super::*;
use crate::abi::{Interpolation, Sampling, UserKey, Varying};

/// A perspective `interpolant`.
fn interpolant(param: u32) -> ParamBinding {
    let varying = Varying {
        key: UserKey(format!("user(v{param})").into_bytes().into()),
        interpolation: Interpolation::Smooth {
            sampling: Sampling::Interpolant,
            perspective: true,
        },
    };
    binding(param, ParamRole::FragmentInput(varying))
}

/// The types a body uses.
struct Types {
    i1: TypeId,
    i32t: TypeId,
    float: TypeId,
    handle: TypeId,
}

/// `fragment void k(interpolant a, interpolant b, interpolant c, device i32 *in, device float
/// *out)`, storing what `body` answers to `out`, its block current at the end.
fn entry(body: impl FnOnce(&mut FunctionBuilder<'_>, &Types) -> Value) -> String {
    let mut m = ModuleBuilder::new();
    let t = Types {
        i1: m.int(1),
        i32t: m.int(32),
        float: m.float(),
        handle: m.ptr(AddrSpace::Device),
    };
    let void = m.void();
    let fty = m.fn_ty(void, &[t.handle; 5]);
    let mut f = m.define("k", fty);
    let v = body(&mut f, &t);
    store(&mut f, v, arg(4));
    f.ret(None);
    let k = f.finish();
    let module = m.finish().unwrap();
    let mut ep = kernel(
        k,
        vec![
            interpolant(0),
            interpolant(1),
            interpolant(2),
            buffer(3, 0),
            buffer(4, 1),
        ],
    );
    ep.stage = Stage::Fragment {
        early_fragment_tests: false,
    };
    let abi = abi(vec![ep], Vec::new());
    body_text(&specialize(module, &abi, &request(&[]), &mut meter()).unwrap())
}

/// `h.interpolate_at_sample(sample)`.
fn at_sample(f: &mut FunctionBuilder<'_>, t: &Types, h: Value, sample: Value) -> Value {
    let name = "air.interpolate_sample_perspective.f32";
    air_call(f, name, t.float, &[t.handle, t.i32t], &[h, sample])
}

/// Whether the buffer's word is `n`.
fn word_is(f: &mut FunctionBuilder<'_>, t: &Types, word: Value, n: u64) -> Value {
    let n = f.module().const_int(t.i32t, n);
    f.push(t.i1, InstKind::icmp(IntPredicate::Eq, word, n))
}

/// The lines of `text` holding `what`.
fn lines<'a>(text: &'a str, what: &str) -> Vec<&'a str> {
    text.lines().filter(|l| l.contains(what)).collect()
}

/// `(word == 7 ? b : c).interpolate_at_sample(word)` reads parameters 1 and 2 at the one sample,
/// and a choice of numbers says which of the two answers it is: no handle is chosen, and parameter
/// 0, which the choice cannot be, is not read.
#[test]
fn a_selected_interpolant_is_a_read_of_each() {
    let text = entry(|f, t| {
        let word = load(f, t.i32t, arg(3));
        let c = word_is(f, t, word, 7);
        let h = f.push(t.handle, InstKind::select(c, arg(1), arg(2)));
        at_sample(f, t, h, word)
    });
    let reads = lines(&text, "at: Sample");
    assert_eq!(reads.len(), 2, "{text}");
    assert!(reads.iter().all(|l| !l.contains("%a0")), "{text}");
    assert!(reads.iter().any(|l| l.contains("%a1")), "{text}");
    assert!(reads.iter().any(|l| l.contains("%a2")), "{text}");
    let selects = lines(&text, " = select ");
    assert_eq!(selects.len(), 2, "{text}");
    assert!(selects[0].contains("i32 1"), "{text}");
    assert!(selects[0].contains("i32 2"), "{text}");
    assert!(!selects[0].contains("%a"), "{text}");
}

/// A PHI of three interpolants, one of them under a second choice and one entry undefined, is a PHI
/// of their numbers, and the call after it reads the three.
#[test]
fn an_interpolant_of_a_phi_is_a_read_of_each() {
    let text = entry(|f, t| {
        let word = load(f, t.i32t, arg(3));
        let (one, two) = (word_is(f, t, word, 1), word_is(f, t, word, 2));
        let undef = f.module().constant(t.handle, Const::Undef);
        let (left, right, join) = (f.block(), f.block(), f.block());
        f.cond_br(one, left, right);
        f.switch_to(left);
        let h = f.push(t.handle, InstKind::select(two, arg(0), arg(2)));
        f.br(join);
        f.switch_to(right);
        let dead = f.block();
        f.cond_br(two, join, dead);
        f.switch_to(dead);
        f.br(join);
        f.switch_to(join);
        let incoming = [(h, left), (arg(1), right), (Value::Const(undef), dead)];
        let phi = f.push(
            t.handle,
            InstKind::Phi {
                incoming: Box::new(incoming),
                fmf: FastMath::NONE,
            },
        );
        at_sample(f, t, phi, word)
    });
    assert_eq!(lines(&text, "at: Sample").len(), 3, "{text}");
    let phi = lines(&text, " = phi ");
    assert_eq!(phi.len(), 1, "{text}");
    assert!(phi[0].contains("phi i32"), "{text}");
    assert_eq!(lines(&text, " = select ").len(), 3, "{text}");
}

/// `{interpolant all[2] = {b, c}; all[word].interpolate_at_sample(word)}` reads parameters 1 and 2,
/// and the array holds their numbers: a 64-bit integer in each handle's place, and no pointer.
#[test]
fn an_interpolant_of_an_array_is_a_read_of_each_stored() {
    let text = entry(|f, t| {
        let slot = f.module().struct_ty(&[t.handle]);
        let all = f.module().array(slot, 2);
        let thread = f.module().ptr(AddrSpace::Thread);
        let (zero, one) = (
            f.module().const_int(t.i32t, 0),
            f.module().const_int(t.i32t, 1),
        );
        let memory = f.push(
            thread,
            InstKind::Alloca {
                ty: all,
                count: one,
                align: Align::from_bytes(8),
            },
        );
        let word = load(f, t.i32t, arg(3));
        let at = |f: &mut FunctionBuilder<'_>, i: Value| {
            f.push(
                thread,
                InstKind::Gep {
                    src_ty: all,
                    base: memory,
                    indices: Box::new([zero, i, zero]),
                    inbounds: true,
                },
            )
        };
        let first = at(f, zero);
        store(f, arg(1), first);
        let second = at(f, one);
        store(f, arg(2), second);
        let read = at(f, word);
        let h = load(f, t.handle, read);
        at_sample(f, t, h, word)
    });
    let reads = lines(&text, "at: Sample");
    assert_eq!(reads.len(), 2, "{text}");
    assert!(reads.iter().all(|l| !l.contains("%a0")), "{text}");
    assert_eq!(lines(&text, " = alloca ").len(), 1, "{text}");
    assert_eq!(lines(&text, "store i64 1").len(), 1, "{text}");
    assert_eq!(lines(&text, "store i64 2").len(), 1, "{text}");
    assert_eq!(lines(&text, " = load i64").len(), 1, "{text}");
}

/// `{struct {interpolant h; device int *p;} all[2] = {{b, in}, {c, out}};}` holds the handles'
/// numbers in the first member alone: the second keeps its pointers, and a load of one is the
/// pointer it was.
#[test]
fn an_interpolant_beside_a_pointer_is_a_read_of_each_stored() {
    let text = entry(|f, t| {
        let slot = f.module().struct_ty(&[t.handle, t.handle]);
        let all = f.module().array(slot, 2);
        let thread = f.module().ptr(AddrSpace::Thread);
        let [zero, one] = [0, 1].map(|n| f.module().const_int(t.i32t, n));
        let memory = f.push(
            thread,
            InstKind::Alloca {
                ty: all,
                count: one,
                align: Align::from_bytes(8),
            },
        );
        let word = load(f, t.i32t, arg(3));
        let at = |f: &mut FunctionBuilder<'_>, i: Value, member: Value| {
            f.push(
                thread,
                InstKind::Gep {
                    src_ty: all,
                    base: memory,
                    indices: Box::new([zero, i, member]),
                    inbounds: true,
                },
            )
        };
        for (i, held) in [(zero, [arg(1), arg(3)]), (one, [arg(2), arg(4)])] {
            for (member, held) in [zero, one].into_iter().zip(held) {
                let to = at(f, i, member);
                store(f, held, to);
            }
        }
        let from = at(f, word, one);
        let from = load(f, t.handle, from);
        let sample = load(f, t.i32t, from);
        let h = at(f, word, zero);
        let h = load(f, t.handle, h);
        at_sample(f, t, h, sample)
    });
    let reads = lines(&text, "at: Sample");
    assert_eq!(reads.len(), 2, "{text}");
    assert_eq!(lines(&text, "store i64").len(), 2, "{text}");
    assert_eq!(lines(&text, "store %a").len(), 2, "{text}");
    assert_eq!(lines(&text, " = load i64").len(), 1, "{text}");
    assert_eq!(lines(&text, " = load ptr").len(), 1, "{text}");
}

/// A chosen handle that anything but an interpolation function reads keeps its choice, which
/// lowering refuses.
#[test]
fn a_chosen_interpolant_with_another_use_is_kept() {
    let text = entry(|f, t| {
        let word = load(f, t.i32t, arg(3));
        let c = word_is(f, t, word, 7);
        let h = f.push(t.handle, InstKind::select(c, arg(1), arg(2)));
        store(f, h, arg(4));
        at_sample(f, t, h, word)
    });
    assert_eq!(lines(&text, "at: Sample").len(), 1, "{text}");
    let selects = lines(&text, " = select ");
    assert_eq!(selects.len(), 1, "{text}");
    assert!(selects[0].contains("%a1"), "{text}");
}
