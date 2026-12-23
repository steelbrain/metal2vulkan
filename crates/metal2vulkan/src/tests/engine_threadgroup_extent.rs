//! A threadgroup access whose offset the IR bounds inside its memory takes no clamp once the
//! pipeline's lengths and threadgroup size are fixed (`lower::access::extent`), on
//! `Device::from_queries`' profiles, and one the IR does not bound keeps it. No load takes a select
//! at any length.
//!
//! Each count is read from the module's words after `pipeline::specialize`, the module a driver
//! compiles: a chain into the program's threadgroup memory is **clamped** where its index still
//! passes through a `UMin`, and a load is **selected** where its value still passes through a
//! choice no constant decides. Each kernel also runs in the interpreter at 32 lanes without a
//! trap.
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

use std::collections::{BTreeMap, BTreeSet};

use crate::pipeline::specialize;
use crate::pipeline::sym::SpecKey;
use crate::pipeline::testing::{compile, link_and_validate, typed_module};

use super::engine_threadgroup_floats::{assemble, queried, resources_of, PROFILES};
use super::engine_threadgroup_in_range::{locals_kernel, one_region, run_checked};

/// What the module a driver compiles holds of its threadgroup accesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    /// The access chains into the program's threadgroup memory.
    chains: usize,
    /// Those whose index passes through a `UMin`.
    clamped: usize,
    /// The loads whose value passes through a choice no constant decides.
    selected: usize,
}

/// The [`Held`] of `words`.
fn held(words: &[u32]) -> Held {
    const TRUE: u32 = 41;
    const FALSE: u32 = 42;
    const CONSTANT: u32 = 43;
    const VARIABLE: u32 = 59;
    const LOAD: u32 = 61;
    const CHAINS: [u32; 2] = [65, 66];
    const BITCAST: u32 = 124;
    const IADD: u32 = 128;
    const LOGICAL_OR: u32 = 166;
    const SELECT: u32 = 169;
    const SHIFT: u32 = 194;
    const EXT_INST: u32 = 12;
    const UMIN: u32 = 38;
    let mut defs: BTreeMap<u32, (u32, Vec<u32>)> = BTreeMap::new();
    let mut at = 5;
    while at < words.len() {
        let (n, code) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
        let w = &words[at..(at + n.max(1)).min(words.len())];
        let read = [
            TRUE, FALSE, CONSTANT, VARIABLE, LOAD, BITCAST, IADD, LOGICAL_OR, SELECT, SHIFT,
            EXT_INST,
        ];
        if (read.contains(&code) || CHAINS.contains(&code)) && w.len() >= 3 {
            defs.insert(w[2], (code, w[3..].to_vec()));
        }
        at += n.max(1);
    }
    let def = |id: u32| defs.get(&id).map(|(c, ops)| (*c, ops.as_slice()));
    // A condition's value where constants decide it.
    let decided = |c: u32| match def(c) {
        Some((TRUE, _)) => Some(true),
        Some((FALSE, _)) => Some(false),
        Some((LOGICAL_OR, [a, b]))
            if [*a, *b].iter().any(|x| matches!(def(*x), Some((TRUE, _)))) =>
        {
            Some(true)
        }
        _ => None,
    };
    let clamped = |mut id: u32| {
        for _ in 0..16 {
            id = match def(id) {
                Some((EXT_INST, [_, UMIN, ..])) => return true,
                Some((SELECT, [c, bare, other])) => match decided(*c) {
                    Some(true) => *bare,
                    Some(false) => *other,
                    None => return false,
                },
                Some((SHIFT | IADD, [a, b])) if matches!(def(*b), Some((CONSTANT, _))) => *a,
                Some((IADD, [a, b])) if matches!(def(*a), Some((CONSTANT, _))) => *b,
                _ => return false,
            };
        }
        false
    };
    // The program's threadgroup memory: `Workgroup` variables with an initializer.
    let roots: BTreeSet<u32> = (defs.iter())
        .filter(|(_, (c, ops))| *c == VARIABLE && ops.len() == 2 && ops[0] == 4)
        .map(|(id, _)| *id)
        .collect();
    let into: BTreeMap<u32, &[u32]> = (defs.iter())
        .filter(|(_, (c, ops))| {
            CHAINS.contains(c) && ops.first().is_some_and(|b| roots.contains(b))
        })
        .map(|(id, (_, ops))| (*id, &ops[1..]))
        .collect();
    let mut loaded: BTreeSet<u32> = (defs.iter())
        .filter(|(_, (c, ops))| *c == LOAD && into.contains_key(&ops[0]))
        .map(|(id, _)| *id)
        .collect();
    let casts: Vec<u32> = (defs.iter())
        .filter(|(_, (c, ops))| *c == BITCAST && loaded.contains(&ops[0]))
        .map(|(id, _)| *id)
        .collect();
    loaded.extend(casts);
    Held {
        chains: into.len(),
        clamped: into
            .values()
            .filter(|ix| ix.iter().any(|i| clamped(*i)))
            .count(),
        selected: (defs.values())
            .filter(|(c, ops)| {
                *c == SELECT
                    && ops[1..].iter().any(|v| loaded.contains(v))
                    && decided(ops[0]).is_none()
            })
            .count(),
    }
}

/// Kernel `entry` on profile `stem` at 64 threads and `lengths`: the [`Held`] of the module a
/// driver compiles, having run in the interpreter over an output whose word 255 is `z`.
fn at_lengths(bc: &[u8], entry: &str, stem: &str, lengths: &[(SpecKey, u64)], z: u32) -> Held {
    let what = format!("{entry} on {stem} at {lengths:?}");
    let prof = queried(stem);
    let a = compile(bc, entry, &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (table, words) = link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
    let mut set: BTreeMap<SpecKey, u64> = crate::pipeline::threadgroup_constants([64, 1, 1])
        .into_iter()
        .collect();
    set.extend(lengths.iter().copied());
    let values: Vec<(u32, u64)> = (table.spec.iter())
        .filter_map(|(key, id)| set.get(key).map(|v| (*id, *v)))
        .collect();
    let fixed = specialize(&words, &values).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (plan, m) = typed_module(bc, entry, &prof).expect("module");
    let mut res = resources_of(&plan, lengths, 256);
    res.buffers[0].bytes[1020..].copy_from_slice(&z.to_le_bytes());
    run_checked(&m, &res).unwrap_or_else(|trap| panic!("{what}: {trap}"));
    held(&fixed)
}

/// Over a region of 256 `float`s, 64 threads, `%z` word 255 of the output: a store at each of
/// `t`, `64 + (t & 31) · 2 + 1`, `t` a `short` shifted up by 2, `z % 100`, `min(z, 255)`,
/// `z ? t : 200` and `z >> 24`, then eight loads in a loop, at `128 + (t >> 2) · 8 + i`, and as many
/// at `i` counted by a `short` to `t >> 2`'s bound, 16.
const BOUNDED: &str = r#"entry:
  %zp = getelementptr inbounds i32, ptr addrspace(1) %out, i64 255
  %z = load i32, ptr addrspace(1) %zp, align 4
  %p0 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %t
  store float 1.0, ptr addrspace(3) %p0, align 4
  %m = and i32 %t, 31
  %m2 = mul nuw nsw i32 %m, 2
  %m65 = add nuw nsw i32 %m2, 65
  %p1 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %m65
  store float 1.0, ptr addrspace(3) %p1, align 4
  %h = trunc i32 %t to i16
  %h4 = shl i16 %h, 2
  %hz = zext i16 %h4 to i64
  %p2 = getelementptr inbounds float, ptr addrspace(3) %a, i64 %hz
  store float 1.0, ptr addrspace(3) %p2, align 4
  %r = urem i32 %z, 100
  %p3 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %r
  store float 1.0, ptr addrspace(3) %p3, align 4
  %n = tail call i32 @air.min.u.i32(i32 %z, i32 255)
  %p4 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %n
  store float 1.0, ptr addrspace(3) %p4, align 4
  %c = icmp ne i32 %z, 0
  %s = select i1 %c, i32 %t, i32 200
  %p5 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %s
  store float 1.0, ptr addrspace(3) %p5, align 4
  %top = lshr i32 %z, 24
  %p6 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %top
  store float 1.0, ptr addrspace(3) %p6, align 4
  %q = lshr i32 %t, 2
  %q8 = shl nuw nsw i32 %q, 3
  %row = or i32 %q8, 128
  tail call void @air.wg.barrier(i32 2, i32 1)
  br label %turn

turn:
  %i = phi i32 [ 0, %entry ], [ %i1, %turn ]
  %x = phi float [ 0.0, %entry ], [ %x1, %turn ]
  %at = add nuw nsw i32 %row, %i
  %pl = getelementptr inbounds float, ptr addrspace(3) %a, i32 %at
  %l = load float, ptr addrspace(3) %pl, align 4
  %x1 = fadd float %x, %l
  %i1 = add nuw nsw i32 %i, 1
  %end = icmp eq i32 %i1, 8
  br i1 %end, label %next, label %turn

next:
  %lim = trunc i32 %q to i16
  br label %turn2

turn2:
  %j = phi i16 [ 0, %next ], [ %j1, %turn2 ]
  %y = phi float [ %x1, %next ], [ %y1, %turn2 ]
  %jz = zext i16 %j to i64
  %pj = getelementptr inbounds float, ptr addrspace(3) %a, i64 %jz
  %lj = load float, ptr addrspace(3) %pj, align 4
  %y1 = fadd float %y, %lj
  %j1 = add i16 %j, 1
  %more = icmp ult i16 %j1, %lim
  br i1 %more, label %turn2, label %done

done:
  %o = getelementptr inbounds float, ptr addrspace(1) %out, i32 %t
  store float %y1, ptr addrspace(1) %o, align 4
  ret void
"#;

const MIN_DECL: &str = "declare i32 @air.min.u.i32(i32, i32)\n";

/// Each of [`BOUNDED`]'s nine accesses is the bare access in the module a driver compiles where
/// the region holds the most its index is, 256 words, on every profile: no clamp, no select. At
/// 192 words, whose end the region's size keeps at 768 bytes, the five that may pass it keep
/// their clamps. No load takes a select, one whose clamp stays included.
#[test]
fn a_bounded_threadgroup_index_takes_no_clamp_where_its_region_holds_it() {
    let kernel = one_region("tg_bounded", "float", BOUNDED, MIN_DECL);
    let Some(bc) = assemble("tg_bounded", &kernel) else {
        return;
    };
    for stem in PROFILES {
        for (bytes, clamped) in [(1024, 0), (768, 5), (0, 9)] {
            for z in [0, 1000, u32::MAX] {
                let got = at_lengths(&bc, "tg_bounded", stem, &[(SpecKey::TgLength(0), bytes)], z);
                let want = Held {
                    chains: 9,
                    clamped,
                    selected: 0,
                };
                assert_eq!(got, want, "{stem} at {bytes} bytes, z {z}");
            }
        }
    }
}

/// Over a region of 256 `float`s, `%z` word 255 of the output: a store at each of `z`, `z + 1`
/// with `nuw`, `(z & 255) + 1`, `(z & 0xFFFFF) · 4097` (which wraps), `t − 1` as `t + 0xFFFFFFFF`,
/// `100 / z`'s frozen quotient, `z` clamped below a signed 255, a counter down from 8, one that
/// steps by 3 to an unequal 8 for at most `t` turns, and one with a signed test from `z`.
const UNBOUNDED: &str = r#"entry:
  %zp = getelementptr inbounds i32, ptr addrspace(1) %out, i64 255
  %z = load i32, ptr addrspace(1) %zp, align 4
  %p0 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %z
  store float 1.0, ptr addrspace(3) %p0, align 4
  %z1 = add nuw i32 %z, 1
  %p1 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %z1
  store float 1.0, ptr addrspace(3) %p1, align 4
  %zm = and i32 %z, 255
  %zm1 = add i32 %zm, 1
  %p2 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %zm1
  store float 1.0, ptr addrspace(3) %p2, align 4
  %zf = and i32 %z, 1048575
  %w = mul i32 %zf, 4097
  %p3 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %w
  store float 1.0, ptr addrspace(3) %p3, align 4
  %before = add i32 %t, -1
  %p4 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %before
  store float 1.0, ptr addrspace(3) %p4, align 4
  %zo = or i32 %z, 1
  %d = udiv i32 1000, %zo
  %p5 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %d
  store float 1.0, ptr addrspace(3) %p5, align 4
  %sm = tail call i32 @air.min.s.i32(i32 %z, i32 255)
  %p6 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %sm
  store float 1.0, ptr addrspace(3) %p6, align 4
  br label %down

down:
  %i = phi i32 [ 8, %entry ], [ %i1, %down ]
  %i1 = add i32 %i, -1
  %p7 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %i1
  store float 1.0, ptr addrspace(3) %p7, align 4
  %low = icmp eq i32 %i1, 0
  br i1 %low, label %threes, label %down

threes:
  %j = phi i32 [ 0, %down ], [ %j1, %odd ]
  %p8 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %j
  store float 1.0, ptr addrspace(3) %p8, align 4
  %far = icmp ugt i32 %j, 1000
  br i1 %far, label %signed, label %odd

odd:
  %j1 = add i32 %j, 3
  %eight = icmp eq i32 %j1, 8
  br i1 %eight, label %signed, label %threes

signed:
  %k = phi i32 [ %z, %threes ], [ %z, %odd ], [ %k1, %signed ]
  %p9 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %k
  store float 1.0, ptr addrspace(3) %p9, align 4
  %k1 = add nsw i32 %k, 1
  %less = icmp slt i32 %k1, 8
  br i1 %less, label %signed, label %done

done:
  ret void
"#;

const MIN_S_DECL: &str = "declare i32 @air.min.s.i32(i32, i32)\n";

/// Every one of [`UNBOUNDED`]'s ten stores keeps its clamp at a region of 256 words, on every
/// profile, and none leaves the arena at an index before it, past it or near 2^32.
#[test]
fn an_index_the_ir_does_not_bound_keeps_its_clamp() {
    let kernel = one_region("tg_unbounded", "float", UNBOUNDED, MIN_S_DECL);
    let Some(bc) = assemble("tg_unbounded", &kernel) else {
        return;
    };
    for stem in PROFILES {
        // A signed count up from `z` ends at 8: 2^32 - 40 starts it below 0.
        for z in [0, 7, 1000, u32::MAX - 39] {
            let length = [(SpecKey::TgLength(0), 1024)];
            let got = at_lengths(&bc, "tg_unbounded", stem, &length, z);
            let want = Held {
                chains: 10,
                clamped: 10,
                selected: 0,
            };
            assert_eq!(got, want, "{stem}, z {z}");
        }
    }
}

/// Over a region of 256 `float`s: a store at each value of a 64-bit counter down from 10 to 1.
const DOWN: &str = r#"entry:
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %t, ptr addrspace(1) %o, align 4
  br label %down

down:
  %i = phi i64 [ 10, %entry ], [ %i1, %down ]
  %p = getelementptr inbounds float, ptr addrspace(3) %a, i64 %i
  store float 1.0, ptr addrspace(3) %p, align 4
  %i1 = add i64 %i, -1
  %low = icmp eq i64 %i1, 0
  br i1 %low, label %done, label %down

done:
  ret void
"#;

/// A 64-bit counter's step down is 2^64 - 1 as an unsigned word, whose sum with the start wraps:
/// the kernel translates on every profile, and its store keeps its clamp.
#[test]
fn a_64_bit_counter_that_counts_down_keeps_its_clamp() {
    let kernel = one_region("tg_down", "float", DOWN, "");
    let Some(bc) = assemble("tg_down", &kernel) else {
        return;
    };
    for stem in PROFILES {
        let got = at_lengths(&bc, "tg_down", stem, &[(SpecKey::TgLength(0), 1024)], 0);
        let want = Held {
            chains: 1,
            clamped: 1,
            selected: 0,
        };
        assert_eq!(got, want, "{stem}");
    }
}

/// Over a region of 256 `float`s, `%z` word 255 of the output and `%w` its low byte: a store at each
/// of `t - (z & 15)` where `t` is no less, `z` where it is below 256, `z` where that and another
/// test hold, and `w - 1` where `w` is not 0; then one at `z` where it is not below 256, one at
/// `z` past the join, one at `z` where it is below 256 as a signed integer, and one at `w - 1`
/// past the join.
const GUARDED: &str = r#"entry:
  %zp = getelementptr inbounds i32, ptr addrspace(1) %out, i64 255
  %z = load i32, ptr addrspace(1) %zp, align 4
  %w = and i32 %z, 255
  %step = and i32 %z, 15
  %less = icmp ult i32 %t, %step
  br i1 %less, label %first, label %back

back:
  %b = sub i32 %t, %step
  %p0 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %b
  store float 1.0, ptr addrspace(3) %p0, align 4
  br label %first

first:
  %below = icmp ult i32 %z, 256
  br i1 %below, label %in, label %past

in:
  %p1 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %z
  store float 1.0, ptr addrspace(3) %p1, align 4
  br label %second

past:
  %p2 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %z
  store float 1.0, ptr addrspace(3) %p2, align 4
  br label %second

second:
  %odd = icmp ne i32 %step, 3
  %two = and i1 %odd, %below
  br i1 %two, label %conj, label %join

conj:
  %z4 = zext i32 %z to i64
  %p3 = getelementptr inbounds float, ptr addrspace(3) %a, i64 %z4
  store float 1.0, ptr addrspace(3) %p3, align 4
  br label %join

join:
  %p4 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %z
  store float 1.0, ptr addrspace(3) %p4, align 4
  %signed = icmp slt i32 %z, 256
  br i1 %signed, label %neg, label %third

neg:
  %z5 = add i32 %z, 0
  %p5 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %z5
  store float 1.0, ptr addrspace(3) %p5, align 4
  br label %third

third:
  %some = icmp eq i32 %w, 0
  br i1 %some, label %done, label %before

before:
  %w1 = add i32 %w, -1
  %p6 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %w1
  store float 1.0, ptr addrspace(3) %p6, align 4
  br label %done

done:
  %w2 = add i32 %w, -1
  %p7 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %w2
  store float 1.0, ptr addrspace(3) %p7, align 4
  ret void
"#;

/// The four of [`GUARDED`]'s eight stores whose tests keep their indices below 256 are bare at a
/// region of 256 words, on every profile, and the four no test bounds where they run keep their
/// clamps.
#[test]
fn a_test_on_the_way_to_an_access_bounds_its_index() {
    let kernel = one_region("tg_guarded", "float", GUARDED, "");
    let Some(bc) = assemble("tg_guarded", &kernel) else {
        return;
    };
    for stem in PROFILES {
        for z in [0, 3, 200, 256, 5000, u32::MAX - 7] {
            let length = [(SpecKey::TgLength(0), 1024)];
            let got = at_lengths(&bc, "tg_guarded", stem, &length, z);
            let want = Held {
                chains: 8,
                clamped: 4,
                selected: 0,
            };
            assert_eq!(got, want, "{stem}, z {z}");
        }
    }
}

/// The kernel of three local arrays, each a typed object: its accesses at the thread's own place
/// are bare at a threadgroup of 64 threads, a store and a load of each array, and the three
/// stores and three loads at a read index keep their clamps.
#[test]
fn a_typed_threadgroup_array_takes_no_clamp_at_a_threads_place() {
    let Some(bc) = assemble("tg_locals", &locals_kernel([64, 0, 16, 300])) else {
        return;
    };
    for stem in PROFILES {
        let got = at_lengths(&bc, "tg_locals", stem, &[], 0);
        let want = Held {
            chains: 12,
            clamped: 6,
            selected: 0,
        };
        assert_eq!(got, want, "{stem}");
    }
}
