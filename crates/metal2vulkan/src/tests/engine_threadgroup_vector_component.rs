//! A threadgroup `float4` array's component at a run-time index, on `Device::from_queries`'
//! profiles: each shape translates, stays in its memory, and answers its words.
//!
//! - **The plan's form.** A component reached by a `getelementptr` into the vector (`v[i][j]` as
//!   one `float` access, its byte offset a multiple of the component's 4 bytes) is no subobject a
//!   typed access chain names (`memory::alloca::path` makes array levels dynamic, never a vector's
//!   lanes), so the array stays in the arena, whose sink contains it, whether the vector's index
//!   is run-time or constant. Reached through the vector (a `float4` load and `extractelement`, a
//!   store a load, `insertelement` and `float4` store, the form a vector subscript compiles to),
//!   every access is the leaf: an array some access indexes at a run-time offset is flat
//!   (`memory::plan::FlatShared`, its 64 leaves and the sink leaf), and one whose accesses are all
//!   at constant offsets is typed in its own type.
//! - **Its memory.** Each kernel runs in the interpreter at 32 lanes in both scheduling orders
//!   without a trap, and every access chain into its threadgroup memory takes a constant or a
//!   clamped index ([`unbounded_chains`]), but for the ones whose masks the IR bounds inside the
//!   array (`access::extent`); a store past the array changes no word of it.
//! - **Its words.** Every word the kernels write is the one the program stores there.
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

use crate::pipeline::testing::{compile, link_and_validate, typed_module};

use super::engine_threadgroup_floats::{
    assemble, queried, resources_of, OUT_MD, PROFILES, TAIL, TID_MD,
};
use super::engine_threadgroup_in_range::{holds, run_checked, unbounded_chains};

/// Over `float4 v[64]`, 64 threads, `i = out[511] + t` (`t`, which the translation cannot
/// know), `j = i & 3`: thread `t` stores `1000 + 4t + k` in `v[t][k]` for each `k` (one `float4`
/// store); after a barrier it stores `5000 + t` in component `j` of `v[i]` (`WRITE`), and thread 0
/// stores `9999` in component `j` of `v[out[511] + 64]`, past the array (`PAST`); after another,
/// `out[t]` is component `(i >> 1) & 3` of `v[(i + 1) & 63]` (`READ`), `out[64 + t]` is
/// `v[i ^ 1].z` (a constant component of a run-time vector), `out[128 + 4t + k]` is `v[t][k]`
/// (one `float4` load), and thread 0's `out[384]` reads component `j` past the array
/// (`PASTREAD`).
const RUN_TIME_VECTOR: &str = r#"@v = internal addrspace(3) global [64 x <4 x float>] undef, align 16

define void @NAME(ptr addrspace(1) %out, i32 %t) {
entry:
  %ti = zext i32 %t to i64
  %zp = getelementptr inbounds i32, ptr addrspace(1) %out, i64 511
  %z = load i32, ptr addrspace(1) %zp, align 4
  %t4 = shl i32 %t, 2
  %b = add i32 %t4, 1000
  %b0 = uitofp i32 %b to float
  %b1 = fadd float %b0, 1.000000e+00
  %b2 = fadd float %b0, 2.000000e+00
  %b3 = fadd float %b0, 3.000000e+00
  %e0 = insertelement <4 x float> undef, float %b0, i64 0
  %e1 = insertelement <4 x float> %e0, float %b1, i64 1
  %e2 = insertelement <4 x float> %e1, float %b2, i64 2
  %e3 = insertelement <4 x float> %e2, float %b3, i64 3
  %pt = getelementptr inbounds [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %ti
  store <4 x float> %e3, ptr addrspace(3) %pt, align 16
  tail call void @air.wg.barrier(i32 2, i32 1)
  %i = add i32 %z, %t
  %ii = zext i32 %i to i64
  %j = and i32 %i, 3
  %jj = zext i32 %j to i64
  %m = add i32 %t, 5000
  %mf = uitofp i32 %m to float
WRITE
  %first = icmp eq i32 %t, 0
  br i1 %first, label %past, label %wrote
past:
  %o = add i32 %z, 64
  %oi = zext i32 %o to i64
PAST
  br label %wrote
wrote:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %r1 = add i32 %i, 1
  %r = and i32 %r1, 63
  %ri = zext i32 %r to i64
  %c1 = lshr i32 %i, 1
  %c = and i32 %c1, 3
  %ci = zext i32 %c to i64
READ
  %br = bitcast float %lr to i32
  %or = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %ti
  store i32 %br, ptr addrspace(1) %or, align 4
  %x = xor i32 %i, 1
  %xi = zext i32 %x to i64
  %px = getelementptr inbounds [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %xi, i64 2
  %lx = load float, ptr addrspace(3) %px, align 4
  %bx = bitcast float %lx to i32
  %t64 = add i64 %ti, 64
  %ox = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %t64
  store i32 %bx, ptr addrspace(1) %ox, align 4
  %dv = load <4 x float>, ptr addrspace(3) %pt, align 16
  %dw = bitcast <4 x float> %dv to <4 x i32>
  %ti4 = shl i64 %ti, 2
  %db = add i64 %ti4, 128
  %od = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %db
  store <4 x i32> %dw, ptr addrspace(1) %od, align 16
  br i1 %first, label %pastread, label %done
pastread:
  %q = add i32 %z, 64
  %qi = zext i32 %q to i64
PASTREAD
  %bp = bitcast float %lp to i32
  %op = getelementptr inbounds i32, ptr addrspace(1) %out, i64 384
  store i32 %bp, ptr addrspace(1) %op, align 4
  br label %done
done:
  ret void
}
"#;

/// [`RUN_TIME_VECTOR`]'s accesses of a component at a run-time index, each through a
/// `getelementptr` into the vector: `WRITE`, `PAST`, `READ` and `PASTREAD`.
const RUN_TIME_VECTOR_GEP: [&str; 4] = [
    "  %pw = getelementptr inbounds [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %ii, i64 %jj
  store float %mf, ptr addrspace(3) %pw, align 4",
    "  %pp = getelementptr [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %oi, i64 %jj
  store float 9.999000e+03, ptr addrspace(3) %pp, align 4",
    "  %pr = getelementptr inbounds [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %ri, i64 %ci
  %lr = load float, ptr addrspace(3) %pr, align 4",
    "  %pq = getelementptr [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %qi, i64 %jj
  %lp = load float, ptr addrspace(3) %pq, align 4",
];

/// [`RUN_TIME_VECTOR`]'s accesses of a component at a run-time index, each through the vector:
/// a `float4` load and `extractelement`, and a store a `float4` load, `insertelement` and
/// `float4` store.
const RUN_TIME_VECTOR_LANES: [&str; 4] = [
    "  %pw = getelementptr inbounds [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %ii
  %wv = load <4 x float>, ptr addrspace(3) %pw, align 16
  %wn = insertelement <4 x float> %wv, float %mf, i32 %j
  store <4 x float> %wn, ptr addrspace(3) %pw, align 16",
    "  %pp = getelementptr [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %oi
  %pv = load <4 x float>, ptr addrspace(3) %pp, align 16
  %pn = insertelement <4 x float> %pv, float 9.999000e+03, i32 %j
  store <4 x float> %pn, ptr addrspace(3) %pp, align 16",
    "  %pr = getelementptr inbounds [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %ri
  %rv = load <4 x float>, ptr addrspace(3) %pr, align 16
  %lr = extractelement <4 x float> %rv, i32 %c",
    "  %pq = getelementptr [64 x <4 x float>], ptr addrspace(3) @v, i64 0, i64 %qi
  %qv = load <4 x float>, ptr addrspace(3) %pq, align 16
  %lp = extractelement <4 x float> %qv, i32 %j",
];

/// What [`RUN_TIME_VECTOR`] writes: `None`, any word, for the load past the array.
fn run_time_vector_words() -> Vec<Option<u32>> {
    let f = |v: u32| Some((v as f32).to_bits());
    let v: Vec<[u32; 4]> = (0..64u32)
        .map(|t| {
            let mut e = [0, 1, 2, 3].map(|k| 1000 + 4 * t + k);
            e[(t & 3) as usize] = 5000 + t;
            e
        })
        .collect();
    let mut w: Vec<Option<u32>> = (0..64usize)
        .map(|t| f(v[(t + 1) & 63][(t >> 1) & 3]))
        .collect();
    w.extend((0..64usize).map(|t| f(v[t ^ 1][2])));
    w.extend(v.iter().flatten().map(|e| f(*e)));
    w.push(None);
    w.resize(512, Some(0));
    w
}

/// Over `float4 w[4]`, 64 threads, every vector index a constant: thread 0 stores
/// `1000 + 4k + c` in `w[k][c]` (one `float4` store a vector) and `5000` in component
/// `(out[511] + 1) & 3` (1) of `w[2]` (`WRITE`); after a barrier, with `i = out[511] + t`,
/// `out[t]` is component `i & 3` of `w[1]` and `out[64 + t]` component `(i >> 2) & 3` of `w[2]`
/// (`READ`), and thread 0 copies `w` to `out[128..144]` (one `float4` load a vector).
const CONSTANT_VECTOR: &str = r#"@w = internal addrspace(3) global [4 x <4 x float>] undef, align 16

define void @NAME(ptr addrspace(1) %out, i32 %t) {
entry:
  %ti = zext i32 %t to i64
  %zp = getelementptr inbounds i32, ptr addrspace(1) %out, i64 511
  %z = load i32, ptr addrspace(1) %zp, align 4
  %w1 = getelementptr inbounds [4 x <4 x float>], ptr addrspace(3) @w, i64 0, i64 1
  %w2 = getelementptr inbounds [4 x <4 x float>], ptr addrspace(3) @w, i64 0, i64 2
  %w3 = getelementptr inbounds [4 x <4 x float>], ptr addrspace(3) @w, i64 0, i64 3
  %first = icmp eq i32 %t, 0
  br i1 %first, label %init, label %inited
init:
  store <4 x float> <float 1.000000e+03, float 1.001000e+03, float 1.002000e+03, float 1.003000e+03>, ptr addrspace(3) @w, align 16
  store <4 x float> <float 1.004000e+03, float 1.005000e+03, float 1.006000e+03, float 1.007000e+03>, ptr addrspace(3) %w1, align 16
  store <4 x float> <float 1.008000e+03, float 1.009000e+03, float 1.010000e+03, float 1.011000e+03>, ptr addrspace(3) %w2, align 16
  store <4 x float> <float 1.012000e+03, float 1.013000e+03, float 1.014000e+03, float 1.015000e+03>, ptr addrspace(3) %w3, align 16
  %j1 = add i32 %z, 1
  %j = and i32 %j1, 3
  %jj = zext i32 %j to i64
WRITE
  br label %inited
inited:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %i = add i32 %z, %t
  %c = and i32 %i, 3
  %ci = zext i32 %c to i64
  %d1 = lshr i32 %i, 2
  %d = and i32 %d1, 3
  %di = zext i32 %d to i64
READ
  %b1 = bitcast float %l1 to i32
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %ti
  store i32 %b1, ptr addrspace(1) %o1, align 4
  %b2 = bitcast float %l2 to i32
  %t64 = add i64 %ti, 64
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %t64
  store i32 %b2, ptr addrspace(1) %o2, align 4
  br i1 %first, label %dump, label %done
dump:
  %v0 = load <4 x float>, ptr addrspace(3) @w, align 16
  %v1 = load <4 x float>, ptr addrspace(3) %w1, align 16
  %v2 = load <4 x float>, ptr addrspace(3) %w2, align 16
  %v3 = load <4 x float>, ptr addrspace(3) %w3, align 16
  %u0 = bitcast <4 x float> %v0 to <4 x i32>
  %u1 = bitcast <4 x float> %v1 to <4 x i32>
  %u2 = bitcast <4 x float> %v2 to <4 x i32>
  %u3 = bitcast <4 x float> %v3 to <4 x i32>
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 128
  store <4 x i32> %u0, ptr addrspace(1) %q0, align 16
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 132
  store <4 x i32> %u1, ptr addrspace(1) %q1, align 16
  %q2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 136
  store <4 x i32> %u2, ptr addrspace(1) %q2, align 16
  %q3 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 140
  store <4 x i32> %u3, ptr addrspace(1) %q3, align 16
  br label %done
done:
  ret void
}
"#;

/// [`CONSTANT_VECTOR`]'s accesses of a component at a run-time index, each through a
/// `getelementptr` into the vector: `WRITE` and `READ`.
const CONSTANT_VECTOR_GEP: [&str; 2] = [
    "  %pw = getelementptr inbounds [4 x <4 x float>], ptr addrspace(3) @w, i64 0, i64 2, i64 %jj
  store float 5.000000e+03, ptr addrspace(3) %pw, align 4",
    "  %p1 = getelementptr inbounds [4 x <4 x float>], ptr addrspace(3) @w, i64 0, i64 1, i64 %ci
  %l1 = load float, ptr addrspace(3) %p1, align 4
  %p2 = getelementptr inbounds [4 x <4 x float>], ptr addrspace(3) @w, i64 0, i64 2, i64 %di
  %l2 = load float, ptr addrspace(3) %p2, align 4",
];

/// [`CONSTANT_VECTOR`]'s accesses of a component at a run-time index, each through the vector.
const CONSTANT_VECTOR_LANES: [&str; 2] = [
    "  %wv = load <4 x float>, ptr addrspace(3) %w2, align 16
  %wn = insertelement <4 x float> %wv, float 5.000000e+03, i32 %j
  store <4 x float> %wn, ptr addrspace(3) %w2, align 16",
    "  %r1 = load <4 x float>, ptr addrspace(3) %w1, align 16
  %l1 = extractelement <4 x float> %r1, i32 %c
  %r2 = load <4 x float>, ptr addrspace(3) %w2, align 16
  %l2 = extractelement <4 x float> %r2, i32 %d",
];

/// What [`CONSTANT_VECTOR`] writes.
fn constant_vector_words() -> Vec<Option<u32>> {
    let f = |v: u32| Some((v as f32).to_bits());
    let mut w: [[u32; 4]; 4] =
        std::array::from_fn(|k| [0, 1, 2, 3].map(|c| 1000 + 4 * k as u32 + c));
    w[2][1] = 5000;
    let mut out: Vec<Option<u32>> = (0..64usize).map(|t| f(w[1][t & 3])).collect();
    out.extend((0..64usize).map(|t| f(w[2][(t >> 2) & 3])));
    out.extend(w.iter().flatten().map(|e| f(*e)));
    out.resize(512, Some(0));
    out
}

/// `template` as kernel `name`, each of its placeholders replaced by the access in `parts`.
fn kernel(name: &str, template: &str, holes: &[&str], parts: &[&str]) -> String {
    let mut body = template.replace("@NAME", &format!("@{name}"));
    for (hole, part) in holes.iter().zip(parts) {
        body = body.replace(&format!("\n{hole}\n"), &format!("\n{part}\n"));
    }
    format!(
        "{body}{}!2 = !{{!3, !4}}\n!3 = {}\n!4 = {}\n",
        TAIL.replace("NAME", name),
        OUT_MD.replace("IX", "0"),
        TID_MD.replace("IX", "1"),
    )
}

/// The form the plan gives the kernel's one threadgroup array.
#[derive(Clone, Copy, Debug)]
enum Form {
    /// In the arena, no typed object.
    Arena,
    /// A typed `Workgroup` object of `count` elements of its held type: the flat form's leaves
    /// and sink leaf, or 1, the object in its own type.
    Typed { count: u32 },
}

/// Kernel `name` translates and validates on every profile, takes `form`, stays in its memory with
/// `bare` accesses at a run-time index its masks bound, and writes `want` in the interpreter.
fn check(name: &str, source: &str, (form, bare): (Form, usize), want: &[Option<u32>]) {
    let Some(bc) = assemble(name, source) else {
        return;
    };
    for stem in PROFILES {
        let what = format!("{name} on {stem}");
        let prof = queried(stem);
        let a = compile(&bc, name, &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let (plan, m) = typed_module(&bc, name, &prof).expect("module");
        let local = &plan.families.access.local;
        match form {
            Form::Arena => {
                assert!(local.tg.is_some(), "{what}: the arena");
                assert!(local.typed.is_empty(), "{what}: no typed object");
            }
            Form::Typed { count } => {
                assert_eq!(local.tg, None, "{what}: no arena");
                let counts: Vec<u32> = local.typed.iter().map(|o| o.count).collect();
                assert_eq!(counts, [count], "{what}: one typed object");
            }
        }
        let open = unbounded_chains(&a.module.words);
        assert_eq!(open.len(), bare, "{what}: chains with no clamp {open:?}");
        let got = run_checked(&m, &resources_of(&plan, &[], 512))
            .unwrap_or_else(|trap| panic!("{what}: {trap}"));
        assert!(holds(&got, want), "{what}: got {got:?}, want {want:?}");
    }
}

/// A run-time component of a run-time vector through a `getelementptr` into it: the array stays
/// in the arena, every word in range is the program's, and the store past the array changes
/// none of them.
#[test]
fn a_run_time_lane_of_a_run_time_vector_through_a_gep_stays_in_the_arena() {
    let name = "tg_vec_lane_gep";
    let source = kernel(
        name,
        RUN_TIME_VECTOR,
        &["WRITE", "PAST", "READ", "PASTREAD"],
        &RUN_TIME_VECTOR_GEP,
    );
    check(name, &source, (Form::Arena, 1), &run_time_vector_words());
}

/// A run-time component of a run-time vector through the vector: every access is the leaf, so
/// the array is flat, its 64 leaves and the sink leaf, and its constant component (`v[i].z`)
/// reads that lane of the leaf.
#[test]
fn a_run_time_lane_of_a_run_time_vector_through_the_vector_is_flat() {
    let name = "tg_vec_lane_vector";
    let source = kernel(
        name,
        RUN_TIME_VECTOR,
        &["WRITE", "PAST", "READ", "PASTREAD"],
        &RUN_TIME_VECTOR_LANES,
    );
    check(
        name,
        &source,
        (Form::Typed { count: 65 }, 1),
        &run_time_vector_words(),
    );
}

/// A run-time component of a constant vector through a `getelementptr` into it: the array stays
/// in the arena.
#[test]
fn a_run_time_lane_of_a_constant_vector_through_a_gep_stays_in_the_arena() {
    let name = "tg_const_lane_gep";
    let source = kernel(
        name,
        CONSTANT_VECTOR,
        &["WRITE", "READ"],
        &CONSTANT_VECTOR_GEP,
    );
    check(name, &source, (Form::Arena, 3), &constant_vector_words());
}

/// A run-time component of a constant vector through the vector: every access is at a constant
/// offset, so the array is typed in its own type.
#[test]
fn a_run_time_lane_of_a_constant_vector_through_the_vector_stays_typed() {
    let name = "tg_const_lane_vector";
    let source = kernel(
        name,
        CONSTANT_VECTOR,
        &["WRITE", "READ"],
        &CONSTANT_VECTOR_LANES,
    );
    check(
        name,
        &source,
        (Form::Typed { count: 1 }, 0),
        &constant_vector_words(),
    );
}
