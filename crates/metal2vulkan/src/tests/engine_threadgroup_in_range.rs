//! Every threadgroup access at a run-time offset stays inside the module's workgroup memory, on
//! `Device::from_queries`' profiles, in both forms of the arena.
//!
//! - **Past the end.** Authored kernels store, load, read-modify-write, store a `float4`, store a
//!   `short` and add atomically past a `[[threadgroup(0)]]` region at a run-time index. Each runs
//!   in the interpreter at 32 lanes without a trap, keeps every word of the region, and loads 0
//!   past its end.
//! - **Metal's words.** The five-argument kernel of the oracle recording (job m3-max-95599, Apple
//!   M3 Max, macOS 27.0.1, build 26A434) reads back the words Metal wrote there: the arguments in
//!   order in one arena, a write past argument 2 landing in arguments 3 and 4 and in the arena's
//!   end rounded up to 64 bytes, zeros past it.
//! - **The limit.** An arena of exactly lavapipe's `maxComputeSharedMemorySize` has no room past
//!   it: a store past its end may change its last 16 bytes, and a load past it reads 0. On a
//!   device with room the sink lies past the arena and no word of it changes.
//! - **Structure.** Every access chain into a zero-initialized `Workgroup` variable (the
//!   program's threadgroup memory) indexes with a constant or with an index taken from a `UMin`
//!   through constant shifts and additions ([`unbounded_chains`]).
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

use std::collections::{BTreeMap, BTreeSet};

use crate::pipeline::sym::SpecKey;
use crate::pipeline::testing::{compile, link_and_validate, typed_module};
use crate::spirv::interp::{run, Config, Order, SubgroupSize};

use super::engine_threadgroup_floats::{
    assemble, queried, resources_of, run_both, OUT_MD, PROFILES, TAIL, TID_MD,
};

/// A `[[threadgroup(n)]]` argument of `ty`, parameter `ix`.
fn region_md(ix: u32, n: u32, ty: &str, name: &str) -> String {
    format!(
        r#"!{{i32 {ix}, !"air.buffer", !"air.location_index", i32 {n}, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"{ty}", !"air.arg_name", !"{name}"}}"#
    )
}

/// `body` as kernel `name` over one `[[threadgroup(0)]]` region `%a` of `ty`, with `declares`.
fn one_region(name: &str, ty: &str, body: &str, declares: &str) -> String {
    format!(
        "define void @{name}(ptr addrspace(3) %a, ptr addrspace(1) %out, i32 %t) {{\n{body}}}\n\
{declares}{}!2 = !{{!3, !4, !5}}\n!3 = {}\n!4 = {}\n!5 = {}\n",
        TAIL.replace("NAME", name),
        region_md(0, 0, ty, "a"),
        OUT_MD.replace("IX", "1"),
        TID_MD.replace("IX", "2"),
    )
}

/// Over a region of 64 `float`s, 64 threads: thread `t` stores `t` at word `t`; after a barrier
/// it stores past the region (word `t + 64`), loads past it (word `t + 1000`), adds 1 to word
/// `t + 64` and stores a `float4` at word `4 t + 256`; after a second barrier `out[t]` is word `t`,
/// `out[64 + t]` the load past the region and `out[128 + t]` the read-modify-write's load.
const FLOATS_PAST: &str = r#"  %ft = uitofp i32 %t to float
  %p = getelementptr inbounds float, ptr addrspace(3) %a, i32 %t
  store float %ft, ptr addrspace(3) %p, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %past = add i32 %t, 64
  %q = getelementptr inbounds float, ptr addrspace(3) %a, i32 %past
  store float 7.000000e+00, ptr addrspace(3) %q, align 4
  %far = add i32 %t, 1000
  %qf = getelementptr inbounds float, ptr addrspace(3) %a, i32 %far
  %x = load float, ptr addrspace(3) %qf, align 4
  %z = load float, ptr addrspace(3) %q, align 4
  %z1 = fadd float %z, 1.000000e+00
  store float %z1, ptr addrspace(3) %q, align 4
  %t4 = shl i32 %t, 2
  %w4 = add i32 %t4, 256
  %q4 = getelementptr inbounds float, ptr addrspace(3) %a, i32 %w4
  store <4 x float> <float 1.000000e+00, float 2.000000e+00, float 3.000000e+00, float 4.000000e+00>, ptr addrspace(3) %q4, align 16
  tail call void @air.wg.barrier(i32 2, i32 1)
  %r = load float, ptr addrspace(3) %p, align 4
  %ro = fptoui float %r to i32
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %ro, ptr addrspace(1) %o, align 4
  %xo = fptoui float %x to i32
  %t64 = add i32 %t, 64
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t64
  store i32 %xo, ptr addrspace(1) %o1, align 4
  %zo = fptoui float %z to i32
  %t128 = add i32 %t, 128
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t128
  store i32 %zo, ptr addrspace(1) %o2, align 4
  ret void
"#;

/// Over a region of 64 `int` words, 64 threads: thread `t` stores `t + 100` at word `t`; after a
/// barrier it stores past the region (word `t + 64`), loads past it (word `t + 1000`), adds 1 to
/// word `t + 64`, stores a `short` at half-word `2 t + 300` and adds 1 atomically at word
/// `t + 96`; after a second barrier `out[t]` is word `t`, `out[64 + t]` the load past the
/// region, `out[128 + t]` the read-modify-write's load and `out[192 + t]` the atomic's result.
/// The `short` keeps the arena of composed words.
const WORDS_PAST: &str = r#"  %v = add i32 %t, 100
  %p = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %t
  store i32 %v, ptr addrspace(3) %p, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %past = add i32 %t, 64
  %q = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %past
  store i32 7, ptr addrspace(3) %q, align 4
  %far = add i32 %t, 1000
  %qf = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %far
  %x = load i32, ptr addrspace(3) %qf, align 4
  %z = load i32, ptr addrspace(3) %q, align 4
  %z1 = add i32 %z, 1
  store i32 %z1, ptr addrspace(3) %q, align 4
  %t2 = shl i32 %t, 1
  %h = add i32 %t2, 300
  %qh = getelementptr inbounds i16, ptr addrspace(3) %a, i32 %h
  store i16 5, ptr addrspace(3) %qh, align 2
  %at = add i32 %t, 96
  %qa = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %at
  %old = tail call i32 @air.atomic.local.add.u.i32(ptr addrspace(3) %qa, i32 1, i32 0, i32 1, i1 true)
  tail call void @air.wg.barrier(i32 2, i32 1)
  %r = load i32, ptr addrspace(3) %p, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %r, ptr addrspace(1) %o, align 4
  %t64 = add i32 %t, 64
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t64
  store i32 %x, ptr addrspace(1) %o1, align 4
  %t128 = add i32 %t, 128
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t128
  store i32 %z, ptr addrspace(1) %o2, align 4
  %t192 = add i32 %t, 192
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t192
  store i32 %old, ptr addrspace(1) %o3, align 4
  ret void
"#;

const ATOMIC_DECL: &str =
    "declare i32 @air.atomic.local.add.u.i32(ptr addrspace(3), i32, i32, i32, i1)\n";

/// The interpreter's run of `m` at 32 lanes in both scheduling orders, or the first trap.
fn run_checked(
    m: &crate::spirv::ir::TypedModule,
    res: &crate::spirv::interp::Resources,
) -> Result<Vec<u32>, String> {
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            subgroup: SubgroupSize::W32,
            order,
            ..Config::default()
        };
        run(m, &cfg, res.clone()).map_err(|e| format!("{order:?}: {e:?}"))?;
    }
    Ok(run_both(m, res))
}

/// The SPIR-V opcodes [`unbounded_chains`] reads.
mod op {
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const EXT_INST: u32 = 12;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_NULL: u32 = 46;
    pub const VARIABLE: u32 = 59;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    pub const PTR_ACCESS_CHAIN: u32 = 67;
    pub const IADD: u32 = 128;
    pub const SHIFT_RIGHT_LOGICAL: u32 = 194;
    pub const WORKGROUP: u32 = 4;
    pub const GLSL_UMIN: u32 = 38;
}

/// The access chains of `words` into a zero-initialized `Workgroup` variable (the program's
/// threadgroup memory: the arena and its typed objects; the translator's own exchange and vote
/// words have no initializer) with an index that is neither a constant nor bounded: an index is
/// bounded where it is a GLSL `UMin`, or a constant shift right or a sum with a constant of a
/// bounded index. Each entry is the chain's result id and the index's.
fn unbounded_chains(words: &[u32]) -> Vec<(u32, u32)> {
    let mut defs: BTreeMap<u32, (u32, Vec<u32>)> = BTreeMap::new();
    let mut glsl = BTreeSet::new();
    let mut roots = BTreeSet::new();
    let mut chains = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let (n, code) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        let w = &words[i..(i + n.max(1)).min(words.len())];
        match code {
            op::EXT_INST_IMPORT => {
                let name: Vec<u8> = w[2..].iter().flat_map(|x| x.to_le_bytes()).collect();
                if name.starts_with(b"GLSL.std.450") {
                    glsl.insert(w[1]);
                }
            }
            op::VARIABLE if w.len() >= 5 && w[3] == op::WORKGROUP => {
                roots.insert(w[2]);
            }
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::PTR_ACCESS_CHAIN => {
                chains.push((w[2], w[3], w[4..].to_vec()));
            }
            _ => {}
        }
        if w.len() >= 3 {
            defs.insert(w[2], (code, w[3..].to_vec()));
        }
        i += n.max(1);
    }
    let is_const = |id: u32| {
        defs.get(&id)
            .is_some_and(|(c, _)| *c == op::CONSTANT || *c == op::CONSTANT_NULL)
    };
    fn bounded(
        id: u32,
        defs: &BTreeMap<u32, (u32, Vec<u32>)>,
        glsl: &BTreeSet<u32>,
        is_const: &dyn Fn(u32) -> bool,
        depth: u32,
    ) -> bool {
        let Some((code, ops)) = defs.get(&id) else {
            return false;
        };
        match (*code, ops.as_slice()) {
            (op::EXT_INST, [set, inst, ..]) => glsl.contains(set) && *inst == op::GLSL_UMIN,
            (op::SHIFT_RIGHT_LOGICAL, [a, s]) if is_const(*s) && depth < 8 => {
                bounded(*a, defs, glsl, is_const, depth + 1)
            }
            (op::IADD, [a, b]) if depth < 8 => {
                (is_const(*b) && bounded(*a, defs, glsl, is_const, depth + 1))
                    || (is_const(*a) && bounded(*b, defs, glsl, is_const, depth + 1))
            }
            _ => false,
        }
    }
    // A chain's root: the variable its base reaches through other chains.
    let bases: BTreeMap<u32, u32> = chains.iter().map(|(id, base, _)| (*id, *base)).collect();
    let root = |mut id: u32| {
        for _ in 0..16 {
            match bases.get(&id) {
                Some(b) => id = *b,
                None => break,
            }
        }
        id
    };
    let mut out = Vec::new();
    for (id, base, indices) in &chains {
        if !roots.contains(&root(*base)) {
            continue;
        }
        for &ix in indices {
            if !is_const(ix) && !bounded(ix, &defs, &glsl, &is_const, 0) {
                out.push((*id, ix));
            }
        }
    }
    out
}

/// A kernel's words through `compile`, on profile `stem`, linked and validated.
fn words_of(bc: &[u8], entry: &str, stem: &str) -> Vec<u32> {
    let prof = queried(stem);
    let what = format!("{entry} on {stem}");
    let a = compile(bc, entry, &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
    link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
    a.module.words.to_vec()
}

/// [`FLOATS_PAST`] and [`WORDS_PAST`], with the words each answers: every word of the region
/// kept, and 0 for each load past it and for the atomic's result.
fn past_kernels() -> Vec<(&'static str, String, Vec<u32>)> {
    let floats: Vec<u32> = (0..64).chain(std::iter::repeat_n(0, 128)).collect();
    let words: Vec<u32> = (100..164).chain(std::iter::repeat_n(0, 192)).collect();
    vec![
        (
            "tg_floats_past",
            one_region("tg_floats_past", "float", FLOATS_PAST, ""),
            floats,
        ),
        (
            "tg_words_past",
            one_region("tg_words_past", "int", WORDS_PAST, ATOMIC_DECL),
            words,
        ),
    ]
}

/// Stores, loads, a read-modify-write, a `float4` and a `short` store, and an atomic past a
/// 256-byte region at run-time indices run in the interpreter at 32 lanes without a trap, in the
/// arena of `float` words and in the composed one: the region keeps every word, each load past it
/// reads 0, and the atomic past it answers 0.
#[test]
fn accesses_past_a_threadgroup_region_stay_in_its_memory() {
    let length = [(SpecKey::TgLength(0), 256)];
    for (entry, kernel, want) in past_kernels() {
        let Some(bc) = assemble(entry, &kernel) else {
            return;
        };
        for stem in PROFILES {
            let what = format!("{entry} on {stem}");
            let prof = queried(stem);
            let a = compile(&bc, entry, &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (plan, m) = typed_module(&bc, entry, &prof).expect("module");
            let got = run_checked(&m, &resources_of(&plan, &length, want.len()))
                .unwrap_or_else(|trap| panic!("{what}: {trap}"));
            assert_eq!(got, want, "{what}");
        }
    }
}

/// Every access chain into the program's threadgroup memory of the past-the-end kernels indexes
/// with a constant or a bounded index ([`unbounded_chains`]), in both forms of the arena.
#[test]
fn no_threadgroup_chain_takes_an_unbounded_index() {
    for (entry, kernel, _) in past_kernels() {
        let Some(bc) = assemble(entry, &kernel) else {
            return;
        };
        for stem in PROFILES {
            let words = words_of(&bc, entry, stem);
            let open = unbounded_chains(&words);
            assert!(
                open.is_empty(),
                "{entry} on {stem}: chains with unbounded indices (chain, index): {open:?}"
            );
        }
    }
}

/// The oracle's five-argument kernel, our authored MSL probe's mode 0 as AIR: arguments 0 to 4,
/// `float`s, set to 0, 256, 256, 16 and 16 bytes. 64 threads: thread `t` writes `1000000 + t` at
/// `a1[t]` and, below 4, `2000000 + t` and `3000000 + t` at `a3[t]` and `a4[t]`; after a barrier
/// it zeroes `a2[t]` and `a2[t + 64]`, and after another adds `1 + i` to each `a2[i]` of the two;
/// after a third, thread `t` reads back word `j = (t + 1) & 63` of each region of the output:
/// `out[j]` is `a2[j]`, `out[64 + j]` `a2[64 + j]`, `out[128 + j]` `a1[j]`, and `out[192 + j]` is
/// `a3[j]` for `j < 4`, `a4[j - 4]` for `j < 8` and `a0[j - 8]` for `j < 24`.
const FIVE: &str = r#"define void @tg_five(ptr addrspace(3) %a0, ptr addrspace(3) %a1, ptr addrspace(3) %a2, ptr addrspace(3) %a3, ptr addrspace(3) %a4, ptr addrspace(1) %out, i32 %t) {
entry:
  %ft = uitofp i32 %t to float
  %m1 = fadd float %ft, 1.000000e+06
  %p1 = getelementptr inbounds float, ptr addrspace(3) %a1, i32 %t
  store float %m1, ptr addrspace(3) %p1, align 4
  %small = icmp ult i32 %t, 4
  br i1 %small, label %marks, label %fill

marks:
  %m3 = fadd float %ft, 2.000000e+06
  %p3 = getelementptr inbounds float, ptr addrspace(3) %a3, i32 %t
  store float %m3, ptr addrspace(3) %p3, align 4
  %m4 = fadd float %ft, 3.000000e+06
  %p4 = getelementptr inbounds float, ptr addrspace(3) %a4, i32 %t
  store float %m4, ptr addrspace(3) %p4, align 4
  br label %fill

fill:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %p20 = getelementptr inbounds float, ptr addrspace(3) %a2, i32 %t
  store float 0.000000e+00, ptr addrspace(3) %p20, align 4
  %t64 = add i32 %t, 64
  %p21 = getelementptr inbounds float, ptr addrspace(3) %a2, i32 %t64
  store float 0.000000e+00, ptr addrspace(3) %p21, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %x0 = load float, ptr addrspace(3) %p20, align 4
  %c0 = fadd float %ft, 1.000000e+00
  %y0 = fadd float %x0, %c0
  store float %y0, ptr addrspace(3) %p20, align 4
  %x1 = load float, ptr addrspace(3) %p21, align 4
  %ft64 = uitofp i32 %t64 to float
  %c1 = fadd float %ft64, 1.000000e+00
  %y1 = fadd float %x1, %c1
  store float %y1, ptr addrspace(3) %p21, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %t1 = add i32 %t, 1
  %j = and i32 %t1, 63
  %q0 = getelementptr inbounds float, ptr addrspace(3) %a2, i32 %j
  %v0 = load float, ptr addrspace(3) %q0, align 4
  %b0 = bitcast float %v0 to i32
  %o0 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %j
  store i32 %b0, ptr addrspace(1) %o0, align 4
  %j64 = add i32 %j, 64
  %q1 = getelementptr inbounds float, ptr addrspace(3) %a2, i32 %j64
  %v1 = load float, ptr addrspace(3) %q1, align 4
  %b1 = bitcast float %v1 to i32
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %j64
  store i32 %b1, ptr addrspace(1) %o1, align 4
  %q2 = getelementptr inbounds float, ptr addrspace(3) %a1, i32 %j
  %v2 = load float, ptr addrspace(3) %q2, align 4
  %b2 = bitcast float %v2 to i32
  %j128 = add i32 %j, 128
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %j128
  store i32 %b2, ptr addrspace(1) %o2, align 4
  %j192 = add i32 %j, 192
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %j192
  %lt4 = icmp ult i32 %j, 4
  br i1 %lt4, label %r3, label %n4

r3:
  %q3 = getelementptr inbounds float, ptr addrspace(3) %a3, i32 %j
  %v3 = load float, ptr addrspace(3) %q3, align 4
  %b3 = bitcast float %v3 to i32
  store i32 %b3, ptr addrspace(1) %o3, align 4
  br label %done

n4:
  %lt8 = icmp ult i32 %j, 8
  br i1 %lt8, label %r4, label %n0

r4:
  %k4 = sub i32 %j, 4
  %q4 = getelementptr inbounds float, ptr addrspace(3) %a4, i32 %k4
  %v4 = load float, ptr addrspace(3) %q4, align 4
  %b4 = bitcast float %v4 to i32
  store i32 %b4, ptr addrspace(1) %o3, align 4
  br label %done

n0:
  %lt24 = icmp ult i32 %j, 24
  br i1 %lt24, label %r0, label %done

r0:
  %k0 = sub i32 %j, 8
  %q5 = getelementptr inbounds float, ptr addrspace(3) %a0, i32 %k0
  %v5 = load float, ptr addrspace(3) %q5, align 4
  %b5 = bitcast float %v5 to i32
  store i32 %b5, ptr addrspace(1) %o3, align 4
  br label %done

done:
  ret void
}
"#;

/// The words Metal answered for [`FIVE`]'s output on the M3 Max (job m3-max-95599, macOS 27.0.1,
/// build 26A434; the MSL probe's mode 0 at 64 threads, the same in 3 runs of each of 3
/// processes): `a2`'s own 64 words, its next 16 (arguments 3 and 4, then the arena's end rounded
/// up from 544 to 576 bytes) read back as written, 0 past them, `a1`'s marks, and
/// argument 0 (length 0) at `a1`'s start.
fn metals_words() -> Vec<u32> {
    let f = |v: u32| (v as f32).to_bits();
    let mut out: Vec<u32> = (0..80).map(|i| f(1 + i)).collect();
    out.extend(std::iter::repeat_n(0, 48));
    out.extend((0..64).map(|i| f(1_000_000 + i)));
    out.extend((64..72).map(|i| f(1 + i)));
    out.extend((0..16).map(|i| f(1_000_000 + i)));
    out
}

/// [`FIVE`] on our SPIR-V in the interpreter at 32 lanes reads back Metal's words
/// ([`metals_words`]) on every profile.
#[test]
fn the_five_argument_kernel_reads_back_metals_words() {
    let mds: Vec<String> = ["a0", "a1", "a2", "a3", "a4"]
        .iter()
        .enumerate()
        .map(|(n, name)| region_md(n as u32, n as u32, "float", name))
        .collect();
    let kernel = format!(
        "{FIVE}{}!2 = !{{!3, !4, !5, !6, !7, !10, !11}}\n!3 = {}\n!4 = {}\n!5 = {}\n!6 = {}\n!7 = {}\n!10 = {}\n!11 = {}\n",
        TAIL.replace("NAME", "tg_five"),
        mds[0],
        mds[1],
        mds[2],
        mds[3],
        mds[4],
        OUT_MD.replace("IX", "5"),
        TID_MD.replace("IX", "6"),
    );
    let Some(bc) = assemble("tg_five", &kernel) else {
        return;
    };
    let lengths = [
        (SpecKey::TgLength(0), 0),
        (SpecKey::TgLength(1), 256),
        (SpecKey::TgLength(2), 256),
        (SpecKey::TgLength(3), 16),
        (SpecKey::TgLength(4), 16),
    ];
    let want = metals_words();
    for stem in PROFILES {
        let what = format!("tg_five on {stem}");
        let prof = queried(stem);
        let a = compile(&bc, "tg_five", &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let (plan, m) = typed_module(&bc, "tg_five", &prof).expect("module");
        let got = run_checked(&m, &resources_of(&plan, &lengths, want.len()))
            .unwrap_or_else(|trap| panic!("{what}: {trap}"));
        assert_eq!(got, want, "{what}");
    }
}

/// Over a region of `WORDS` `float`s, 64 threads: each thread stores each of its words' indices;
/// after a barrier thread `t` stores 9 past the region (word `WORDS + t`) and loads past it (word
/// `WORDS + 100 + t`) into `out[t]`; after a second barrier `out[64 + k]` is word `WORDS - 4 + k`
/// (`k < 4`) and `out[68 + t]` word `128 t`.
const AT_THE_LIMIT: &str = r#"entry:
  br label %fill

fill:
  %i = phi i32 [ %t, %entry ], [ %i2, %fill ]
  %f = uitofp i32 %i to float
  %pa = getelementptr inbounds float, ptr addrspace(3) %a, i32 %i
  store float %f, ptr addrspace(3) %pa, align 4
  %i2 = add i32 %i, 64
  %more = icmp ult i32 %i2, WORDS
  br i1 %more, label %fill, label %past

past:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %w = add i32 %t, WORDS
  %q = getelementptr inbounds float, ptr addrspace(3) %a, i32 %w
  store float 9.000000e+00, ptr addrspace(3) %q, align 4
  %wf = add i32 %w, 100
  %qf = getelementptr inbounds float, ptr addrspace(3) %a, i32 %wf
  %x = load float, ptr addrspace(3) %qf, align 4
  %xo = fptoui float %x to i32
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %xo, ptr addrspace(1) %o, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %small = icmp ult i32 %t, 4
  br i1 %small, label %last, label %spread

last:
  %l = add i32 %t, LAST4
  %ql = getelementptr inbounds float, ptr addrspace(3) %a, i32 %l
  %y = load float, ptr addrspace(3) %ql, align 4
  %yo = fptoui float %y to i32
  %t64 = add i32 %t, 64
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t64
  store i32 %yo, ptr addrspace(1) %o1, align 4
  br label %spread

spread:
  %s = shl i32 %t, 7
  %qs = getelementptr inbounds float, ptr addrspace(3) %a, i32 %s
  %z = load float, ptr addrspace(3) %qs, align 4
  %zo = fptoui float %z to i32
  %t68 = add i32 %t, 68
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t68
  store i32 %zo, ptr addrspace(1) %o2, align 4
  ret void
"#;

/// A region of exactly 32768 bytes, lavapipe's `maxComputeSharedMemorySize`: the module is valid
/// and runs without a trap, every word before the last 16 bytes keeps its value, a load past the
/// end reads 0, and each of the last four words is its own value or the 9 a store past the end
/// wrote (the sink overlaps them; `memory::arena`). On a profile with room past the arena
/// (NVIDIA's 49152), the last four words keep their values too.
#[test]
fn an_arena_at_the_limit_keeps_its_words_but_the_last_sink_wide_ones() {
    const WORDS: u32 = 8192;
    let body = AT_THE_LIMIT
        .replace("LAST4", &(WORDS - 4).to_string())
        .replace("WORDS", &WORDS.to_string());
    let kernel = one_region("tg_limit", "float", &body, "");
    let Some(bc) = assemble("tg_limit", &kernel) else {
        return;
    };
    let length = [(SpecKey::TgLength(0), u64::from(4 * WORDS))];
    for (stem, room) in [("lavapipe", false), ("nvidia-rtx50-linux", true)] {
        let what = format!("tg_limit on {stem}");
        let prof = queried(stem);
        let a = compile(&bc, "tg_limit", &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let (plan, m) = typed_module(&bc, "tg_limit", &prof).expect("module");
        let got = run_checked(&m, &resources_of(&plan, &length, 132))
            .unwrap_or_else(|trap| panic!("{what}: {trap}"));
        assert_eq!(&got[..64], &[0; 64][..], "{what}: loads past the end");
        for k in 0..4u32 {
            let word = got[64 + k as usize];
            let own = WORDS - 4 + k;
            match room {
                true => assert_eq!(word, own, "{what}: last word {k}"),
                false => assert!(word == own || word == 9, "{what}: last word {k} is {word}"),
            }
        }
        let spread: Vec<u32> = (0..64).map(|t| 128 * t).collect();
        assert_eq!(&got[68..], &spread[..], "{what}: words in range");
    }
}
