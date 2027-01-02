//! Every threadgroup access at a run-time offset stays inside the module's workgroup memory, on
//! `Device::from_queries`' profiles, in both forms of the arena.
//!
//! - **Past the end.** Authored kernels store, load, read-modify-write, store a `float4`, store a
//!   `short` and add atomically past a `[[threadgroup(0)]]` region at a run-time index. Each runs
//!   in the interpreter at 32 lanes without a trap and keeps every word of the region; what it
//!   loads past the end is unspecified.
//! - **Null.** A pointer that is null in half of the threads: what they load through it is
//!   unspecified, and what they store there leaves the region's words. The kernels of
//!   `shader_programs/threadgroup_nulls`, whose answers are Metal's by the conformance case
//!   `threadgroup-pointers-that-may-be-null`, are made on each profile, optimized and not, the one
//!   whose arrays fill the device's threadgroup memory too.
//! - **Metal's words.** The five-argument kernel of a recording on Metal (an Apple
//!   M3 Max, macOS 27.0.1, build 26A434) reads back the words Metal wrote there: the arguments in
//!   order in one arena, a write past argument 2 landing in arguments 3 and 4 and in the arena's
//!   end rounded up to 64 bytes. Past it Metal reads zeros and the translation any value.
//! - **Kernel-local arrays.** The typed-object oracle's kernel: three local
//!   arrays, each a flat typed object, keep the M3's words where its stores stay inside one array
//!   (a store past an inner level lands in the next row), and a store past an array's end is
//!   dropped, every other array and every leaf in range intact; a load past an end completes, its
//!   value unspecified (the sink leaf's).
//! - **A padded tile.** A `float tile[32][33]` is one flat `Workgroup` array, its leaves and the
//!   sink leaf: each access one index under exactly one `UMin`, made of the GEP's own operands
//!   (no shift, and no multiply for a one-level index), with no compare, select or division,
//!   Metal's flat rows inside it ([`flat_accesses`]).
//! - **The limit.** An arena of exactly lavapipe's `maxComputeSharedMemorySize` has no room past
//!   it: a store past its end may change its last bytes, and a load past it reads them. On a
//!   device with room the sink lies past the arena and no word of it changes.
//! - **Structure.** Every access chain into a zero-initialized `Workgroup` variable (the
//!   program's threadgroup memory) indexes with a constant or with an index taken from a `UMin`
//!   through constant shifts and additions ([`unbounded_chains`]), but for one the IR bounds
//!   (`engine_threadgroup_extent`).

use std::collections::{BTreeMap, BTreeSet};

use crate::pipeline::sym::SpecKey;
use crate::pipeline::testing::{
    compile, compile_kept, engine_dir, link_and_validate, llvm_assemble, typed_module,
};
use crate::spirv::interp::{run, Config, Order, SubgroupSize};
use crate::spirv::testing::committed_profiles;

use super::engine_threadgroup_floats::{
    assemble, queried, resources_of, OUT_MD, PROFILES, TAIL, TID_MD,
};

/// A `[[threadgroup(n)]]` argument of `ty`, parameter `ix`.
pub(super) fn region_md(ix: u32, n: u32, ty: &str, name: &str) -> String {
    format!(
        r#"!{{i32 {ix}, !"air.buffer", !"air.location_index", i32 {n}, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"{ty}", !"air.arg_name", !"{name}"}}"#
    )
}

/// `body` as kernel `name` over one `[[threadgroup(0)]]` region `%a` of `ty`, with `declares`.
pub(super) fn one_region(name: &str, ty: &str, body: &str, declares: &str) -> String {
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

/// Over a region of 64 `int` words, 64 threads: thread `t` stores `t + 100` at word `t`; after a
/// barrier an odd one loads and stores its word again through a pointer that is null in the even
/// ones, which store another word through it; after a second barrier `out[t]` is word `t` and
/// `out[64 + t]` what was loaded.
const THROUGH_NULL: &str = r#"  %v = add i32 %t, 100
  %p = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %t
  store i32 %v, ptr addrspace(3) %p, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %odd = and i32 %t, 1
  %null = icmp eq i32 %odd, 0
  %q = select i1 %null, ptr addrspace(3) null, ptr addrspace(3) %p
  %x = load i32, ptr addrspace(3) %q, align 4
  %isnull = icmp eq ptr addrspace(3) %q, null
  %w = select i1 %isnull, i32 7, i32 %v
  store i32 %w, ptr addrspace(3) %q, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %r = load i32, ptr addrspace(3) %p, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %r, ptr addrspace(1) %o, align 4
  %t64 = add i32 %t, 64
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t64
  store i32 %x, ptr addrspace(1) %o1, align 4
  ret void
"#;

const ATOMIC_DECL: &str =
    "declare i32 @air.atomic.local.add.u.i32(ptr addrspace(3), i32, i32, i32, i1)\n";

/// The output's words of the interpreter's runs of `m` at 32 lanes, one of each scheduling order, or
/// the first trap.
fn run_orders(
    m: &crate::spirv::ir::TypedModule,
    res: &crate::spirv::interp::Resources,
) -> Result<[Vec<u32>; 2], String> {
    let run = |order| -> Result<Vec<u32>, String> {
        let cfg = Config {
            subgroup: SubgroupSize::W32,
            order,
            ..Config::default()
        };
        let out = run(m, &cfg, res.clone()).map_err(|e| format!("{order:?}: {e:?}"))?;
        let (words, _) = out.buffers[0].as_chunks::<4>();
        Ok(words.iter().map(|w| u32::from_le_bytes(*w)).collect())
    };
    Ok([run(Order::Forward)?, run(Order::Reverse)?])
}

/// [`run_orders`]'s words, which the two orders agree on.
pub(super) fn run_checked(
    m: &crate::spirv::ir::TypedModule,
    res: &crate::spirv::interp::Resources,
) -> Result<Vec<u32>, String> {
    let [forward, reverse] = run_orders(m, res)?;
    assert_eq!(forward, reverse, "scheduling orders disagree");
    Ok(forward)
}

/// The SPIR-V opcodes [`unbounded_chains`] and [`flat_accesses`] read.
mod op {
    pub const EXT_INST_IMPORT: u32 = crate::spv::Op::ExtInstImport as u32;
    pub const EXT_INST: u32 = crate::spv::Op::ExtInst as u32;
    pub const CONSTANT: u32 = crate::spv::Op::Constant as u32;
    pub const CONSTANT_NULL: u32 = crate::spv::Op::ConstantNull as u32;
    pub const SPEC_CONSTANT_OP: u32 = 52;
    pub const VARIABLE: u32 = crate::spv::Op::Variable as u32;
    pub const LOAD: u32 = crate::spv::Op::Load as u32;
    pub const U_CONVERT: u32 = crate::spv::Op::UConvert as u32;
    pub const S_CONVERT: u32 = crate::spv::Op::SConvert as u32;
    pub const BITCAST: u32 = crate::spv::Op::Bitcast as u32;
    pub const IMUL: u32 = crate::spv::Op::IMul as u32;
    pub const SHIFT_RIGHT_ARITHMETIC: u32 = crate::spv::Op::ShiftRightArithmetic as u32;
    pub const SHIFT_LEFT_LOGICAL: u32 = crate::spv::Op::ShiftLeftLogical as u32;
    pub const ACCESS_CHAIN: u32 = crate::spv::Op::AccessChain as u32;
    pub const IN_BOUNDS_ACCESS_CHAIN: u32 = crate::spv::Op::InBoundsAccessChain as u32;
    pub const PTR_ACCESS_CHAIN: u32 = crate::spv::Op::PtrAccessChain as u32;
    pub const IADD: u32 = crate::spv::Op::IAdd as u32;
    pub const SHIFT_RIGHT_LOGICAL: u32 = crate::spv::Op::ShiftRightLogical as u32;
    pub const TYPE_FLOAT: u32 = crate::spv::Op::TypeFloat as u32;
    pub const TYPE_ARRAY: u32 = crate::spv::Op::TypeArray as u32;
    pub const TYPE_POINTER: u32 = crate::spv::Op::TypePointer as u32;
    pub const DIVISIONS: [u32; 5] = [134, 135, 137, 138, 139];
    pub const SELECT: u32 = crate::spv::Op::Select as u32;
    /// `OpIEqual` to `OpSLessThanEqual`, the integer compares.
    pub const COMPARES: std::ops::RangeInclusive<u32> = 170..=179;
    pub const WORKGROUP: u32 = 4;
    pub const GLSL_UMIN: u32 = 38;
}

/// The access chains of `words` into a zero-initialized `Workgroup` variable (the program's
/// threadgroup memory: the arena and its typed objects; the translator's own exchange and vote
/// words have no initializer) with an index that is neither a constant nor bounded: an index is
/// bounded where it is a GLSL `UMin`, a choice between one and the bare offset by a condition fixed
/// when the pipeline is made (`access::extent`: the driver takes the bare one where every value
/// the offset has is in range), or a constant shift right or a sum with a constant of a bounded
/// index. Each entry is the chain's result id and the index's.
pub(super) fn unbounded_chains(words: &[u32]) -> Vec<(u32, u32)> {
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
        // The definitions the walk reads, each `type, result, operands`.
        if matches!(
            code,
            op::CONSTANT
                | op::CONSTANT_NULL
                | op::SPEC_CONSTANT_OP
                | op::EXT_INST
                | op::IADD
                | op::SHIFT_RIGHT_LOGICAL
                | op::SELECT
        ) && w.len() >= 3
        {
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
            (op::SELECT, [fixed, _, clamped]) if depth < 8 => {
                (defs.get(fixed)).is_some_and(|(c, _)| *c == op::SPEC_CONSTANT_OP)
                    && bounded(*clamped, defs, glsl, is_const, depth + 1)
            }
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

/// [`FLOATS_PAST`], [`WORDS_PAST`] and [`THROUGH_NULL`], with the words each answers: every word of
/// the region kept, and any value (`None`) for each load past it or through null and for the
/// atomic's result.
fn past_kernels() -> Vec<(&'static str, String, Vec<Option<u32>>)> {
    let kept = |first: u32, past: usize| -> Vec<Option<u32>> {
        let region = (first..first + 64).map(Some);
        region.chain(std::iter::repeat_n(None, past)).collect()
    };
    let (floats, words) = (kept(0, 128), kept(100, 192));
    let mut null = kept(100, 0);
    null.extend((0..64u32).map(|t| (t & 1 == 1).then_some(t + 100)));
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
        (
            "tg_through_null",
            one_region("tg_through_null", "int", THROUGH_NULL, ""),
            null,
        ),
    ]
}

/// The kernels of `threadgroup_nulls` are made on every committed profile whose threadgroup memory
/// holds them, as Apple's compiler optimizes them and without optimization.
#[test]
fn a_threadgroup_pointer_may_be_null() {
    for library in ["threadgroup_nulls", "threadgroup_nulls_unoptimized"] {
        let bc = llvm_assemble(&engine_dir().join(format!("../shader_programs/{library}.ll")));
        for (stem, p) in committed_profiles().expect("profiles") {
            for name in [
                "found",
                "found_own",
                "arrays",
                "held",
                "passed",
                "halved",
                "best",
                "list",
                "list_given",
                "list_head",
                "returned",
                "emptied",
                "never",
                "whole",
                "counted",
                "rounds",
            ] {
                // `tn_whole`'s array takes all that Metal has.
                if name == "whole" && p.fields().limits.max_compute_shared_memory_size < 32768 {
                    continue;
                }
                let what = format!("{stem} {library} tn_{name}");
                let (a, _, _) = compile_kept(&bc, &format!("tn_{name}"), &p)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            }
        }
    }
}

/// Stores, loads, a read-modify-write, a `float4` and a `short` store, and an atomic past a
/// 256-byte region at run-time indices run in the interpreter at 32 lanes without a trap, in the
/// arena of `float` words and in the composed one, and the region keeps every word.
#[test]
fn accesses_past_a_threadgroup_region_stay_in_its_memory() {
    let length = [(SpecKey::TgLength(0), 256)];
    for (entry, kernel, want) in past_kernels() {
        let bc = assemble(&kernel);
        for stem in PROFILES {
            let what = format!("{entry} on {stem}");
            let prof = queried(stem);
            let a = compile(&bc, entry, &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (plan, m) = typed_module(&bc, entry, &prof).expect("module");
            let runs = run_orders(&m, &resources_of(&plan, &length, want.len()))
                .unwrap_or_else(|trap| panic!("{what}: {trap}"));
            for got in runs {
                assert!(holds(&got, &want), "{what}: got {got:?}, want {want:?}");
            }
        }
    }
}

/// Every access chain into the program's threadgroup memory of the past-the-end kernels indexes
/// with a constant or a bounded index ([`unbounded_chains`]), in both forms of the arena.
#[test]
fn no_threadgroup_chain_takes_an_unbounded_index() {
    for (entry, kernel, _) in past_kernels() {
        let bc = assemble(&kernel);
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

/// The words Metal answered for [`FIVE`]'s output on the M3 Max (macOS 27.0.1,
/// build 26A434; the MSL probe's mode 0 at 64 threads, the same in 3 runs of each of 3
/// processes): `a2`'s own 64 words, its next 16 (arguments 3 and 4, then the arena's end rounded
/// up from 544 to 576 bytes) read back as written, `a1`'s marks, and argument 0 (length 0) at
/// `a1`'s start. Past `a2`'s next 16 words Metal read 0, where the translation's value is
/// unspecified (`None`).
fn metals_words() -> Vec<Option<u32>> {
    let f = |v: u32| Some((v as f32).to_bits());
    let mut out: Vec<Option<u32>> = (0..80).map(|i| f(1 + i)).collect();
    out.extend(std::iter::repeat_n(None, 48));
    out.extend((0..64).map(|i| f(1_000_000 + i)));
    out.extend((64..72).map(|i| f(1 + i)));
    out.extend((0..16).map(|i| f(1_000_000 + i)));
    out
}

/// [`FIVE`] on our SPIR-V in the interpreter at 32 lanes reads back Metal's words
/// ([`metals_words`]) on every profile, every word in the arena.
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
    let bc = assemble(&kernel);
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
        let runs = run_orders(&m, &resources_of(&plan, &lengths, want.len()))
            .unwrap_or_else(|trap| panic!("{what}: {trap}"));
        for got in runs {
            assert!(holds(&got, &want), "{what}: got {got:?}, want {want:?}");
        }
    }
}

/// Over two regions of 64 `int` words, 64 threads: thread `t` stores `t + 100` at word `t` of the
/// first through a pointer made an integer, moved and made a pointer again, and at word `t` of the
/// second through one that is null in the even threads, which store `t` there; after a barrier
/// `out[t]` is word `t` of the first and `out[64 + t]` that of the second.
const THROUGH_INTEGER: &str = r#"define void @tg_through_integer(ptr addrspace(3) %a, ptr addrspace(3) %b, ptr addrspace(1) %out, i32 %t) {
entry:
  %p = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %t
  %bits = ptrtoint ptr addrspace(3) %p to i64
  %past = add i64 %bits, 4
  %made = inttoptr i64 %past to ptr addrspace(3)
  %q = getelementptr inbounds i32, ptr addrspace(3) %made, i32 -1
  %v = add i32 %t, 100
  store i32 %v, ptr addrspace(3) %q, align 4
  %pb = getelementptr inbounds i32, ptr addrspace(3) %b, i32 %t
  %odd = and i32 %t, 1
  %even = icmp eq i32 %odd, 0
  %n = select i1 %even, ptr addrspace(3) null, ptr addrspace(3) %pb
  %none = icmp eq ptr addrspace(3) %n, null
  br i1 %none, label %own, label %given

own:
  store i32 %t, ptr addrspace(3) %pb, align 4
  br label %join

given:
  store i32 %v, ptr addrspace(3) %n, align 4
  br label %join

join:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %r = load i32, ptr addrspace(3) %p, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %r, ptr addrspace(1) %o, align 4
  %rb = load i32, ptr addrspace(3) %pb, align 4
  %t64 = add i32 %t, 64
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t64
  store i32 %rb, ptr addrspace(1) %o1, align 4
  ret void
}
"#;

/// [`THROUGH_INTEGER`] in the interpreter at 32 lanes: a pointer that comes back from an integer is
/// the one it was, where another pointer into threadgroup memory may be null and every one's value
/// lies above its offset (`memory::plan::ArenaLayout::null_below`).
#[test]
fn a_threadgroup_pointer_comes_back_from_an_integer_beside_a_null_one() {
    let kernel = format!(
        "{THROUGH_INTEGER}{}!2 = !{{!3, !4, !5, !6}}\n!3 = {}\n!4 = {}\n!5 = {}\n!6 = {}\n",
        TAIL.replace("NAME", "tg_through_integer"),
        region_md(0, 0, "int", "a"),
        region_md(1, 1, "int", "b"),
        OUT_MD.replace("IX", "2"),
        TID_MD.replace("IX", "3"),
    );
    let bc = assemble(&kernel);
    let lengths = [(SpecKey::TgLength(0), 256), (SpecKey::TgLength(1), 256)];
    let word = |t: u32| if t % 2 == 1 { t + 100 } else { t };
    let want: Vec<u32> = (0..64).map(|t| t + 100).chain((0..64).map(word)).collect();
    for stem in PROFILES {
        let what = format!("tg_through_integer on {stem}");
        let prof = queried(stem);
        let (plan, m) = typed_module(&bc, "tg_through_integer", &prof)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let runs = run_orders(&m, &resources_of(&plan, &lengths, want.len()))
            .unwrap_or_else(|trap| panic!("{what}: {trap}"));
        for got in runs {
            assert_eq!(got, want, "{what}");
        }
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
/// and runs without a trap, every word before the last 16 bytes keeps its value, and each of the
/// last four words is its own value or the 9 a store past the end wrote (the sink overlaps them;
/// `memory::arena`), which is what a load past the end reads. On a profile with room past the arena
/// (NVIDIA's 49152), the last four words keep their values too, and a load past the end reads the
/// sink, 0 or that 9.
#[test]
fn an_arena_at_the_limit_keeps_its_words_but_the_last_sink_wide_ones() {
    const WORDS: u32 = 8192;
    let body = AT_THE_LIMIT
        .replace("LAST4", &(WORDS - 4).to_string())
        .replace("WORDS", &WORDS.to_string());
    let kernel = one_region("tg_limit", "float", &body, "");
    let bc = assemble(&kernel);
    let length = [(SpecKey::TgLength(0), u64::from(4 * WORDS))];
    for (stem, room) in [("lavapipe", false), ("nvidia-rtx50-linux", true)] {
        let what = format!("tg_limit on {stem}");
        let prof = queried(stem);
        let a = compile(&bc, "tg_limit", &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let (plan, m) = typed_module(&bc, "tg_limit", &prof).expect("module");
        let got = run_checked(&m, &resources_of(&plan, &length, 132))
            .unwrap_or_else(|trap| panic!("{what}: {trap}"));
        let sunk = |x: u32| {
            x == 9
                || if room {
                    x == 0
                } else {
                    (WORDS - 4..WORDS).contains(&x)
                }
        };
        assert!(
            got[..64].iter().all(|x| sunk(*x)),
            "{what}: loads past the end: {:?}",
            &got[..64]
        );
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

/// The oracle's `typed` kernel as AIR: three kernel-local arrays, `float a[64]`, `float b[64]` and
/// `float m[4][16]`, typed `Workgroup` objects. 64 threads: thread `t` stores `1000000 + t` at
/// `a[t]`, `2000000 + t` at `b[t]` and `3000000 + t` at `m[t / 16][t % 16]`; after a barrier thread
/// 0 stores `5000001` at `a[I0]`, `5000002` at `m[I1][I2]` and `5000003` at `a[I3]`, each index `I`
/// the word `out[255]` (0, which the translation cannot know) plus a constant; after another,
/// thread 63 reads the three back into `out[192]` to `out[194]`, and every thread copies `a[t]`,
/// `b[t]` and `m[t / 16][t % 16]` to `out[t]`, `out[64 + t]` and `out[128 + t]`.
const LOCALS: &str = r#"@a = internal addrspace(3) global [64 x float] undef, align 4
@b = internal addrspace(3) global [64 x float] undef, align 4
@m = internal addrspace(3) global [4 x [16 x float]] undef, align 4

define void @tg_locals(ptr addrspace(1) %out, i32 %t) {
entry:
  %ti = zext i32 %t to i64
  %ft = uitofp i32 %t to float
  %va = fadd float %ft, 1.000000e+06
  %vb = fadd float %ft, 2.000000e+06
  %vm = fadd float %ft, 3.000000e+06
  %pa = getelementptr inbounds [64 x float], ptr addrspace(3) @a, i64 0, i64 %ti
  store float %va, ptr addrspace(3) %pa, align 4
  %pb = getelementptr inbounds [64 x float], ptr addrspace(3) @b, i64 0, i64 %ti
  store float %vb, ptr addrspace(3) %pb, align 4
  %r = lshr i32 %t, 4
  %c = and i32 %t, 15
  %ri = zext i32 %r to i64
  %ci = zext i32 %c to i64
  %pm = getelementptr inbounds [4 x [16 x float]], ptr addrspace(3) @m, i64 0, i64 %ri, i64 %ci
  store float %vm, ptr addrspace(3) %pm, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %zp = getelementptr inbounds i32, ptr addrspace(1) %out, i64 255
  %z = load i32, ptr addrspace(1) %zp, align 4
  %i0 = add i32 %z, I0
  %i1 = add i32 %z, I1
  %i2 = add i32 %z, I2
  %i3 = add i32 %z, I3
  %i0z = zext i32 %i0 to i64
  %i1z = zext i32 %i1 to i64
  %i2z = zext i32 %i2 to i64
  %i3z = zext i32 %i3 to i64
  %sa = getelementptr inbounds [64 x float], ptr addrspace(3) @a, i64 0, i64 %i0z
  %sm = getelementptr inbounds [4 x [16 x float]], ptr addrspace(3) @m, i64 0, i64 %i1z, i64 %i2z
  %sf = getelementptr inbounds [64 x float], ptr addrspace(3) @a, i64 0, i64 %i3z
  %first = icmp eq i32 %t, 0
  br i1 %first, label %st, label %stored
st:
  store float 5.000001e+06, ptr addrspace(3) %sa, align 4
  store float 5.000002e+06, ptr addrspace(3) %sm, align 4
  store float 5.000003e+06, ptr addrspace(3) %sf, align 4
  br label %stored
stored:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %last = icmp eq i32 %t, 63
  br i1 %last, label %ld, label %copy
ld:
  %la = load float, ptr addrspace(3) %sa, align 4
  %lm = load float, ptr addrspace(3) %sm, align 4
  %lf = load float, ptr addrspace(3) %sf, align 4
  %ba = bitcast float %la to i32
  %bm = bitcast float %lm to i32
  %bf = bitcast float %lf to i32
  %o192 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 192
  store i32 %ba, ptr addrspace(1) %o192, align 4
  %o193 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 193
  store i32 %bm, ptr addrspace(1) %o193, align 4
  %o194 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 194
  store i32 %bf, ptr addrspace(1) %o194, align 4
  br label %copy
copy:
  %xa = load float, ptr addrspace(3) %pa, align 4
  %xb = load float, ptr addrspace(3) %pb, align 4
  %xm = load float, ptr addrspace(3) %pm, align 4
  %ya = bitcast float %xa to i32
  %yb = bitcast float %xb to i32
  %ym = bitcast float %xm to i32
  %oa = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %ti
  store i32 %ya, ptr addrspace(1) %oa, align 4
  %t64 = add i64 %ti, 64
  %ob = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %t64
  store i32 %yb, ptr addrspace(1) %ob, align 4
  %t128 = add i64 %ti, 128
  %om = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %t128
  store i32 %ym, ptr addrspace(1) %om, align 4
  ret void
}
"#;

/// [`LOCALS`] at the indices `(I0, I1, I2, I3)`, as kernel `tg_locals`.
pub(super) fn locals_kernel(ix: [u32; 4]) -> String {
    let mut body = LOCALS.to_owned();
    for (k, i) in ix.iter().enumerate() {
        body = body.replace(&format!("I{k}\n"), &format!("{i}\n"));
    }
    format!(
        "{body}{}!2 = !{{!3, !4}}\n!3 = {}\n!4 = {}\n",
        TAIL.replace("NAME", "tg_locals"),
        OUT_MD.replace("IX", "0"),
        TID_MD.replace("IX", "1"),
    )
}

/// What [`LOCALS`] at `ix` reads back on the M3 where its stores stay inside one array, and what it
/// reads here where one passes an array's end: the arrays' own words, the marker `5000002` at `m`'s
/// flat leaf `16 ix[1] + ix[2]` where that lies inside `m` (Metal's flat memory: `m[0][19]` is
/// `m[1][3]`), and the three loads: the marker at `m` where its leaf is inside, and `None`, any
/// value, for a load past an array's end (the sink leaf's, which MSL leaves unspecified).
fn locals_words(ix: [u32; 4]) -> Vec<Option<u32>> {
    let f = |v: f32| v.to_bits();
    let mut w: Vec<u32> = (0..64).map(|t| f(1e6 + t as f32)).collect();
    w.extend((0..64).map(|t| f(2e6 + t as f32)));
    w.extend((0..64).map(|t| f(3e6 + t as f32)));
    let leaf = (16 * ix[1] + ix[2]) as usize;
    let inside = leaf < 64;
    if inside {
        w[128 + leaf] = f(5_000_002.0);
    }
    let mut w: Vec<Option<u32>> = w.into_iter().map(Some).collect();
    w.extend([None, inside.then(|| f(5_000_002.0)), None]);
    w.resize(256, Some(0));
    w
}

/// Whether `got` holds `want`'s words, `None` matching any word.
pub(super) fn holds(got: &[u32], want: &[Option<u32>]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| w.is_none_or(|w| w == *g))
}

/// Kernel-local threadgroup arrays indexed past their levels (the typed-object oracle, Apple M3
/// Max, macOS 27.0.1, build 26A434): each array is a flat typed object, its leaves and a sink leaf,
/// and runs in the interpreter at 32 lanes without a trap. Where the M3's stores stay inside one
/// array, the words are the M3's: a store past `m`'s inner level lands in its next row (`m[0][16]`
/// in `m[1][0]`, `m[0][19]` in `m[1][3]`, `m[1][20]` in `m[2][4]`), and its load reads the store
/// back; a store past `a`'s end, which the M3 drops too (`a` ends its 768 bytes), changes nothing.
/// A store past `m`'s end, which the M3 lands in `b[0]`, is dropped here, every word of `b` intact
/// ("Threadgroup memory" in docs/FORMS.md). A load past an array's end completes, its value
/// unspecified. Each array is one flat `Workgroup` array of its 64 leaves and the sink leaf, each
/// access one index under exactly one `UMin`, with no compare, select or division
/// ([`flat_accesses`]).
#[test]
fn kernel_local_arrays_keep_metals_flat_rows_and_drop_what_passes_their_ends() {
    for ix in [
        [64, 0, 16, 300],
        [70, 0, 19, 1000],
        [127, 1, 20, 4096],
        [128, 3, 16, 191],
    ] {
        let kernel = locals_kernel(ix);
        let bc = assemble(&kernel);
        for stem in PROFILES {
            let what = format!("tg_locals at {ix:?} on {stem}");
            let prof = queried(stem);
            let a = compile(&bc, "tg_locals", &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (plan, m) = typed_module(&bc, "tg_locals", &prof).expect("module");
            let local = &plan.families.access.local;
            assert_eq!(local.tg, None, "{what}: no arena");
            assert_eq!(local.typed.len(), 3, "{what}: three typed objects");
            let got = run_checked(&m, &resources_of(&plan, &[], 256))
                .unwrap_or_else(|trap| panic!("{what}: {trap}"));
            let want = locals_words(ix);
            assert!(holds(&got, &want), "{what}: got {got:?}, want {want:?}");
            let open = unbounded_chains(&a.module.words);
            assert!(open.is_empty(), "{what}: unbounded chains {open:?}");
            flat_accesses(&a.module.words).assert_flat(&[65, 65, 65], &what);
        }
    }
}

/// A padded two-level tile, `float tile[32][33]`, as AIR: 64 threads, thread `t` storing
/// `1000000 + t` at `tile[t / 32][t % 32]`; after a barrier thread 0 stores `5000001` at
/// `tile[0][38]` (past the inner level, in the object: Metal's flat memory makes it `tile[1][5]`)
/// and `5000002` at `tile[32][0]` (past the object), each index `out[255]` (0) plus a constant;
/// after another, thread 63 reads both back into `out[128]` and `out[129]`, and every thread
/// copies `tile[t / 32][t % 32]` to `out[t]`.
const TILE: &str = r#"@tile = internal addrspace(3) global [32 x [33 x float]] undef, align 4

define void @tg_tile(ptr addrspace(1) %out, i32 %t) {
entry:
  %ti = zext i32 %t to i64
  %ft = uitofp i32 %t to float
  %v = fadd float %ft, 1.000000e+06
  %r = lshr i32 %t, 5
  %c = and i32 %t, 31
  %ri = zext i32 %r to i64
  %ci = zext i32 %c to i64
  %p = getelementptr inbounds [32 x [33 x float]], ptr addrspace(3) @tile, i64 0, i64 %ri, i64 %ci
  store float %v, ptr addrspace(3) %p, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %zp = getelementptr inbounds i32, ptr addrspace(1) %out, i64 255
  %z = load i32, ptr addrspace(1) %zp, align 4
  %i0 = add i32 %z, 0
  %i1 = add i32 %z, 38
  %i2 = add i32 %z, 32
  %i3 = add i32 %z, 0
  %i0z = zext i32 %i0 to i64
  %i1z = zext i32 %i1 to i64
  %i2z = zext i32 %i2 to i64
  %i3z = zext i32 %i3 to i64
  %s0 = getelementptr inbounds [32 x [33 x float]], ptr addrspace(3) @tile, i64 0, i64 %i0z, i64 %i1z
  %s1 = getelementptr inbounds [32 x [33 x float]], ptr addrspace(3) @tile, i64 0, i64 %i2z, i64 %i3z
  %first = icmp eq i32 %t, 0
  br i1 %first, label %st, label %stored
st:
  store float 5.000001e+06, ptr addrspace(3) %s0, align 4
  store float 5.000002e+06, ptr addrspace(3) %s1, align 4
  br label %stored
stored:
  tail call void @air.wg.barrier(i32 2, i32 1)
  %last = icmp eq i32 %t, 63
  br i1 %last, label %ld, label %copy
ld:
  %l0 = load float, ptr addrspace(3) %s0, align 4
  %l1 = load float, ptr addrspace(3) %s1, align 4
  %b0 = bitcast float %l0 to i32
  %b1 = bitcast float %l1 to i32
  %o128 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 128
  store i32 %b0, ptr addrspace(1) %o128, align 4
  %o129 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 129
  store i32 %b1, ptr addrspace(1) %o129, align 4
  br label %copy
copy:
  %x = load float, ptr addrspace(3) %p, align 4
  %y = bitcast float %x to i32
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %ti
  store i32 %y, ptr addrspace(1) %o, align 4
  ret void
}
"#;

/// The typed accesses of a module into its `Workgroup` arrays of `float`s (the flat typed
/// objects of the kernels here), read from its words.
#[derive(Debug)]
struct FlatAccesses {
    /// Each such array's length, in id order.
    lens: Vec<u64>,
    /// Each access chain into one: its index count, and how many GLSL `UMin`s its last index
    /// passes through before a value that is not one (0 for a constant).
    chains: Vec<(usize, u32)>,
    /// A `UMin`'s input, once additions of a constant and conversions are stripped, is a shift
    /// or a multiply: the index recovered from the pointer's byte offset (`off >> log2(leaf)`),
    /// or a one-level index scaled, where the GEP's own operand is the index.
    scaled: bool,
    /// A compare of the value a chain's outermost `UMin` bounds with that `UMin`'s bound (the
    /// `index < leaves` a load's select would take).
    compared: bool,
    /// A `Select` takes a value loaded through such a chain.
    selected: bool,
    /// The module holds a division or remainder of any kind.
    divides: bool,
}

impl FlatAccesses {
    /// Each array is flat, its lengths `lens` (sorted), and each access one index under exactly
    /// one `UMin` (or a constant), the GEP's own operands (no shift, and a one-level index no
    /// multiply), with no compare, select or division.
    fn assert_flat(&self, lens: &[u64], what: &str) {
        let mut got = self.lens.clone();
        got.sort_unstable();
        assert_eq!(got, lens, "{what}: the flat arrays and their sink leaves");
        assert!(!self.chains.is_empty(), "{what}: chains into them");
        assert!(
            self.chains.iter().all(|(n, _)| *n == 1),
            "{what}: one index a chain: {:?}",
            self.chains
        );
        assert!(
            self.chains.iter().all(|(_, umins)| *umins <= 1),
            "{what}: one UMin an index: {:?}",
            self.chains
        );
        assert!(
            self.chains.iter().any(|(_, umins)| *umins == 1),
            "{what}: a bounded run-time index: {:?}",
            self.chains
        );
        assert!(!self.scaled, "{what}: an index shifted or multiplied");
        assert!(!self.compared, "{what}: a compare of an index");
        assert!(!self.selected, "{what}: a select of a loaded value");
        assert!(!self.divides, "{what}: a division or remainder");
    }
}

/// The [`FlatAccesses`] of `words`.
fn flat_accesses(words: &[u32]) -> FlatAccesses {
    let (mut floats, mut arrays, mut ptrs) = (BTreeSet::new(), BTreeMap::new(), BTreeMap::new());
    let (mut consts, mut glsl, mut umins) = (BTreeMap::new(), BTreeSet::new(), BTreeMap::new());
    let (mut vars, mut chains, mut divides) = (BTreeMap::new(), Vec::new(), false);
    let (mut loads, mut selects, mut compares) = (Vec::new(), Vec::new(), Vec::new());
    let mut defs: BTreeMap<u32, (u32, Vec<u32>)> = BTreeMap::new();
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
            op::EXT_INST if w.len() >= 7 && glsl.contains(&w[3]) && w[4] == op::GLSL_UMIN => {
                umins.insert(w[2], (w[5], w[6]));
            }
            op::TYPE_FLOAT if w.len() >= 3 && w[2] == 32 => {
                floats.insert(w[1]);
            }
            op::TYPE_ARRAY if w.len() >= 4 => {
                arrays.insert(w[1], (w[2], w[3]));
            }
            op::TYPE_POINTER if w.len() >= 4 => {
                ptrs.insert(w[1], (w[2], w[3]));
            }
            op::CONSTANT if w.len() >= 4 => {
                consts.insert(w[2], u64::from(w[3]));
            }
            op::VARIABLE if w.len() >= 5 && w[3] == op::WORKGROUP => {
                vars.insert(w[2], w[1]);
            }
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => {
                chains.push((w[2], w[3], w[4..].to_vec()));
            }
            op::LOAD if w.len() >= 4 => loads.push((w[2], w[3])),
            op::SELECT if w.len() >= 6 => selects.extend([w[4], w[5]]),
            c if op::COMPARES.contains(&c) && w.len() >= 5 => compares.push((w[3], w[4])),
            c if op::DIVISIONS.contains(&c) => divides = true,
            _ => {}
        }
        // The arithmetic an index is made of, each `type, result, operands`.
        if matches!(
            code,
            op::IADD
                | op::IMUL
                | op::SHIFT_RIGHT_LOGICAL
                | op::SHIFT_RIGHT_ARITHMETIC
                | op::SHIFT_LEFT_LOGICAL
                | op::U_CONVERT
                | op::S_CONVERT
                | op::BITCAST
        ) && w.len() >= 4
        {
            defs.insert(w[2], (code, w[3..].to_vec()));
        }
        i += n.max(1);
    }
    let is_const = |id: &u32| consts.contains_key(id);
    // The value an index is, past additions of a constant and conversions.
    let stripped = |mut id: u32| {
        for _ in 0..16 {
            match defs.get(&id).map(|(c, ops)| (*c, ops.as_slice())) {
                Some((op::IADD, [a, b])) if is_const(b) => id = *a,
                Some((op::IADD, [a, b])) if is_const(a) => id = *b,
                Some((op::U_CONVERT | op::S_CONVERT | op::BITCAST, [a])) => id = *a,
                _ => break,
            }
        }
        id
    };
    let mut lens = Vec::new();
    let mut of_floats = BTreeSet::new();
    for (var, ptr) in &vars {
        let Some(&(_, pointee)) = ptrs.get(ptr) else {
            continue;
        };
        if let Some(&(elem, len)) = arrays.get(&pointee) {
            if floats.contains(&elem) {
                lens.push(consts.get(&len).copied().unwrap_or(0));
                of_floats.insert(*var);
            }
        }
    }
    let depth = |mut id: u32| {
        let mut n = 0;
        while let Some(&(x, _)) = umins.get(&id) {
            (id, n) = (x, n + 1);
        }
        n
    };
    let into: Vec<_> = chains
        .iter()
        .filter(|(_, base, _)| of_floats.contains(base))
        .collect();
    let bounded: BTreeSet<(u32, u32)> = into
        .iter()
        .filter_map(|(_, _, ix)| ix.last().and_then(|i| umins.get(i)).copied())
        .collect();
    let ptr_ids: BTreeSet<u32> = into.iter().map(|(id, _, _)| *id).collect();
    let loaded: BTreeSet<u32> = loads
        .iter()
        .filter(|(_, p)| ptr_ids.contains(p))
        .map(|(v, _)| *v)
        .collect();
    FlatAccesses {
        lens,
        chains: into
            .iter()
            .map(|(_, _, ix)| (ix.len(), ix.last().map_or(0, |i| depth(*i))))
            .collect(),
        scaled: bounded.iter().any(|(x, _)| {
            defs.get(&stripped(*x)).is_some_and(|(c, _)| {
                matches!(
                    *c,
                    op::IMUL
                        | op::SHIFT_RIGHT_LOGICAL
                        | op::SHIFT_RIGHT_ARITHMETIC
                        | op::SHIFT_LEFT_LOGICAL
                )
            })
        }),
        compared: compares
            .iter()
            .any(|&(a, b)| bounded.contains(&(a, b)) || bounded.contains(&(b, a))),
        selected: selects.iter().any(|v| loaded.contains(v)),
        divides,
    }
}

/// A padded two-level tile ([`TILE`], `float tile[32][33]`) is one flat `Workgroup` array of its
/// 1,056 leaves and the sink leaf, `[1057 x float]`, on every profile: each access chain into it
/// takes one index under exactly one `UMin`, with no compare, select, division or remainder
/// ([`flat_accesses`]), and the interpreter run at 32 lanes holds Metal's flat rows inside the
/// tile (`tile[0][38]` is `tile[1][5]`, as the M3 Max's `m[0][19]` is `m[1][3]`) and drops a store
/// past it, every leaf intact; the load past it completes, its value unspecified.
#[test]
fn a_two_level_tile_is_one_flat_array_each_access_one_bounded_index() {
    let kernel = format!(
        "{TILE}{}!2 = !{{!3, !4}}\n!3 = {}\n!4 = {}\n",
        TAIL.replace("NAME", "tg_tile"),
        OUT_MD.replace("IX", "0"),
        TID_MD.replace("IX", "1"),
    );
    let bc = assemble(&kernel);
    let mut want: Vec<Option<u32>> = (0..64).map(|t| Some((1e6 + t as f32).to_bits())).collect();
    want[37] = Some(5_000_001f32.to_bits());
    want.resize(256, Some(0));
    want[128] = Some(5_000_001f32.to_bits());
    // The load past the tile: any value.
    want[129] = None;
    for stem in PROFILES {
        let what = format!("tg_tile on {stem}");
        let prof = queried(stem);
        let a = compile(&bc, "tg_tile", &prof).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, &prof).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        flat_accesses(&a.module.words).assert_flat(&[1057], &what);
        // `tile[t / 32][t % 32]`'s store and load, in the tile at any threadgroup size.
        let open = unbounded_chains(&a.module.words);
        assert!(open.len() <= 2, "{what}: unbounded chains {open:?}");
        let (plan, m) = typed_module(&bc, "tg_tile", &prof).expect("module");
        let got = run_checked(&m, &resources_of(&plan, &[], 256))
            .unwrap_or_else(|trap| panic!("{what}: {trap}"));
        assert!(holds(&got, &want), "{what}: got {got:?}, want {want:?}");
    }
}
