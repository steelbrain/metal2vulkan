//! The exchange of a quad's words between neighbouring lanes (`lower::access::quad`, the module
//! doc's exchange), over kernels written by hand ([`kernel`]): thread `g` of rows of `w` `float`s,
//! `d` threads a row, writes `in[g]`'s four `float`s at element `row * w + 4 (g % d)` of `out` where
//! the row holds all four (the passing shape), and each failing shape adds one structure the
//! exchange's precondition keeps the word stores for.
//!
//! - On every committed profile that binds its kernel buffers and runs ballots and shuffles in its
//!   compute stage, the passing shape's module holds the exchange: one ballot and two shuffles, and
//!   a second 16-byte store beside the aligned one. Each failing shape's holds no subgroup
//!   instruction; neither does the passing shape's on the same profile without the shuffle or the
//!   ballot class in its compute stage, nor at its device addresses. Every module passes
//!   `spirv-val` (L3).
//! - The exchange's artifact requires the ballot and shuffle capabilities, and those classes in the
//!   compute stage, so a profile without them refuses it. The harness's `row_tail` kernel holds one
//!   exchange on every exchanging profile and none elsewhere.
//! - On the interpreter at 32 lanes, over 64 threads (two subgroups, so lane 31's neighbour is
//!   outside its subgroup, and a row's last thread, which holds fewer than four, takes the other
//!   way), with `out` bound at offsets 0, 4, 8 and 12 and rows whose starts take every residue of
//!   16, every word of `out` is the kernel's in the exchange's module and in the word stores'.
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

use std::collections::BTreeMap;
use std::path::Path;

use super::engine_access::{check_l3, kslot};
use super::engine_store_quad::stores;
use super::engine_word_phases::{bound_identity_profiles, bounds_word, slot_word, ZERO_UNMAPPED};
use crate::device::profile::DeviceProfile;
use crate::device::requirements::{SpirvCapability, SubgroupOp, VkProperty};
use crate::device::subgroup::OpBits;
use crate::device::Device;
use crate::lower::dispatch::region_bytes;
use crate::lower::select::Plan;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, Stage};
use crate::pipeline::testing::{compile, description, typed_module, AssembleError};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::ir::{Inst, TypedModule};
use crate::spv::Capability;

/// Whether profile `p` runs the exchange's subgroup classes in its compute stage.
pub(super) fn exchanges(p: &DeviceProfile) -> bool {
    let k = p.subgroups().kernel;
    k.supported && k.ops.contains(OpBits::BALLOT.union(OpBits::SHUFFLE))
}

/// One kernel shape: what it adds to the passing shape.
#[derive(Clone, Copy, Debug, Default)]
struct Shape {
    /// `out`'s parameter attributes beyond `noundef`.
    out: &'static str,
    /// Instructions at the end of the entry block, before its branch (the pointers `%p0` to `%p3`
    /// of the four words, `%q` of `aux[g]` and `%ip` of `in[g]` are defined there).
    before: &'static str,
    /// Instructions after the four stores, in their block (the four values `%v0` to `%v3` are
    /// defined before them).
    after: &'static str,
    /// Instructions of the exit block, before its return.
    exit: &'static str,
    /// The four stores' block loops back to itself, `d` times.
    looped: bool,
    /// Declarations the instructions call.
    decls: &'static str,
}

const UNALIASED: &str = r#""air-buffer-no-alias""#;

/// The passing shape.
const PASS: Shape = Shape {
    out: UNALIASED,
    before: "",
    after: "",
    exit: "",
    looped: false,
    decls: "",
};

const FENCE: &str = "declare void @air.atomic.fence(i32, i32, i32)\n";

/// The failing shapes, by name: the six the census describes, then the rest of the precondition.
const FAILING: [(&str, Shape); 11] = [
    (
        "the store in a loop",
        Shape {
            looped: true,
            ..PASS
        },
    ),
    (
        "another store of the invocation to a word of the four",
        Shape {
            before: "  store float 0.0, ptr addrspace(1) %p3, align 4\n",
            ..PASS
        },
    ),
    (
        "a load of the slot after the store",
        Shape {
            after: "  %r = load float, ptr addrspace(1) %p1, align 4
  store float %r, ptr addrspace(1) %q, align 4\n",
            ..PASS
        },
    ),
    (
        "the slot read before the store",
        Shape {
            before: "  %r = load float, ptr addrspace(1) %p2, align 4
  store float %r, ptr addrspace(1) %q, align 4\n",
            ..PASS
        },
    ),
    (
        "a second quad of the slot on the same way",
        Shape {
            after: "  %i4 = add i32 %i0, 4
  %i5 = add i32 %i0, 5
  %i6 = add i32 %i0, 6
  %i7 = add i32 %i0, 7
  %x4 = zext i32 %i4 to i64
  %x5 = zext i32 %i5 to i64
  %x6 = zext i32 %i6 to i64
  %x7 = zext i32 %i7 to i64
  %p4 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %x4
  %p5 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %x5
  %p6 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %x6
  %p7 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %x7
  store float %v0, ptr addrspace(1) %p4, align 4
  store float %v1, ptr addrspace(1) %p5, align 4
  store float %v2, ptr addrspace(1) %p6, align 4
  store float %v3, ptr addrspace(1) %p7, align 4\n",
            ..PASS
        },
    ),
    (
        "an atomic of the slot",
        Shape {
            after: "  %old = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %p0, i32 1, i32 0, i32 2, i1 true)\n",
            decls: "declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)\n",
            ..PASS
        },
    ),
    (
        "a copy into the slot",
        Shape {
            after: "  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %p0, ptr addrspace(1) align 16 %ip, i64 16, i1 false)\n",
            decls: "declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)\n",
            ..PASS
        },
    ),
    (
        "a slot another argument may alias",
        Shape { out: "", ..PASS },
    ),
    (
        "a slot a pointer of another root may reach",
        Shape {
            before: "  %oa = ptrtoint ptr addrspace(1) %out to i64
  %q8 = getelementptr inbounds i64, ptr addrspace(1) %aux, i64 %gx
  store i64 %oa, ptr addrspace(1) %q8, align 8\n",
            exit: "  %back = load ptr addrspace(1), ptr addrspace(1) %ip, align 8
  store float 1.0, ptr addrspace(1) %back, align 4\n",
            ..PASS
        },
    ),
    (
        "a fence before the store",
        Shape {
            before: "  call void @air.atomic.fence(i32 1, i32 5, i32 2)\n",
            decls: FENCE,
            ..PASS
        },
    ),
    (
        "a fence after the store",
        Shape {
            exit: "  call void @air.atomic.fence(i32 1, i32 5, i32 2)\n",
            decls: FENCE,
            ..PASS
        },
    ),
];

/// The kernel `name` of shape `s`, written by hand: `in` a `float4` buffer, `out` and `aux`
/// `float` buffers, `a` the row length `w` and the threads a row `d`, `g` the thread's position in
/// the grid.
fn kernel(name: &str, s: Shape) -> String {
    let Shape {
        out,
        before,
        after,
        exit,
        looped,
        decls,
    } = s;
    let (head, tail) = match looped {
        true => (
            "  %k = phi i32 [ 0, %body ], [ %k1, %quad ]\n",
            "  %k1 = add i32 %k, 1
  %more = icmp ult i32 %k1, %d
  br i1 %more, label %quad, label %done\n",
        ),
        false => ("", "  br label %done\n"),
    };
    format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @{name}(ptr addrspace(1) noundef "air-buffer-no-alias" %in, ptr addrspace(1) noundef {out} %out, ptr addrspace(2) noundef "air-buffer-no-alias" %a, ptr addrspace(1) noundef "air-buffer-no-alias" %aux, i32 noundef %g) {{
entry:
  %dp = getelementptr inbounds i32, ptr addrspace(2) %a, i64 1
  %d = load i32, ptr addrspace(2) %dp, align 4
  %w = load i32, ptr addrspace(2) %a, align 4
  %cr = urem i32 %g, %d
  %col = shl i32 %cr, 2
  %row = udiv i32 %g, %d
  %rw = mul i32 %row, %w
  %i0 = add i32 %rw, %col
  %i1 = add i32 %i0, 1
  %i2 = add i32 %i0, 2
  %i3 = add i32 %i0, 3
  %x0 = zext i32 %i0 to i64
  %x1 = zext i32 %i1 to i64
  %x2 = zext i32 %i2 to i64
  %x3 = zext i32 %i3 to i64
  %p0 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %x0
  %p1 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %x1
  %p2 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %x2
  %p3 = getelementptr inbounds float, ptr addrspace(1) %out, i64 %x3
  %gx = zext i32 %g to i64
  %q = getelementptr inbounds float, ptr addrspace(1) %aux, i64 %gx
  %ip = getelementptr inbounds <4 x float>, ptr addrspace(1) %in, i64 %gx
  %c3 = or i32 %col, 3
  %fits = icmp ult i32 %c3, %w
{before}  br i1 %fits, label %body, label %done

body:
  %v = load <4 x float>, ptr addrspace(1) %ip, align 16
  %v0 = extractelement <4 x float> %v, i64 0
  %v1 = extractelement <4 x float> %v, i64 1
  %v2 = extractelement <4 x float> %v, i64 2
  %v3 = extractelement <4 x float> %v, i64 3
  br label %quad

quad:
{head}  store float %v0, ptr addrspace(1) %p0, align 4
  store float %v1, ptr addrspace(1) %p1, align 4
  store float %v2, ptr addrspace(1) %p2, align 4
  store float %v3, ptr addrspace(1) %p3, align 4
{after}{tail}
done:
{exit}  ret void
}}

{decls}
!air.kernel = !{{!0}}
!air.version = !{{!20}}
!air.language_version = !{{!21}}
!0 = !{{ptr @{name}, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, !7, !8}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"in"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}}
!5 = !{{i32 2, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !6, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"args", !"air.arg_name", !"a"}}
!6 = !{{i32 0, i32 4, i32 0, !"uint", !"w", i32 4, i32 4, i32 0, !"uint", !"d"}}
!7 = !{{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"aux"}}
!8 = !{{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}}
!20 = !{{i32 2, i32 8, i32 0}}
!21 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// Kernel `name` of shape `s`, assembled; `None` (the test skips) without `llvm-as`.
fn assembled(name: &str, s: Shape) -> Option<Vec<u8>> {
    match metal2vulkan_devtools::llvm_assemble_text(&kernel(name, s)) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

/// The subgroup instructions of `m`.
fn group_insts(m: &TypedModule) -> usize {
    (m.blocks().iter().flat_map(|b| &b.insts))
        .filter(|n| matches!(n.inst, Inst::Group { .. }))
        .count()
}

/// The committed profiles that bind their kernel buffers and run the exchange's subgroup classes
/// in their compute stage, by stem.
fn exchange_profiles() -> Vec<(String, DeviceProfile)> {
    let profiles: Vec<_> = bound_identity_profiles()
        .into_iter()
        .filter(|(_, p)| p.binds_kernel_buffers() && exchanges(p))
        .collect();
    assert!(!profiles.is_empty(), "a profile binds its kernel buffers");
    profiles
}

/// Profile `stem`'s, bound, with the subgroup classes `bits` removed from its compute stage
/// (`subgroupSupportedOperations`).
fn without(stem: &str, bits: OpBits) -> DeviceProfile {
    let mut desc = description(stem).expect("description");
    let ops = desc.subgroup.supported_operations.as_raw() & !bits.0;
    desc.subgroup.supported_operations = crate::vk::SubgroupFeatureFlags::from_raw(ops);
    let device = Device::from_queries(desc).expect("the profile");
    device.profile().clone()
}

/// Every committed profile that binds its kernel buffers and runs ballots and shuffles in its
/// compute stage exchanges the passing shape's words: the module holds one ballot and two
/// shuffles, and a second 16-byte store beside the aligned arm's, and passes `spirv-val`.
#[test]
fn a_quad_the_ir_proves_safe_exchanges_its_words() {
    let Some(bc) = assembled("qx_pass", PASS) else {
        return;
    };
    for (stem, p) in exchange_profiles() {
        let what = format!("{stem} qx_pass");
        check_l3(&bc, "qx_pass", &p, &what);
        let (_, m) = typed_module(&bc, "qx_pass", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(
            group_insts(&m),
            3,
            "{what}: the ballot and the two shuffles"
        );
        assert_eq!(stores(&m), (2, 4), "{what}: (vector, word) stores");
    }
}

/// Each failing shape keeps the four word stores beside the aligned arm's 16-byte store: its module
/// holds no subgroup instruction, and passes `spirv-val`.
#[test]
fn a_quad_the_ir_does_not_prove_safe_keeps_its_word_stores() {
    let profiles = exchange_profiles();
    for (n, (shape, s)) in FAILING.iter().enumerate() {
        let name = format!("qx_fail{n}");
        let Some(bc) = assembled(&name, *s) else {
            return;
        };
        for (stem, p) in &profiles {
            let what = format!("{stem} {shape}");
            check_l3(&bc, &name, p, &what);
            let (_, m) = typed_module(&bc, &name, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(group_insts(&m), 0, "{what}: no exchange");
            assert!(stores(&m).1 >= 4, "{what}: the word stores stay");
        }
    }
}

/// The device's query alone decides the exchange: on each exchanging profile without the shuffle or
/// the ballot class in its compute stage, the passing shape keeps its word stores.
#[test]
fn a_device_without_ballots_or_shuffles_keeps_the_word_stores() {
    let Some(bc) = assembled("qx_pass", PASS) else {
        return;
    };
    for (stem, _) in exchange_profiles() {
        for (class, bits) in [("SHUFFLE", OpBits::SHUFFLE), ("BALLOT", OpBits::BALLOT)] {
            let p = without(&stem, bits);
            let what = format!("{stem} without {class}");
            check_l3(&bc, "qx_pass", &p, &what);
            let (_, m) = typed_module(&bc, "qx_pass", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(group_insts(&m), 0, "{what}: no exchange");
            assert_eq!(stores(&m), (1, 4), "{what}: (vector, word) stores");
        }
    }
}

/// The exchange's artifact asks the device for what it runs (`spirv::requirements`): its SPIR-V
/// capabilities hold `GroupNonUniform`, `GroupNonUniformBallot` and `GroupNonUniformShuffle`, and
/// its properties the compute stage among the subgroup stages and the basic, ballot and shuffle
/// classes among the subgroup operations. So its own profile accepts it, and the same profile
/// without the shuffle or the ballot class refuses it (`DeviceProfile::check`): a device without
/// them is never given it.
#[test]
fn the_exchange_requires_ballots_and_shuffles_in_the_compute_stage() {
    let Some(bc) = assembled("qx_pass", PASS) else {
        return;
    };
    for (stem, p) in exchange_profiles() {
        let what = format!("{stem} qx_pass");
        let a = compile(&bc, "qx_pass", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        let r = &a.requirements;
        for c in [
            Capability::GroupNonUniform,
            Capability::GroupNonUniformBallot,
            Capability::GroupNonUniformShuffle,
        ] {
            assert!(
                r.spirv_capabilities.contains(&SpirvCapability::of(c)),
                "{what}: {c:?}"
            );
        }
        for v in [
            VkProperty::SubgroupStage(Stage::Kernel),
            VkProperty::SubgroupOperation(SubgroupOp::Basic),
            VkProperty::SubgroupOperation(SubgroupOp::Ballot),
            VkProperty::SubgroupOperation(SubgroupOp::Shuffle),
        ] {
            assert!(r.properties.contains(&v), "{what}: {v:?}");
        }
        if let Err(e) = p.check(r) {
            panic!("{what}: its own profile refuses it: {e:?}");
        }
        for (class, bits) in [("SHUFFLE", OpBits::SHUFFLE), ("BALLOT", OpBits::BALLOT)] {
            assert!(
                without(&stem, bits).check(r).is_err(),
                "{what}: the profile without {class} accepts it"
            );
        }
    }
}

/// The harness's `row_tail` kernel (`fixtures/public/harness/workloads.ll`, our own), the kernel
/// the cost job's `row_tail` rows run: on every exchanging profile its module holds one exchange
/// (a ballot and two shuffles), and on every other bound profile none. Each profile's answer is
/// printed (`QXT <stem> binds <bool> exchanges <bool> group <n>`).
#[test]
fn the_harness_row_tail_kernel_exchanges_on_every_exchanging_profile() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/fixtures/public/harness/workloads.ll");
    let bc = match metal2vulkan_devtools::llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(e) => panic!("workloads.ll: {e:?}"),
    };
    let exchanging: Vec<String> = exchange_profiles().into_iter().map(|(s, _)| s).collect();
    for (stem, p) in bound_identity_profiles() {
        let what = format!("{stem} row_tail");
        let (_, m) = typed_module(&bc, "row_tail", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        let n = group_insts(&m);
        let binds = p.binds_kernel_buffers();
        eprintln!(
            "QXT {stem} binds {binds} exchanges {} group {n}",
            exchanges(&p)
        );
        let want = if exchanging.contains(&stem) { 3 } else { 0 };
        assert_eq!(n, want, "{what}: subgroup instructions");
    }
}

/// Threads of an interpreter run: one threadgroup, two subgroups of 32.
const THREADS: u32 = 64;
/// What `out` holds before a run, each word, and the bytes before its bind offset.
const SENTINEL: u32 = 0xEEEE_EEEE;
/// The buffers' device addresses: `in`, `out`, the arguments and `aux`, each a multiple of 16.
const ADDRESSES: [u64; 4] = [0x1_0000_0000, 0x2_0000_1000, 0x3_0000_2000, 0x4_0000_3000];

/// `in[g]`: four distinct `float`s per thread.
fn input(g: u32) -> [f32; 4] {
    let g = g as f32;
    [
        10.0 * g + 1.0,
        10.0 * g + 2.0,
        10.0 * g + 3.0,
        10.0 * g + 4.0,
    ]
}

/// The words of `out` after the passing shape over [`THREADS`] threads, rows of `w` and `d`
/// threads a row, from [`SENTINEL`]: the kernel's own stores.
fn reference(w: u32, d: u32) -> Vec<u32> {
    let rows = THREADS.div_ceil(d);
    let mut out = vec![SENTINEL; (rows * w) as usize];
    for g in 0..THREADS {
        let (row, col) = (g / d, (g % d) << 2);
        if (col | 3) >= w {
            continue;
        }
        let i = (row * w + col) as usize;
        for (l, x) in input(g).iter().enumerate() {
            out[i + l] = x.to_bits();
        }
    }
    out
}

/// Module `m` (planned as `plan`) run once on the interpreter at 32 lanes over [`THREADS`] threads
/// with rows of `w` and `d` threads a row, `out` bound at offset `bind` of its buffer: `out`'s
/// words from its bind offset. Each buffer is its slot's descriptor range from its first byte and
/// the memory at its device address ([`ADDRESSES`]).
fn run_out(
    plan: &Plan,
    m: &TypedModule,
    (w, d): (u32, u32),
    bind: u32,
) -> Result<Vec<u32>, String> {
    let words = (THREADS.div_ceil(d) * w) as usize;
    let args: Vec<u8> = [w, d, 0, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let input: Vec<u8> = (0..THREADS)
        .flat_map(input)
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut out: Vec<u8> = vec![0xEE; bind as usize];
    out.extend((0..words).flat_map(|_| SENTINEL.to_le_bytes()));
    while !out.len().is_multiple_of(16) {
        out.push(0xEE);
    }
    let aux = vec![0u8; 4 * THREADS as usize];
    let binds = [0u32, bind, 0, 0];
    let contents = [input, out, args, aux];
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    let region = region_bytes([0; 3], [THREADS, 1, 1], [THREADS, 1, 1]).expect("packs");
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            return Err(format!("{f:?} spilled"));
        };
        let o = offset as usize;
        let slot = |s: u32| s as usize;
        match f.field {
            PushField::SlotBindOffset(s) => {
                push[o..o + 4].copy_from_slice(&binds[slot(s.index)].to_le_bytes());
            }
            PushField::SlotGuestBase(s) => {
                let at = ADDRESSES[slot(s.index)] + u64::from(binds[slot(s.index)]);
                push[o..o + 8].copy_from_slice(&slot_word(at).to_le_bytes());
            }
            PushField::SlotBounds(s) => {
                let bounds =
                    bounds_word(contents[slot(s.index)].len(), binds[slot(s.index)].into());
                push[o..o + 8].copy_from_slice(&bounds);
            }
            PushField::ZeroAddress => push[o..o + 8].copy_from_slice(&ZERO_UNMAPPED.to_le_bytes()),
            PushField::DispatchRegion => push[o..o + 32].copy_from_slice(&region),
            _ => return Err(format!("unexpected push field {f:?}")),
        }
    }
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([THREADS, 1, 1]));
    let res = Resources {
        buffers: (0..4u32)
            .zip(contents)
            .map(|(i, bytes)| Buffer {
                slot: Some(kslot(i)),
                address: Some(ADDRESSES[i as usize]),
                bytes,
            })
            .collect(),
        push,
        spec,
    };
    let got = run(m, &Config::default(), res).map_err(|e| format!("{e:?}"))?;
    let at = bind as usize;
    Ok(got.buffers[1][at..at + 4 * words]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect())
}

/// The rows of the interpreter runs, `(w, d)`: one row of 64 threads whose last holds three
/// `float`s (so lanes 0 to 62 store four, lane 31's neighbour is lane 0 of the next subgroup, and
/// lane 62's takes the other way); rows of 61 `float`s, 16 threads a row, which start 4 bytes later
/// modulo 16 each row; and rows of 64, every one at a multiple of 16 from the bind offset.
const ROWS: [(u32, u32); 3] = [(255, 64), (61, 16), (64, 16)];

/// On the interpreter at 32 lanes, every word of `out` is the passing shape's in the exchange's
/// module and in the word stores' (the same profile without the shuffle class), at every bind
/// offset and row: lanes whose neighbour is outside their subgroup or takes the other way keep
/// their word stores, and no shuffle reads an invocation that does not execute it (the interpreter
/// traps one).
#[test]
fn the_exchange_stores_every_word_the_word_stores_do() {
    let Some(bc) = assembled("qx_pass", PASS) else {
        return;
    };
    for (stem, p) in exchange_profiles() {
        let words = without(&stem, OpBits::SHUFFLE);
        let (xplan, xm) =
            typed_module(&bc, "qx_pass", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (wplan, wm) =
            typed_module(&bc, "qx_pass", &words).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(group_insts(&xm), 3, "{stem}: the exchange's module");
        assert_eq!(group_insts(&wm), 0, "{stem}: the word stores' module");
        for (w, d) in ROWS {
            for bind in [0u32, 4, 8, 12] {
                let what = format!("{stem} w={w} d={d} bind={bind}");
                let x = run_out(&xplan, &xm, (w, d), bind)
                    .unwrap_or_else(|e| panic!("{what} exchange: {e}"));
                let s = run_out(&wplan, &wm, (w, d), bind)
                    .unwrap_or_else(|e| panic!("{what} word stores: {e}"));
                assert_eq!(x, s, "{what}: the exchange's words are the word stores'");
                assert_eq!(x, reference(w, d), "{what}: the kernel's words");
            }
        }
    }
}
