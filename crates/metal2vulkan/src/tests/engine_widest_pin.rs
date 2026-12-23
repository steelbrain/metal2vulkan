//! The widest-pin rule (`lower::simd::widest_pin`) on the owned fixture `engine/wps_shuffles`: ten
//! shuffle-only kernels, `wps_<float|uint>_k<K>_s<S>`, each K live accumulators over S steps whose
//! only cross-lane operations are `simd_shuffle_xor`s in uniform flow.
//!
//! On a profile whose kernel stage pins a size between a `minSubgroupSize` below 32 and a
//! `maxSubgroupSize` of 32 (the committed Intel profiles), the four large kernels of each form take
//! the `Emulated` tier (`simd.emulated.widest-pin`) and pin nothing, and `k8_s48`, under the
//! rule's bounds, pins 32 lanes with full subgroups. On a profile whose smallest size is 32 (RADV,
//! NVIDIA) every kernel pins 32 lanes with full subgroups. Where the kernel stage has no 32-lane
//! subgroup (lavapipe, swiftshader) or pins no size (moltenvk-m3) the rule does not apply and no
//! kernel pins. Small kernels of 8x8 matrix products ([`product_kernels`]) are the rule's second
//! part, whose tier follows from what else the kernel holds. The pick follows the device facts
//! alone; the rule's measured reason (the pinned form of the large kernels is slower to create and
//! to run on Intel GPUs, and the emulated one is no faster elsewhere) is the device test's
//! (`metal2vulkan-validation`'s `widest_pin` under `--cfg m2v_gpu`).

use crate::budget::Budget;
use crate::device::Device;
use crate::library::Library;
use crate::lower::simd::WIDEST_PIN;
use crate::pipeline::testing::{
    description, engine_dir, llvm_assemble, llvm_assemble_text, AssembleError,
};
use crate::pipeline::{FunctionDescriptor, LoweringInputs};

/// The kernels over the rule's bounds, then the one under them.
const LARGE: [&str; 4] = ["k32_s64", "k48_s16", "k40_s32", "k24_s32"];
const SMALL: &str = "k8_s48";

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("wps_shuffles.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected wps_shuffles.ll: {why}"),
    }
}

/// How a profile's kernel stage meets the rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// It pins sizes from below 32 up to 32: the rule applies.
    Widest,
    /// Its smallest size is 32: every kernel pins 32 lanes.
    Pins,
    /// It has no 32-lane subgroup or pins no size: no kernel pins.
    Neither,
}

/// Committed profiles of each kind.
const PROFILES: [(&str, Stage); 10] = [
    ("intel-irisxe-rplp-anv", Stage::Widest),
    ("intel-irisxe-anv", Stage::Widest),
    ("intel-uhd770-rpls-anv", Stage::Widest),
    ("intel-arl-anv", Stage::Widest),
    ("amd-780m-radv", Stage::Pins),
    ("nvidia-rtx50-linux", Stage::Pins),
    ("nvidia-pascal-linux", Stage::Pins),
    ("lavapipe", Stage::Neither),
    ("runtime-floor", Stage::Neither),
    ("moltenvk-m3", Stage::Neither),
];

/// On each profile, each kernel's tier is the one the rule picks (the module docs).
#[test]
fn the_widest_pin_rule_picks_each_shuffle_kernel_s_tier_per_profile() {
    let Some(bc) = fixture() else { return };
    let library = Library::from_air(&bc).expect("library");
    for (stem, stage) in PROFILES {
        let dev = Device::from_queries(description(stem).expect("committed description"))
            .expect("device");
        for form in ["float", "uint"] {
            for size in LARGE.into_iter().chain([SMALL]) {
                let name = format!("wps_{form}_{size}");
                let what = format!("{stem} {name}");
                let compiled = dev
                    .compile_function(
                        &FunctionDescriptor::new(library.function(&name).expect("entry")),
                        &LoweringInputs::default(),
                        &Budget::standard(),
                    )
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let emulated = stage == Stage::Widest && size != SMALL;
                assert_eq!(
                    compiled.strategies().entries.contains_key(WIDEST_PIN),
                    emulated,
                    "{what}: the widest pin's emulated tier"
                );
                match stage {
                    Stage::Widest | Stage::Pins if !emulated => {
                        assert_eq!(compiled.required_subgroup_size(), Some(32), "{what}");
                        assert!(compiled.requires_full_subgroups(), "{what}");
                    }
                    _ => assert_eq!(compiled.required_subgroup_size(), None, "{what}"),
                }
            }
        }
    }
}

/// The partial-threadgroups variant (`LoweringInputs::partial_threadgroups`, which a ragged grid's
/// dispatch runs) of each kernel the rule sends to the `Emulated` tier is made in that tier on each
/// Intel profile: its census holds the rule's entry and it pins no size.
#[test]
fn the_widest_pin_s_emulated_kernels_take_the_partial_threadgroups_variant() {
    let Some(bc) = fixture() else { return };
    let library = Library::from_air(&bc).expect("library");
    let mut inputs = LoweringInputs::new();
    inputs.partial_threadgroups = true;
    for stem in [
        "intel-irisxe-rplp-anv",
        "intel-irisxe-anv",
        "intel-uhd770-rpls-anv",
        "intel-arl-anv",
    ] {
        let dev = Device::from_queries(description(stem).expect("committed description"))
            .expect("device");
        for form in ["float", "uint"] {
            for size in LARGE {
                let name = format!("wps_{form}_{size}");
                let what = format!("{stem} {name}");
                let compiled = dev
                    .compile_function(
                        &FunctionDescriptor::new(library.function(&name).expect("entry")),
                        &inputs,
                        &Budget::standard(),
                    )
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    compiled.strategies().entries.contains_key(WIDEST_PIN),
                    "{what}: the widest pin's emulated tier"
                );
                assert_eq!(compiled.required_subgroup_size(), None, "{what}");
            }
        }
    }
}

/// A kernel of one product of two 8x8 `<ty>` matrices of buffer 0, stored to buffer 1, `%c` a
/// `constant uint` of buffer 2 and `%t` the thread's index in its threadgroup: `before` are
/// the lines ahead of the product, `after` those that follow its store, and `memory` the address
/// space its factors are read from (`%from`).
fn product_kernel(name: &str, ty: &str, memory: u32, before: &str, after: &str) -> String {
    let s = if ty == "half" { "f16" } else { "f32" };
    let layout = "<2 x i64> splat (i64 8), <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer";
    let m = format!("<64 x {ty}>");
    let from = if memory == 1 {
        "  %from = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 0\n"
    } else {
        "  %from = getelementptr inbounds [128 x float], ptr addrspace(3) @tg, i64 0, i64 0\n"
    };
    format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
         target triple = \"air64_v28-apple-macosx26.0.0\"\n\
         @tg = internal addrspace(3) global [128 x float] undef, align 4\n\
         define void @{name}(ptr addrspace(1) noundef %b0, ptr addrspace(1) noundef %b1, ptr addrspace(2) noundef %c, i32 noundef %t) {{\nentry:\n\
         {before}{from}\
         \x20 %to = getelementptr inbounds {ty}, ptr addrspace(1) %b1, i64 64\n\
         \x20 %b = getelementptr inbounds {ty}, ptr addrspace({memory}) %from, i64 64\n\
         \x20 %x = tail call fast {m} @air.simdgroup_matrix_8x8_load.v64{s}.p{memory}{s}(ptr addrspace({memory}) %from, {layout}) #0\n\
         \x20 %y = tail call fast {m} @air.simdgroup_matrix_8x8_load.v64{s}.p{memory}{s}(ptr addrspace({memory}) %b, {layout}) #0\n\
         \x20 %r = tail call fast {m} @air.simdgroup_matrix_8x8_multiply_accumulate.v64{s}.v64{s}.v64{s}.v64{s}({m} %x, {m} %y, {m} %x) #0\n\
         \x20 tail call void @air.simdgroup_matrix_8x8_store.v64{s}.p1{s}({m} %r, ptr addrspace(1) %to, {layout}) #0\n\
         {after}  ret void\n}}\n\
         declare {m} @air.simdgroup_matrix_8x8_load.v64{s}.p{memory}{s}(ptr addrspace({memory}), <2 x i64>, <2 x i64>, <2 x i64>) #0\n\
         declare {m} @air.simdgroup_matrix_8x8_multiply_accumulate.v64{s}.v64{s}.v64{s}.v64{s}({m}, {m}, {m}) #0\n\
         declare void @air.simdgroup_matrix_8x8_store.v64{s}.p1{s}({m}, ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) #0\n\
         declare float @air.simd_sum.f32(float) #0\n\
         declare <2 x float> @llvm.agx2.f32matmad4x4.v2f32(<2 x float>, <2 x float>, <2 x float>) #0\n\
         declare float @air.simd_shuffle_xor.f32(float, i16) #0\n\
         declare void @air.wg.barrier(i32, i32) #0\n\
         declare void @air.simdgroup.barrier(i32, i32) #0\n\
         attributes #0 = {{ convergent nounwind willreturn }}\n\
         !air.kernel = !{{!0}}\n!air.version = !{{!6}}\n!air.language_version = !{{!7}}\n\
         !0 = !{{ptr @{name}, !1, !2}}\n!1 = !{{}}\n!2 = !{{!3, !4, !8, !5}}\n\
         !3 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"a\"}}\n\
         !4 = !{{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"o\"}}\n\
         !5 = !{{i32 3, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}}\n\
         !8 = !{{i32 2, !\"air.buffer\", !\"air.location_index\", i32 2, i32 1, !\"air.read\", !\"air.address_space\", i32 2, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"c\"}}\n\
         !6 = !{{i32 2, i32 8, i32 0}}\n!7 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n"
    )
}

/// The kernels of [`product_kernel`], each with its element type, its factors' address space, the
/// lines before and after its product, and whether the rule emulates it.
fn product_kernels() -> [(
    &'static str,
    &'static str,
    u32,
    &'static str,
    &'static str,
    bool,
); 13] {
    const SUM: &str = "  %f = uitofp i32 %t to float\n  %s = tail call float @air.simd_sum.f32(float %f) #0\n  store float %s, ptr addrspace(1) %b1, align 4\n";
    const XOR: &str = "  %f = uitofp i32 %t to float\n  %s = tail call float @air.simd_shuffle_xor.f32(float %f, i16 1) #0\n  store float %s, ptr addrspace(1) %b1, align 4\n";
    const LANE_BRANCH: &str = "  %g = lshr i32 %t, 5\n  %first = icmp eq i32 %g, 0\n  br i1 %first, label %work, label %done\nwork:\n";
    const FILL: &str = "  %w = and i32 %t, 127\n  %z = zext i32 %w to i64\n  %p = getelementptr inbounds [128 x float], ptr addrspace(3) @tg, i64 0, i64 %z\n  store float 1.0, ptr addrspace(3) %p, align 4\n  tail call void @air.wg.barrier(i32 2, i32 1) #0\n";
    const LOOP: &str = "  %n = load i32, ptr addrspace(2) %c, align 4\n  br label %work\nwork:\n  %i = phi i32 [ 0, %entry ], [ %j, %work ]\n";
    const LOADED_LOOP: &str = "  %n = load i32, ptr addrspace(1) %b0, align 4\n  br label %work\nwork:\n  %i = phi i32 [ 0, %entry ], [ %j, %work ]\n";
    const LOOP_END: &str = "  %j = add i32 %i, 1\n  %more = icmp ult i32 %j, %n\n  br i1 %more, label %work, label %done\ndone:\n";
    const TWO_STORES: &str = "  store i32 1, ptr addrspace(1) %b1, align 4\n  store i32 2, ptr addrspace(1) %b1, align 4\n";
    const THREE_STORES: &str = "  store i32 1, ptr addrspace(1) %b1, align 4\n  store i32 2, ptr addrspace(1) %b1, align 4\n  store i32 3, ptr addrspace(1) %b1, align 4\n";
    const OTHER_LOOP: &str = "  br label %other\nother:\n  %i = phi i32 [ 0, %entry ], [ %j, %other ]\n  %j = add i32 %i, 1\n  %more = icmp ult i32 %j, %t\n  br i1 %more, label %other, label %work\nwork:\n  store i32 %j, ptr addrspace(1) %b1, align 4\n";
    const QUADRANTS: &str = "  %q = tail call <2 x float> @llvm.agx2.f32matmad4x4.v2f32(<2 x float> zeroinitializer, <2 x float> zeroinitializer, <2 x float> zeroinitializer) #0\n  store <2 x float> %q, ptr addrspace(1) %b1, align 8\n";
    const GROUP_BARRIER: &str = "  tail call void @air.wg.barrier(i32 1, i32 1) #0\n";
    [
        ("float_product", "float", 1, "", "", true),
        ("half_product", "half", 1, "", "", true),
        ("threadgroup_product", "float", 3, FILL, "", true),
        ("product_barrier", "float", 1, "", GROUP_BARRIER, true),
        ("product_in_a_loop", "float", 1, LOOP, LOOP_END, true),
        (
            "product_in_a_loaded_loop",
            "float",
            1,
            LOADED_LOOP,
            LOOP_END,
            false,
        ),
        ("product_and_two_stores", "float", 1, TWO_STORES, "", true),
        (
            "product_and_three_stores",
            "float",
            1,
            THREE_STORES,
            "",
            false,
        ),
        ("product_after_a_loop", "float", 1, OTHER_LOOP, "", false),
        ("product_and_quadrants", "float", 1, QUADRANTS, "", false),
        ("product_and_sum", "float", 1, SUM, "", false),
        ("product_and_shuffle", "float", 1, XOR, "", false),
        (
            "product_in_a_branch",
            "float",
            1,
            LANE_BRANCH,
            "  br label %done\ndone:\n",
            false,
        ),
    ]
}

/// On each profile, a small kernel whose only exchanges are matrix products takes the `Emulated`
/// tier where the widest pin would run it. One that has another exchange beside its product, its
/// product where some threads of the threadgroup may not run it (a branch, a loop whose count is
/// loaded from memory a dispatch may write), more memory operations than the rule takes for each
/// product, or a loop that holds none, keeps the pin, in the partial-threadgroups variant
/// alike; no other profile emulates one for the rule.
#[test]
fn a_small_kernel_of_matrix_products_alone_is_emulated_in_place_of_the_widest_pin() {
    for (name, ty, memory, before, after, products) in product_kernels() {
        let bc = match llvm_assemble_text(&product_kernel(name, ty, memory, before, after)) {
            Ok(b) => b,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
        };
        let library = Library::from_air(&bc).expect("library");
        for (stem, stage) in PROFILES {
            let dev = Device::from_queries(description(stem).expect("committed description"))
                .expect("device");
            let what = format!("{stem} {name}");
            let compile = |partial| {
                let mut inputs = LoweringInputs::new();
                inputs.partial_threadgroups = partial;
                dev.compile_function(
                    &FunctionDescriptor::new(library.function(name).expect("entry")),
                    &inputs,
                    &Budget::standard(),
                )
                .unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let rule = stage == Stage::Widest && products;
            let compiled = compile(false);
            let emulated = compiled.strategies().entries.contains_key(WIDEST_PIN);
            let size = compiled.required_subgroup_size();
            println!("{what}: emulated for the widest pin {emulated}, required size {size:?}");
            assert_eq!(emulated, rule, "{what}");
            let pins = stage == Stage::Pins || (stage == Stage::Widest && !products);
            assert_eq!(size, pins.then_some(32), "{what}");
            let partial = compile(true).strategies().entries.contains_key(WIDEST_PIN);
            assert_eq!(partial, rule, "{what}: its partial-threadgroups variant");
        }
    }
}

/// On a device whose shared memory does not hold the scratch of the most threads beside all of
/// Metal's threadgroup memory, a small kernel of products keeps the pin: emulated, it would refuse
/// a dispatch of that memory and those threads.
#[test]
fn a_small_kernel_of_matrix_products_keeps_the_pin_where_its_scratch_would_not_fit() {
    let (name, ty, memory, before, after, _) = product_kernels()[0];
    let bc = match llvm_assemble_text(&product_kernel(name, ty, memory, before, after)) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    };
    let library = Library::from_air(&bc).expect("library");
    // 32 KiB, and 32 simdgroups of four words for each of 32 lanes.
    for (bytes, emulated) in [(49_152, true), (49_151, false), (32_768, false)] {
        let mut desc = description("intel-irisxe-rplp-anv").expect("committed description");
        desc.limits.max_compute_shared_memory_size = bytes;
        let compiled = Device::from_queries(desc)
            .expect("device")
            .compile_function(
                &FunctionDescriptor::new(library.function(name).expect("entry")),
                &LoweringInputs::default(),
                &Budget::standard(),
            )
            .unwrap_or_else(|e| panic!("{bytes}: {e}"));
        let fired = compiled.strategies().entries.contains_key(WIDEST_PIN);
        assert_eq!(fired, emulated, "{bytes} bytes of shared memory");
    }
}
