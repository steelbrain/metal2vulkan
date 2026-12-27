//! The runtime guard: the product's runtime sources hash to the committed hash.

use std::collections::BTreeMap;

/// The hash of the runtime's sources this build pins: 64 lowercase hex digits and a newline.
const RUNTIME_SOURCES: &str = include_str!("../../../runtime-sources.sha256");

/// The runtime guard. Validation pins the hash of the product's runtime sources
/// (`crates/metal2vulkan-validation/runtime-sources.sha256`) beside the product's `RUNTIME_VERSION`; this fails when
/// they differ, so an edit there is either declared free of
/// behaviour (the hash alone moves) or bumps the version. The build's hash is the one computed
/// here, and the inputs are closed over the module files their non-test code reaches: each such
/// file is an input, or is listed below with why a run's behaviour does not depend on it beyond
/// what the compiled pipeline already says.
#[test]
fn the_runtime_sources_are_the_committed_ones() {
    use sha2::{Digest, Sha256};
    let product = metal2vulkan_devtools::workspace_dir().join("crates");
    let inputs = built!(runtime_inputs).split(':').collect::<Vec<_>>();
    let files = inputs
        .iter()
        .map(|path| product.join(path))
        .collect::<Vec<_>>();
    let mut hash = Sha256::new();
    crate::product_fingerprint::hash_files(&mut hash, &product, &files);
    let now = crate::hash::hex_encode(hash.finalize());
    assert_eq!(
        now,
        built!(runtime),
        "the test hashes the runtime's sources the way the build does"
    );
    assert_eq!(
        RUNTIME_SOURCES.trim(),
        now,
        "the product's runtime sources changed (the validation crate's build.rs runtime inputs). If the \
         edit changes no behaviour of a run, write {now} to crates/metal2vulkan-validation/runtime-sources.sha256 \
         and say why in the commit; otherwise also bump metal2vulkan::cache::RUNTIME_VERSION \
         (ask the orchestrator for the number). See docs/VALIDATION.md \"The runtime \
         guard\"."
    );

    let compile = "compile-time translation, reached only from the compile-time parts of mixed runtime files; what it produces is in the compiled pipeline";
    let values = "the compiled pipeline's value types, which its content digest covers";
    let spirv = "the SPIR-V builder, reached only from the compile-time parts of mixed runtime files; what they emit is in the compiled pipeline";
    let packed = "compile-time translation, reached only through lower/arith/pack.rs's pack and unpack intrinsics, which the compile emits; the runtime's YCbCr write takes that file's sRGB encode (srgb_encode), which reaches none of it";
    let not_runtime = BTreeMap::from([
        ("metal2vulkan-air/src/abi/mod.rs", compile),
        ("metal2vulkan-air/src/budget/mod.rs", "the work budget and its meters: a run it stops ends in a refusal, and it changes no answer"),
        ("metal2vulkan-air/src/container/mod.rs", "the AIR container; the device profile reads its version constants at compile time"),
        ("metal2vulkan-air/src/error.rs", compile),
        ("metal2vulkan-air/src/intrinsics/mod.rs", packed),
        ("metal2vulkan-air/src/ir/gep.rs", compile),
        ("metal2vulkan-air/src/ir/mod.rs", compile),
        ("metal2vulkan-air/src/lib.rs", compile),
        ("metal2vulkan/src/cache/mod.rs", "the `Hash256` re-export device/derive.rs names a profile's fingerprint with, and RUNTIME_VERSION itself, which cannot be among the sources it versions"),
        ("metal2vulkan/src/error/mod.rs", "the error vocabulary: the runtime's code decides which error a run reports, and a record keeps the error as reported"),
        ("metal2vulkan/src/lower/access/imageblock.rs", compile),
        ("metal2vulkan/src/lower/access/local.rs", "compile-time translation, reached only from the compile-time part of lower/dispatch.rs (the rounds of an indirect dispatch, each of which starts the kernel's variables again at their initializers); what it produces is in the compiled pipeline"),
        ("metal2vulkan/src/lower/access/mod.rs", "compile-time translation, reached only as the parent of lower/access/local.rs; what it produces is in the compiled pipeline"),
        ("metal2vulkan/src/lower/access/tile.rs", "compile-time translation, reached only from the compile-time parts of mixed runtime files; what it produces is in the compiled pipeline"),
        // The block decode (`bind/block_decode.rs`) and its exact division
        // (`lower/arith/exact_division.rs`) reach the numeric forms and the constant emission at
        // run time.
        ("metal2vulkan/src/lower/arith/legal.rs", "the numeric forms (`Form`, `Held`, `FloatFmt`) every compiled pipeline's arithmetic is emitted in; the runtime's block decode and its exact division name their forms with them, so a change to what a form is is a translation change (SEMANTICS_VERSION) that moves the content digests"),
        ("metal2vulkan/src/lower/arith/math.rs", packed),
        ("metal2vulkan/src/lower/arith/mod.rs", compile),
        ("metal2vulkan/src/lower/arith/narrow.rs", packed),
        ("metal2vulkan/src/lower/arith/ops.rs", "the constant and type emission (`splat`, `ty`, `elem_ty`, `ones`) every compiled pipeline's arithmetic is made through; the runtime's exact division makes its constants with it, so a change to what it emits is a translation change (SEMANTICS_VERSION) that moves the content digests"),
        ("metal2vulkan/src/lower/emit.rs", compile),
        ("metal2vulkan/src/lower/mesh/mod.rs", "compile-time translation, reached only from the compile-time part of lower/dispatch.rs (plan_kernel's mesh wrapper builtins) and as the parent of its work-buffer layout (lower/mesh/work.rs, an input); what it produces is in the compiled pipeline"),
        ("metal2vulkan/src/lower/push.rs", "the push window's lowering, reached only from device/derive.rs, which reads `LEAST_BYTES`, Vulkan's least maxPushConstantsSize, to refuse a description below it before any pipeline exists, and from device/profile.rs, whose `push_window` reads `MOST_BYTES` to cap the device's window; what the lowering makes of the window is in the compiled pipeline"),
        ("metal2vulkan/src/lower/select.rs", compile),
        // memory/arena.rs's declare_threadgroup takes the emulated simdgroups' scratch bytes
        // (`scratch_bytes`) to cap the arena's array.
        ("metal2vulkan/src/lower/simd/workgroup.rs", compile),
        ("metal2vulkan/src/lower/texture/mod.rs", packed),
        ("metal2vulkan/src/memory/abi_index.rs", compile),
        ("metal2vulkan/src/memory/alloca.rs", compile),
        ("metal2vulkan/src/memory/contain.rs", "the containment encoding, a function of the device profile (the profile's key holds it), shared by compile and the vertex layout"),
        ("metal2vulkan/src/memory/handles/held.rs", compile),
        ("metal2vulkan/src/memory/handles/kept.rs", compile),
        ("metal2vulkan/src/memory/handles/moves.rs", compile),
        ("metal2vulkan/src/memory/leaf.rs", compile),
        ("metal2vulkan/src/memory/plan.rs", compile),
        ("metal2vulkan/src/memory/provenance.rs", compile),
        ("metal2vulkan/src/memory/union_find.rs", compile),
        ("metal2vulkan/src/memory/views.rs", compile),
        ("metal2vulkan/src/metal/resource_word.rs", "the gpuResourceID texture word of the runtime's ID spec (docs/RESOURCE-ID.md); the product's run-time files reach it only as a child of metal/mod.rs and call none of it"),
        ("metal2vulkan/src/pipeline/compile.rs", compile),
        ("metal2vulkan/src/pipeline/compile/key.rs", "the compile's cache key, which the content digest excludes"),
        ("metal2vulkan/src/pipeline/compile/partition.rs", "compile-time translation, reached only from the compile-time part of lower/dispatch.rs (plan_kernel's grid edge: whether a kernel observes its threadgroup partition, decided from its AIR); what it produces is in the compiled pipeline"),
        ("metal2vulkan/src/pipeline/descriptor.rs", "compile-time translation, reached only from the compile-time parts of mixed runtime files; what it produces is in the compiled pipeline (the pipeline descriptors)"),
        ("metal2vulkan/src/pipeline/facts.rs", values),
        ("metal2vulkan/src/pipeline/graphics.rs", "the compiled pipeline's value types, which its content digest covers (the graphics state)"),
        ("metal2vulkan/src/pipeline/interface.rs", values),
        ("metal2vulkan/src/pipeline/link.rs", "the identity arrays' sizes, which every compiled pipeline's layout carries and device/profile.rs reads to decide whether the device's limits hold the second-plane array; a change to a size is a translation change (SEMANTICS_VERSION) that moves the content digests"),
        ("metal2vulkan/src/pipeline/lower_inputs.rs", "the compiled pipeline's value types, which its content digest covers (the storage image classes)"),
        ("metal2vulkan/src/pipeline/mod.rs", values),
        ("metal2vulkan/src/pipeline/sym.rs", "the compiled pipeline's value types, which its content digest covers (slots, push fields, handle classes)"),
        ("metal2vulkan/src/spirv/builder/constructs.rs", spirv),
        ("metal2vulkan/src/spirv/builder/mod.rs", spirv),
        ("metal2vulkan/src/spirv/error.rs", spirv),
        ("metal2vulkan/src/spirv/ids.rs", spirv),
        ("metal2vulkan/src/spirv/ir/mod.rs", spirv),
        ("metal2vulkan/src/spv.rs", "the SPIR-V grammar's opcodes and enumerants with their values, generated from Khronos's grammar: a value is fixed by the specification, and regenerating only adds or drops names, which no run can observe"),
    ]);
    // The resolver the classifier's key test holds its inputs closed with, across the product and
    // the AIR front end's crate, which the product imports as `crate::air`, each by its directory
    // in the workspace's crates/.
    let members = [
        crate::triage::classifier_inputs::Member {
            name: "metal2vulkan_air",
            dir: "metal2vulkan-air",
        },
        crate::triage::classifier_inputs::Member {
            name: "metal2vulkan",
            dir: "metal2vulkan",
        },
    ];
    let dependencies =
        crate::triage::classifier_inputs::dependencies(&product, &members, &inputs).unwrap();
    let unlisted = dependencies
        .iter()
        .filter(|(file, _)| {
            !inputs.contains(&file.as_str()) && !not_runtime.contains_key(file.as_str())
        })
        .collect::<Vec<_>>();
    assert!(
        unlisted.is_empty(),
        "the runtime inputs reach files that are neither inputs nor listed: {unlisted:#?}"
    );
    let unreached = not_runtime
        .keys()
        .filter(|file| !dependencies.contains_key(**file))
        .collect::<Vec<_>>();
    assert!(
        unreached.is_empty(),
        "listed, but no runtime input reaches them: {unreached:#?}"
    );
}
