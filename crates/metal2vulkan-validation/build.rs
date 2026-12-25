use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
mod product_fingerprint;
use product_fingerprint::{
    collect_files, crate_sources, hash_files, hex, is_test, product_fingerprint,
};

fn main() {
    // What this script works out, by the name `built!` gives it ([`write_built`]).
    let mut built: Vec<(&str, String)> = Vec::new();

    // The product fingerprint (`product_fingerprint.rs`): the translator's, the AIR front end's and
    // the dev-tools crate's sources beside this crate in the workspace's crates/, and nothing of
    // this crate.
    built.push(("product", product_fingerprint(Path::new(".."))));

    // This crate's own sources (its manifest, this script and its fingerprint modules, and every
    // file under src/): the build
    // identity a device worker reports, so a parent refuses a worker rebuilt since it started. It
    // keys one cached fact: a case's reference facts (`c3::reference::CASE_FACTS_ABI`), which a
    // case's check derives through most of this crate.
    let validation = PathBuf::from(".");
    let mut validation_hash = Sha256::new();
    hash_files(&mut validation_hash, &validation, &crate_files(&validation));
    built.push(("validation", hex(&validation_hash.finalize())));

    // The runtime crate's sources (`metal2vulkan-runtime`), through which the engine candidate runs
    // a case: a row it ran is current only for this build of them
    // (`candidate::engine::runtime_fingerprint`).
    let runtime_crate_files = crate_sources(Path::new("../metal2vulkan-runtime"));
    let mut runtime_crate_hash = Sha256::new();
    hash_files(
        &mut runtime_crate_hash,
        Path::new(".."),
        &runtime_crate_files,
    );
    built.push(("runtime_crate", hex(&runtime_crate_hash.finalize())));

    // Authoring-capability classification (`triage::ANALYZER_ABI`) reads exactly these files of
    // this crate beside the product: its manifest (which selects the product's features) and the
    // modules its non-test code reaches. An edit to one invalidates the cached facts; an edit
    // anywhere else in the crate does not. `triage`'s key test holds the list closed over every
    // module file those sources reach.
    let classifier_inputs = [
        "Cargo.toml",
        "src/triage.rs",
        "src/air.rs",
        "src/air/calls.rs",
        "src/air/fc_specialize.rs",
        "src/air/meta.rs",
        "src/air/meta/embedded.rs",
        "src/air/meta/fragment.rs",
        "src/air/meta/function_constants.rs",
        "src/air/meta/globals.rs",
        "src/air/meta/intersections.rs",
        "src/air/meta/kernel.rs",
        "src/air/meta/mesh.rs",
        "src/air/meta/textures.rs",
        "src/air/meta/types.rs",
        "src/air/meta/vertex.rs",
        "src/air/projection.rs",
        "src/air/reflect.rs",
        "src/air/reflect/access.rs",
        "src/air/reflect/build.rs",
        "src/air/reflect/descriptors.rs",
        "src/air/reflect/samplers.rs",
        "src/air/sanitize.rs",
        "src/air/text.rs",
        "src/air/visible_references.rs",
        "src/executor_contract.rs",
        "src/executor_contract/layoutless_handles.rs",
        "src/executor_contract/mesh.rs",
        "src/executor_contract/min_lod_clamp.rs",
        "src/executor_contract/rate_map.rs",
        "src/executor_contract/rate_map/layout.rs",
        "src/executor_contract/rate_map/value.rs",
        "src/executor_contract/sample_rate.rs",
        "src/requirement.rs",
        "src/check/cfg_fact.rs",
        "src/observation_contract.rs",
        "src/observation_contract/comparison.rs",
        "src/case.rs",
        "src/hash.rs",
    ];
    let classifier_files = classifier_inputs
        .iter()
        .map(|path| validation.join(path))
        .collect::<Vec<_>>();
    let mut classifier_hash = Sha256::new();
    hash_files(&mut classifier_hash, &validation, &classifier_files);
    built.push(("classifier_inputs", classifier_inputs.join(":")));
    built.push(("classifier", hex(&classifier_hash.finalize())));

    // The product's runtime: the modules that act on a compiled pipeline after the compile, whose
    // behaviour `metal2vulkan::cache::RUNTIME_VERSION` versions. That is `src/bind` (argument-buffer layouts, the texel decoders, rate maps,
    // the heap classes and status words),
    // the device a run opens and what it enables (`src/device`,
    // `src/ash_interop`), the Vulkan and Metal vocabularies the runtime maps (`src/vk`,
    // `src/metal`, the operations of their bit sets in `src/flags.rs`, and the AIR front end's
    // `metal2vulkan-air/src/metal`, whose `MTLDataType` `metal` re-exports), the table formats it writes (the rate
    // map, function tables; the rate map's and function table's words are the AIR front end's
    // `metal2vulkan-air/src/canon` formats), the wide roots, handles and the threadgroup regions'
    // alignment (`src/memory`), the dispatch-region encoding (`src/lower/dispatch.rs`, and the
    // used-parameter walk it reads, `src/lower/users.rs`), a patch's factor bytes
    // (`src/lower/tessellation/factors.rs`),
    // the sRGB steps the ASTC and PVRTC decoders read (`src/lower/arith/srgb.rs`), the sRGB
    // encode the YCbCr write takes from `air.pack`'s lowering (`src/lower/arith/pack.rs`), and
    // half-float conversion. The translator's paths above are below its crate (`metal2vulkan/src/...`). Each
    // path is a product file below the workspace's crates/ directory, this crate's parent: those
    // listed here and the Rust sources under `metal2vulkan/src/bind/`, test modules aside
    // (`runtime_files`, so a file added there joins), all sorted as strings. The guard test in
    // `candidate::engine::runtime_sources` requires this hash to be the one validation pins
    // (`runtime-sources.sha256`), and the inputs to be closed over the module files their non-test
    // code reaches (each is an input, or listed there with why a run does not depend on it beyond
    // the compiled pipeline).
    let listed = [
        "metal2vulkan-air/src/canon/function_table.rs",
        "metal2vulkan-air/src/canon/rate_map_data.rs",
        "metal2vulkan-air/src/metal/generated.rs",
        "metal2vulkan-air/src/metal/mod.rs",
        "metal2vulkan/src/ash_interop/convert.rs",
        "metal2vulkan/src/ash_interop/mod.rs",
        "metal2vulkan/src/ash_interop/query.rs",
        "metal2vulkan/src/device/check.rs",
        "metal2vulkan/src/device/derive.rs",
        "metal2vulkan/src/device/description.rs",
        "metal2vulkan/src/device/enables.rs",
        "metal2vulkan/src/device/function_storage.rs",
        "metal2vulkan/src/device/khronos.rs",
        "metal2vulkan/src/device/metal.rs",
        "metal2vulkan/src/device/mod.rs",
        "metal2vulkan/src/device/profile.rs",
        "metal2vulkan/src/device/requirements.rs",
        "metal2vulkan/src/device/subgroup.rs",
        "metal2vulkan/src/flags.rs",
        "metal2vulkan/src/float16.rs",
        "metal2vulkan/src/lower/dispatch.rs",
        "metal2vulkan/src/lower/users.rs",
        "metal2vulkan/src/lower/arith/exact_division.rs",
        "metal2vulkan/src/lower/arith/pack.rs",
        "metal2vulkan/src/lower/arith/srgb.rs",
        "metal2vulkan/src/lower/tessellation/factors.rs",
        "metal2vulkan/src/memory/arena.rs",
        "metal2vulkan/src/memory/handles.rs",
        "metal2vulkan/src/memory/roots.rs",
        "metal2vulkan/src/metal/bicubic.rs",
        "metal2vulkan/src/metal/format/extended_srgb.rs",
        "metal2vulkan/src/metal/format/footprint.rs",
        "metal2vulkan/src/metal/format/mod.rs",
        "metal2vulkan/src/metal/format/packed_codes.rs",
        "metal2vulkan/src/metal/format/padded_srgb.rs",
        "metal2vulkan/src/metal/format/planes.rs",
        "metal2vulkan/src/metal/format/texel_words.rs",
        "metal2vulkan/src/metal/format/word.rs",
        "metal2vulkan/src/metal/generated.rs",
        "metal2vulkan/src/metal/mod.rs",
        "metal2vulkan/src/metal/sampler.rs",
        "metal2vulkan/src/metal/state.rs",
        "metal2vulkan/src/metal/vertex.rs",
        "metal2vulkan/src/pipeline/table.rs",
        "metal2vulkan/src/vk/generated.rs",
        "metal2vulkan/src/vk/mod.rs",
        "metal2vulkan/src/vk/structs.rs",
    ];
    let product = PathBuf::from("..");
    let mut runtime_inputs = listed.map(String::from).to_vec();
    runtime_files(
        &product,
        Path::new("metal2vulkan/src/bind"),
        &mut runtime_inputs,
    );
    runtime_inputs.sort();
    let runtime_files = runtime_inputs
        .iter()
        .map(|path| product.join(path))
        .collect::<Vec<_>>();
    let mut runtime_hash = Sha256::new();
    hash_files(&mut runtime_hash, &product, &runtime_files);
    built.push(("runtime_inputs", runtime_inputs.join(":")));
    built.push(("runtime", hex(&runtime_hash.finalize())));

    write_built(&built);
}

/// Writes `built` to `OUT_DIR/built.rs` as the arms of the macro `built!`, which `src/lib.rs`
/// includes: a string literal each, so `concat!` takes them. A source file and not variables
/// (`cargo:rustc-env`): an edit to any source here or in the runtime moves one of the
/// fingerprints, and a compiler cache in front of rustc reads a crate's variables as it reads
/// its flags, so with one of them changed it hands the compile no incremental state.
fn write_built(built: &[(&str, String)]) {
    let mut text = String::from("macro_rules! built {\n");
    for (name, value) in built {
        text.push_str(&format!("    ({name}) => {{ {value:?} }};\n"));
    }
    text.push_str("}\n");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    std::fs::write(out.join("built.rs"), text).expect("write built.rs");
}

/// This crate's manifest, build script and its fingerprint module, and every file under its `src/`,
/// sorted. Cargo reruns this script when anything under `src/` changes.
fn crate_files(root: &Path) -> Vec<PathBuf> {
    let mut files = vec![
        root.join("Cargo.toml"),
        root.join("build.rs"),
        root.join("product_fingerprint.rs"),
    ];
    println!("cargo:rerun-if-changed={}", root.join("src").display());
    collect_files(&root.join("src"), &mut files);
    files.sort();
    files
}

/// Every Rust source below `relative` under `product` but tests ([`is_test`]), pushed as paths
/// relative to `product` with `/` separators: those of `metal2vulkan/src/bind/`, whose non-test
/// code reads no data file (its `.txt` files are its tests' measured answers). Cargo reruns this
/// script when anything under the directory changes, so a file added there joins the runtime's
/// inputs.
fn runtime_files(product: &Path, relative: &Path, output: &mut Vec<String>) {
    let directory = product.join(relative);
    println!("cargo:rerun-if-changed={}", directory.display());
    let mut files = Vec::new();
    collect_files(&directory, &mut files);
    for file in files {
        let path = file.strip_prefix(product).expect("a file of the product");
        let tests = (path.components()).any(|part| is_test(&part.as_os_str().to_string_lossy()));
        if !tests && path.extension().is_some_and(|extension| extension == "rs") {
            output.push(path.to_string_lossy().replace('\\', "/"));
        }
    }
}
