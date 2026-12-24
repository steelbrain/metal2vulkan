//! The source fingerprints of the product's crates, for validation's caches: the dependency of
//! candidate observations, of both translation-census keys, and of the structural-triage analyzer
//! key, which add only versioned validation semantics to it. `build.rs` sets
//! `METAL2VULKAN_PRODUCT_FINGERPRINT` from [`product_fingerprint`], and the crate's tests take the
//! same function over synthetic repositories: one definition, so the build and the tests cannot
//! walk different trees.

use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

/// The product fingerprint of the workspace's crates directory `crates`, as hex: the workspace's
/// manifest, which the crates inherit from, the translator's and the AIR front end's sources
/// ([`crate_sources`]), then the dev-tools crate's manifest and every file under its `src/`, whose
/// assemblers give the public rows and cases their bitcode, and nothing of
/// `metal2vulkan-validation/`.
pub fn product_fingerprint(crates: &Path) -> String {
    let mut files = vec![crates.join("../Cargo.toml")];
    files.extend(crate_sources(&crates.join("metal2vulkan")));
    files.extend(crate_sources(&crates.join("metal2vulkan-air")));
    let devtools = crates.join("metal2vulkan-devtools");
    files.push(devtools.join("Cargo.toml"));
    collect_files(&devtools.join("src"), &mut files);
    let mut hash = Sha256::new();
    hash_files(&mut hash, crates, &files);
    hex(&hash.finalize())
}

/// The manifest of the crate in `directory` and every file under its `src/` but its tests by name
/// ([`is_test`]): all the crate can compile or read, and a helper of its tests under another name
/// beside them. A test holds that no crate compiles a file left out here without `cfg(test)`.
pub fn crate_sources(directory: &Path) -> Vec<PathBuf> {
    let mut files = vec![directory.join("Cargo.toml")];
    collect_files(&directory.join("src"), &mut files);
    files.retain(|file| {
        !file
            .strip_prefix(directory)
            .expect("a file of the crate")
            .components()
            .any(|part| is_test(&part.as_os_str().to_string_lossy()))
    });
    files
}

/// Whether a file or directory named `name` holds tests alone: `tests`, `tests.rs` or
/// `*_tests.rs`.
pub fn is_test(name: &str) -> bool {
    name == "tests" || name == "tests.rs" || name.ends_with("_tests.rs")
}

/// Every file below `directory` but hidden ones, pushed in sorted order.
pub fn collect_files(directory: &Path, output: &mut Vec<PathBuf>) {
    let mut entries = fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("read {}: {error}", directory.display()))
        .map(|entry| entry.expect("directory entry").path())
        .filter(|path| {
            !(path.file_name()).is_some_and(|name| name.to_string_lossy().starts_with('.'))
        })
        .collect::<Vec<_>>();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_files(&path, output);
        } else if path.is_file() {
            output.push(path);
        }
    }
}

/// Hash `files` (each below `root`) in order by relative path, length, and bytes, and ask Cargo to
/// rerun the build script when one changes. Cargo watches the files, not their directories: a
/// file joins what a crate compiles only by an edit to one that is watched already, and an edit to
/// a test then builds nothing anew.
pub fn hash_files(hash: &mut Sha256, root: &Path, files: &[PathBuf]) {
    for path in files {
        println!("cargo:rerun-if-changed={}", path.display());
        let relative = path.strip_prefix(root).expect("fingerprint input");
        let bytes = fs::read(path)
            .unwrap_or_else(|error| panic!("read fingerprint input {}: {error}", path.display()));
        hash.update(relative.to_string_lossy().as_bytes());
        hash.update([0]);
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
}

/// `bytes` as lowercase hex, two digits a byte: the form of every digest string here.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
