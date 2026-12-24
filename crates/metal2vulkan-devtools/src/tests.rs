//! Checks of the test trees that read the checkout through this crate's directory helpers.

use std::path::{Path, PathBuf};

/// The trees, relative to the workspace, whose tests run from nextest archives carried to other
/// machines (`cargo nextest run --archive-file ... --workspace-remap <checkout>`): all of the
/// validation crate (its lib test binary and the library code it calls; its integration tests and
/// binaries ride a full archive).
const CARRIED: [&str; 2] = [
    "crates/metal2vulkan-validation/src",
    "crates/metal2vulkan-validation/tests",
];

/// The `.rs` files at or below `path`.
fn sources(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_dir() {
        for entry in std::fs::read_dir(path).unwrap() {
            sources(&entry.unwrap().path(), out);
        }
    } else if path.extension().is_some_and(|extension| extension == "rs") {
        out.push(path.to_path_buf());
    }
}

/// `env!("CARGO_MANIFEST_DIR")` is the directory the test binary was built in. A carried archive
/// runs where that directory does not exist, so a test that reads a fixture, a committed case, a
/// profile or a source file by it fails there ("No such file or directory"), or finds nothing to
/// read. The carried trees read the checkout through [`crate::workspace_dir`] and the helpers on it,
/// which take the directory the test runner names as the test runs; this lists every baked site
/// left, as `file:line`.
#[test]
fn the_carried_tests_read_the_checkout_where_the_runner_names_it() {
    let root = crate::workspace_dir();
    let mut files = Vec::new();
    for tree in CARRIED {
        let path = root.join(tree);
        assert!(path.exists(), "{} is missing", path.display());
        sources(&path, &mut files);
    }
    files.sort();
    assert!(files.len() > 300, "{} sources read", files.len());
    let mut baked = Vec::new();
    for file in &files {
        let text = std::fs::read_to_string(file).unwrap();
        let relative = file.strip_prefix(&root).unwrap().display().to_string();
        for (at, line) in text.lines().enumerate() {
            if line.contains("env!(\"CARGO_MANIFEST_DIR\")") {
                baked.push(format!("{relative}:{}", at + 1));
            }
        }
    }
    assert!(
        baked.is_empty(),
        "{} reads of the build's directory in the carried tests (read through \
         metal2vulkan_devtools::{{workspace_dir, validation_dir, fixtures_dir, engine_dir}}):\n{}",
        baked.len(),
        baked.join("\n")
    );
}

/// The driver-bug repro's shaders (`examples/pipeline_library_repro/shaders.rs`), as the program
/// takes them.
#[path = "../examples/pipeline_library_repro/shaders.rs"]
mod repro_shaders;

/// Each module of the driver-bug repro is valid SPIR-V for Vulkan 1.3, which the program hands the
/// driver as it is, and the three fragment shaders that demote lanes (`*_demote.frag`) are the
/// only ones whose words demote (`OpDemoteToHelperInvocation`), as the GLSL beside them says.
#[test]
fn the_pipeline_library_repros_shaders_are_valid_spirv() {
    for (name, words) in repro_shaders::MODULES {
        let text = crate::spirv::spirv_dis(words);
        crate::spirv::spirv_val(words, "vulkan1.3", &[])
            .unwrap_or_else(|failure| panic!("{name}: {failure}\n{text}"));
        assert_eq!(
            text.contains("OpDemoteToHelperInvocation"),
            name.ends_with("_demote.frag"),
            "{name}: whether it demotes\n{text}"
        );
    }
}

/// What makes [`missing_assembler_child`] assemble.
const MISSING_ASSEMBLER_CHILD: &str = "M2V_MISSING_ASSEMBLER_CHILD";

/// The child of `a_missing_assembler_fails_a_test_where_the_run_requires_it`, in a process of its
/// own: a test that assembles its input and, as every such test does, skips where the assembler is
/// missing. Without its variable, it does nothing.
#[test]
fn missing_assembler_child() {
    if std::env::var_os(MISSING_ASSEMBLER_CHILD).is_none() {
        return;
    }
    match crate::llvm_assemble_text("define void @probe() {\n ret void\n}\n") {
        Err(crate::AssembleError::Missing(why)) => println!("SKIPPED: {why}"),
        other => panic!("an assembler that is not there: {other:?}"),
    }
}

/// Where `llvm-as` is missing, a test that assembles its input skips and passes; under
/// `METAL2VULKAN_TEST_REQUIRE_PINNED_LLVM=1` it fails instead, naming the variable and the tool, so
/// a run that sets it cannot pass having tested nothing.
#[test]
fn a_missing_assembler_fails_a_test_where_the_run_requires_it() {
    const REQUIRE: &str = crate::REQUIRE_LLVM_AS;
    let executable = std::env::current_exe().unwrap();
    let missing = executable.with_file_name("no-such-llvm-as");
    assert!(!missing.exists(), "{}", missing.display());
    let child = |require: Option<&str>| {
        let mut command = std::process::Command::new(&executable);
        command
            .args(["--exact", "tests::missing_assembler_child", "--nocapture"])
            .env(MISSING_ASSEMBLER_CHILD, "1")
            .env("METAL2VULKAN_LLVM_AS", &missing)
            .env_remove(REQUIRE);
        if let Some(value) = require {
            command.env(REQUIRE, value);
        }
        let output = command.output().unwrap();
        let text = [output.stdout, output.stderr].concat();
        (
            output.status.success(),
            String::from_utf8_lossy(&text).into_owned(),
        )
    };
    for optional in [None, Some("0")] {
        let (passed, text) = child(optional);
        assert!(
            passed && text.contains("SKIPPED: llvm-as not found"),
            "{text}"
        );
    }
    let (passed, text) = child(Some("1"));
    assert!(
        !passed,
        "a run that requires llvm-as passed without it:\n{text}"
    );
    let named = format!("{REQUIRE}=1: llvm-as not found ({})", missing.display());
    assert!(text.contains(&named), "{text}");
}

/// A committed file names a lab's job by its bare number and a device by its card: no job label
/// with the machine that gave it, no name of the program that runs the jobs, no machine's name.
/// Lists every line that does, as `file:line`.
#[test]
fn no_committed_file_names_a_lab_machine() {
    /// Directories of a checkout that hold nothing committed.
    const NOT_COMMITTED: [&str; 4] = ["target", ".git", ".cache", "local"];
    /// Written in two parts, so this file holds none of them.
    const NAMES: [&str; 2] = [concat!("pot", "luck"), concat!("home", "lab")];
    fn files(path: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            if kind.is_file() {
                out.push(entry.path());
            } else if kind.is_dir() && !NOT_COMMITTED.iter().any(|name| entry.file_name() == *name)
            {
                files(&entry.path(), out);
            }
        }
    }
    /// Whether `line` holds `name` with a byte beside it that `beside` takes: the one after it,
    /// or, where `before`, the one before it.
    fn holds(line: &str, name: &str, before: bool, beside: fn(&u8) -> bool) -> bool {
        let bytes = line.as_bytes();
        line.match_indices(name).any(|(at, _)| {
            let near = match before {
                true => at.checked_sub(1),
                false => Some(at + name.len()),
            };
            near.and_then(|near| bytes.get(near)).is_some_and(beside)
        })
    }
    let root = crate::workspace_dir();
    let mut all = Vec::new();
    for tree in ["crates", "docs", "scripts", ".github"] {
        files(&root.join(tree), &mut all);
    }
    assert!(all.len() > 3000, "{} files read", all.len());
    let mut named = Vec::new();
    for file in &all {
        let bytes = std::fs::read(file).unwrap();
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        for (at, line) in text.lines().enumerate() {
            if NAMES.iter().any(|name| line.contains(name))
                || holds(line, "m3-max-", false, u8::is_ascii_digit)
                || holds(line, "-laptop", true, u8::is_ascii_lowercase)
            {
                let relative = file.strip_prefix(&root).unwrap().display();
                named.push(format!("{relative}:{}", at + 1));
            }
        }
    }
    assert!(
        named.is_empty(),
        "{} lines name a machine or carry its job label (write `job N` and the card's name):\n{}",
        named.len(),
        named.join("\n")
    );
}
