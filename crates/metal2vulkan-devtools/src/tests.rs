//! Checks of the test trees that read the checkout through this crate's directory helpers.

use std::path::{Path, PathBuf};

/// The trees whose tests a nextest archive carries from the machine that built it to one that runs
/// them: every crate's sources and integration tests, this one's among them.
const CARRIED: [&str; 14] = [
    "crates/metal2vulkan/src",
    "crates/metal2vulkan/tests",
    "crates/metal2vulkan-air/src",
    "crates/metal2vulkan-air/tests",
    "crates/metal2vulkan-capi/src",
    "crates/metal2vulkan-capi/tests",
    "crates/metal2vulkan-conformance/src",
    "crates/metal2vulkan-conformance/tests",
    "crates/metal2vulkan-devtools/src",
    "crates/metal2vulkan-harness/src",
    "crates/metal2vulkan-harness/tests",
    "crates/metal2vulkan-runtime/src",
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

/// `env!` of `CARGO_MANIFEST_DIR` is the directory the test binary was built in. A carried archive
/// runs where that directory does not exist, so a test that reads a fixture, a committed case, a
/// profile or a source file by it fails there ("No such file or directory"), or finds nothing to
/// read. The carried trees read the checkout through [`crate::workspace_dir`] and the helpers on it,
/// which take the directory the test runner names as the test runs; this lists every baked site
/// left, as `file:line`. One in this crate also makes every crate that links it compile again in
/// each new worktree, as the path is an input of its compile.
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

/// The checkout is the runner's where it names one, else the program's, else the working
/// directory's, and none where no directory holds the fixtures.
#[test]
fn the_checkout_is_found_from_the_runner_then_the_program_then_the_working_directory() {
    let scratch = crate::scratch::Owned::made("find-workspace").unwrap();
    let tree = |name: &str| {
        let root = scratch.path().join(name);
        std::fs::create_dir_all(root.join(crate::VALIDATION).join(crate::FIXTURES)).unwrap();
        root
    };
    let (named, built, stood) = (tree("named"), tree("built"), tree("stood"));
    let elsewhere = scratch.path().join("elsewhere/crates/other");
    let manifest = named.join("crates/metal2vulkan");
    let program = built.join("target/debug/deps/program");
    let working = stood.join("crates");
    let find = crate::find_workspace;
    assert_eq!(
        find(Some(&manifest), Some(&program), Some(&working)),
        Some(named)
    );
    // Another workspace's runner names a directory that is no checkout of this one.
    assert_eq!(
        find(Some(&elsewhere), Some(&program), Some(&working)),
        Some(built)
    );
    assert_eq!(
        find(None, Some(&elsewhere), Some(&working)),
        Some(stood.clone())
    );
    assert_eq!(find(None, None, Some(&stood)), Some(stood));
    assert_eq!(find(Some(&elsewhere), Some(&elsewhere), None), None);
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

/// The child of `a_missing_assembler_fails_the_test_and_is_named`, in a process of its own: a test
/// that takes the text its variable names, and does nothing without it.
#[test]
fn missing_assembler_child() {
    const TEXT: &str = "define void @probe() {\n ret void\n}\n";
    match std::env::var(MISSING_ASSEMBLER_CHILD).as_deref() {
        Ok("assembled") => drop(crate::llvm_assemble_text(TEXT)),
        Ok("perhaps rejected") => {
            let assembled = crate::try_llvm_assemble_text(TEXT);
            drop(assembled.map_err(crate::AssembleError::rejection));
        }
        _ => {}
    }
}

/// A test that assembles a text fails where `llvm-as` is missing, naming the tool, and so does one
/// that takes a rejection for an answer: neither passes having tested nothing.
#[test]
fn a_missing_assembler_fails_the_test_and_is_named() {
    let executable = std::env::current_exe().unwrap();
    let missing = executable.with_file_name("no-such-llvm-as");
    assert!(!missing.exists(), "{}", missing.display());
    for takes in ["assembled", "perhaps rejected"] {
        let output = std::process::Command::new(&executable)
            .args(["--exact", "tests::missing_assembler_child", "--nocapture"])
            .env(MISSING_ASSEMBLER_CHILD, takes)
            .env("METAL2VULKAN_LLVM_AS", &missing)
            .output()
            .unwrap();
        let text = [output.stdout, output.stderr].concat();
        let text = String::from_utf8_lossy(&text);
        assert!(!output.status.success(), "{takes}:\n{text}");
        let named = format!("llvm-as not found ({})", missing.display());
        assert!(text.contains(&named), "{takes}:\n{text}");
    }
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
