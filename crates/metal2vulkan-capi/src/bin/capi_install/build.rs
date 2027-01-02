//! The libraries, built by cargo.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::{Asked, Words};

/// What cargo built.
pub struct Built {
    /// The repository.
    pub root: PathBuf,
    /// The target's triple.
    pub target: String,
    /// The shared library, the static one and, on Windows, the shared one's import library.
    pub shared: PathBuf,
    pub archive: PathBuf,
    pub import: Option<PathBuf>,
    /// The linker arguments a program that links the static library adds, as rustc says.
    pub natives: Vec<String>,
}

/// What a command prints, or why it failed.
pub fn output(command: &mut Command) -> Result<String, Words> {
    let run = command
        .stderr(Stdio::inherit())
        .output()
        .map_err(|error| format!("{command:?}: {error}"))?;
    if !run.status.success() {
        return Err(format!("{command:?}: {}", run.status));
    }
    String::from_utf8(run.stdout).map_err(|error| format!("{command:?}: {error}"))
}

/// Cargo, as the caller's environment names it.
pub fn cargo() -> Command {
    Command::new(std::env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo")))
}

/// Cargo for the C library alone, with the features it asks for and no other crate's: unless the
/// caller says otherwise.
pub fn cargo_of_the_library(root: &Path, command: &str) -> Command {
    const UNIFICATION: &str = "CARGO_RESOLVER_FEATURE_UNIFICATION";
    let mut cargo = cargo();
    cargo.current_dir(root).arg(command);
    if std::env::var_os(UNIFICATION).is_none() {
        cargo.env(UNIFICATION, "selected");
    }
    cargo
}

/// Rustc's sysroot, or another of its answers to `--print`.
pub fn rustc(print: &str) -> Result<String, Words> {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| OsString::from("rustc"));
    Ok(output(Command::new(rustc).args(["--print", print]))?
        .trim()
        .to_owned())
}

pub fn build(asked: &Asked) -> Result<Built, Words> {
    // The directory of this crate, from the tree that runs it.
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR")
        .ok_or("CARGO_MANIFEST_DIR is not set: run scripts/capi-install")?;
    let root = Path::new(&manifest)
        .join("../..")
        .canonicalize()
        .map_err(|error| format!("{}: {error}", manifest.display()))?;
    let target = match &asked.target {
        Some(target) => target.clone(),
        None => rustc("host-tuple")?,
    };
    let mut cargo = cargo_of_the_library(&root, "rustc");
    cargo
        .args(["--package", "metal2vulkan-capi", "--lib"])
        .args(["--profile", &asked.profile])
        .args(["--message-format", "json-render-diagnostics"]);
    if let Some(target) = &asked.target {
        cargo.args(["--target", target]);
    }
    cargo.args(&asked.cargo);
    cargo.args(["--", "--print", "native-static-libs"]);
    cargo.env("CARGO_TERM_COLOR", "never");
    let run = cargo
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("{cargo:?}: {error}"))?
        .wait_with_output()
        .map_err(|error| format!("{cargo:?}: {error}"))?;
    let told = String::from_utf8_lossy(&run.stderr);
    eprint!("{told}");
    if !run.status.success() {
        return Err(format!("{cargo:?}: {}", run.status));
    }
    const NATIVES: &str = "native-static-libs:";
    let natives = told
        .lines()
        .find_map(|line| line.split_once(NATIVES))
        .ok_or("rustc did not say which native libraries the static library needs")?;
    let natives = natives.1.split_whitespace().map(str::to_owned).collect();
    let files = artifacts(&String::from_utf8_lossy(&run.stdout))?;
    let of = |ends: &[&str]| {
        (files.iter())
            .find(|file| ends.iter().any(|end| file.ends_with(end)))
            .map(PathBuf::from)
    };
    // `metal2vulkan.dll.lib` is an import library and `metal2vulkan.lib` the static one.
    let import = of(&[".dll.lib", ".dll.a"]);
    let archive = (files.iter())
        .find(|file| (file.ends_with(".lib") || file.ends_with(".a")) && !file.contains(".dll."))
        .map(PathBuf::from);
    Ok(Built {
        shared: of(&[".so", ".dylib", ".dll"]).ok_or("cargo built no shared library")?,
        archive: archive.ok_or("cargo built no static library")?,
        import,
        natives,
        target,
        root,
    })
}

/// The files of the C library, from cargo's messages: one JSON object a line.
fn artifacts(messages: &str) -> Result<Vec<String>, Words> {
    let line = (messages.lines())
        .filter(|line| line.contains("\"reason\":\"compiler-artifact\""))
        .find(|line| line.contains("\"crate_types\":[\"cdylib\",\"staticlib\"]"))
        .ok_or("cargo named no artifact of the C library")?;
    let (_, files) = line
        .split_once("\"filenames\":[")
        .ok_or("cargo's message names no files")?;
    let (mut names, mut name) = (Vec::new(), None::<String>);
    let mut at = files.chars();
    while let Some(c) = at.next() {
        match (c, &mut name) {
            ('"', None) => name = Some(String::new()),
            ('"', Some(whole)) => {
                names.push(whole.clone());
                name = None;
            }
            // A path holds no other escape than of `\` and `"`.
            ('\\', Some(whole)) => whole.extend(at.next()),
            (']', None) => break,
            (c, Some(whole)) => whole.push(c),
            _ => {}
        }
    }
    Ok(names)
}
