//! Every `METAL2VULKAN_*` variable the product reads is read in `env_vars.rs`, whose [`HELP`] is
//! what `metal2vulkan --help` lists, and the dev tools spell the tool overrides as it does.
//!
//! [`HELP`]: crate::env_vars::HELP

use std::path::{Path, PathBuf};

fn src_dir() -> PathBuf {
    metal2vulkan_devtools::workspace_dir()
        .join("crates/metal2vulkan")
        .join("src")
}

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn all_knob_reads_are_centralized_in_env_vars() {
    let mut files = Vec::new();
    rs_files(&src_dir(), &mut files);
    // The AIR front end's crate (`crates/metal2vulkan-air/`) reads no knob: its behaviour takes no
    // setting, so a read there is an offender too.
    rs_files(
        &metal2vulkan_devtools::workspace_dir()
            .join("crates/metal2vulkan-air")
            .join("src"),
        &mut files,
    );

    let mut offenders = Vec::new();
    for f in &files {
        if f.ends_with("env_vars.rs") {
            continue; // env_vars.rs is the one sanctioned home of raw reads
        }
        // The crate's test suite reads the knobs of its own harness (where its tools are,
        // `METAL2VULKAN_TEST_*`), not product settings that `--help` documents.
        if f.starts_with(src_dir().join("tests")) {
            continue;
        }
        let src = std::fs::read_to_string(f).unwrap();
        for line in src.lines() {
            if line.contains("env::var") && line.contains("\"METAL2VULKAN_") {
                offenders.push(format!("{}: {}", f.display(), line.trim()));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "raw `METAL2VULKAN_*` env reads outside env_vars.rs (route through an env_vars accessor \
         instead):\n{}",
        offenders.join("\n")
    );
}

/// The dev-tools crate (the tests' fixture assemblers, built from its own directory) reads the
/// tool overrides `--help` documents: it spells `METAL2VULKAN_<TOOL>` as
/// `env_vars::tool_path_override` does.
#[test]
fn the_dev_tools_read_the_registered_tool_overrides() {
    let tool = "m2v-registry-probe";
    // A variable no other test or tool reads, so setting it races with nothing.
    std::env::set_var("METAL2VULKAN_M2V_REGISTRY_PROBE", "/registry/probe");
    assert_eq!(
        crate::env_vars::tool_path_override(tool),
        Some(std::ffi::OsString::from("/registry/probe"))
    );
    assert_eq!(
        metal2vulkan_devtools::tools::tool_path_override(tool),
        crate::env_vars::tool_path_override(tool)
    );
}
