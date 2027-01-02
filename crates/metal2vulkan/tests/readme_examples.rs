//! The repository's README: the Rust code it shows is `examples/compile_kernel.rs`, which runs, and
//! its first command runs as it stands there.

#[path = "../examples/compile_kernel.rs"]
mod example;

/// The example compiles its kernel.
#[test]
fn the_readme_s_example_runs() {
    if let Err(e) = example::main() {
        panic!("examples/compile_kernel.rs failed: {e}");
    }
}

/// The README's Rust code is quoted from the example.
#[test]
fn the_readme_quotes_the_example() {
    metal2vulkan_devtools::quotes::assert_quoted(
        "README.md",
        "crates/metal2vulkan/examples/compile_kernel.rs",
    );
}

/// Each command of the README that runs `metal2vulkan` from a clone, `cargo run -p metal2vulkan
/// --features cli -- ARGUMENTS`, succeeds and writes its module. The arguments are read from the
/// README: one that names a file of the repository is taken there, every other file lies in a
/// scratch directory.
#[cfg(feature = "cli")]
#[test]
fn the_readme_s_commands_run() {
    use metal2vulkan_devtools::scratch::Owned;
    use std::path::PathBuf;
    use std::process::Command;
    const RUN: &str = "cargo run -p metal2vulkan --features cli -- ";
    let root = metal2vulkan_devtools::workspace_dir();
    let readme = std::fs::read_to_string(root.join("README.md")).expect("the README");
    // Where cargo-nextest names the command, which a reused archive extracts elsewhere.
    let binary = std::env::var_os("NEXTEST_BIN_EXE_metal2vulkan")
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_metal2vulkan").into());
    let mut ran = 0;
    for block in metal2vulkan_devtools::quotes::blocks(&readme, "sh") {
        for line in block.replace("\\\n", " ").lines() {
            let Some(arguments) = line.trim().strip_prefix(RUN) else {
                continue;
            };
            let scratch = Owned::made("readme-command").expect("a scratch directory");
            let scratch = scratch.path();
            let arguments: Vec<_> = (arguments.split_whitespace())
                .map(|argument| match argument.starts_with("crates/") {
                    true => root.join(argument),
                    false => PathBuf::from(argument),
                })
                .collect();
            let output = (Command::new(&binary).args(&arguments))
                .current_dir(scratch)
                .env("METAL2VULKAN_REPRO_DIR", scratch.join("repros"))
                .output()
                .expect("the command starts");
            let module = std::fs::read(scratch.join(&arguments[1]));
            assert!(
                output.status.success(),
                "{line}\n{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            // SPIR-V's magic number, little-endian.
            let module = module.unwrap_or_else(|e| panic!("{line}\nwrote no module: {e}"));
            assert_eq!(module[..4], [0x03, 0x02, 0x23, 0x07], "{line}");
            ran += 1;
        }
    }
    assert!(ran > 0, "the README shows no `{RUN}...` command");
}
