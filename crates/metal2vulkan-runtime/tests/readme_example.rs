//! The README's example: the code it shows is `examples/add_arrays.rs`, which runs on a device.

/// The README quotes the example, and names the command that runs it.
#[test]
fn the_readme_quotes_the_example() {
    let readme = "crates/metal2vulkan-runtime/README.md";
    metal2vulkan_devtools::quotes::assert_quoted(
        readme,
        "crates/metal2vulkan-runtime/examples/add_arrays.rs",
    );
    let text = std::fs::read_to_string(metal2vulkan_devtools::workspace_dir().join(readme))
        .expect("the README");
    let run = "cargo run -p metal2vulkan-runtime --example add_arrays";
    let commands = metal2vulkan_devtools::quotes::blocks(&text, "sh");
    assert!(
        (commands.iter()).any(|block| block.lines().any(|line| line.trim() == run)),
        "{readme} does not show `{run}`"
    );
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[path = "../examples/add_arrays.rs"]
mod example;

/// The example runs to its end on the device it takes, which checks each element of the sum.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn the_readme_s_example_runs() {
    if let Err(why) = example::main() {
        panic!("examples/add_arrays.rs failed: {why}");
    }
}
