//! The consumer guide's example: `examples/api_preview.rs` runs, and every code block of
//! `docs/API.md` is quoted from it, so the guide's code compiles and runs in the gate.

#[path = "../examples/api_preview.rs"]
mod example;

/// The example runs to completion on the committed profiles.
#[test]
fn the_api_preview_example_runs() {
    if let Err(e) = example::main() {
        panic!("examples/api_preview.rs failed: {e}");
    }
}

/// Every ```` ```rust ```` block of `docs/API.md` is quoted from the example.
#[test]
fn the_guide_quotes_the_example() {
    metal2vulkan_devtools::quotes::assert_quoted(
        "docs/API.md",
        "crates/metal2vulkan/examples/api_preview.rs",
    );
}
