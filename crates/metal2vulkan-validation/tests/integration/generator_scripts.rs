//! The generators under `scripts/` are held here where nothing else runs them: the lint of the
//! committed device profiles, which rejects one edited by hand, the conformance coverage, each
//! generator's own suite and the lavapipe image's.
//! None needs the network, a device or a pinned tool: the fixture generator's suite brings
//! stand-ins of the compilers it calls.

use std::process::Command;

/// Runs `python3` with `args` from the repository's root and fails with its output where it does.
/// `-I` so the run reads no module beside the caller, `-B` so it leaves no `__pycache__` in the
/// tree it checks.
pub(crate) fn python(args: &[&str]) {
    let run = Command::new("python3")
        .args(["-I", "-B"])
        .args(args)
        .current_dir(metal2vulkan_devtools::workspace_dir())
        .output()
        .unwrap_or_else(|error| panic!("python3 {args:?}: {error}"));
    assert!(
        run.status.success(),
        "python3 {args:?}:\n{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Every committed device profile is what its generator writes, as far as the file alone tells.
#[test]
fn every_committed_device_profile_passes_its_lint() {
    python(&["scripts/regen-device-profiles/check_device_profiles.py"]);
}

/// Each generator's suite passes.
#[test]
fn every_generators_suite_passes() {
    for generator in [
        "regen-air-fixtures",
        "regen-device-profiles",
        "regen-metal-enums",
        "regen-vk-types",
        "regen-vulkan-requirements",
    ] {
        let suite = format!("scripts/{generator}");
        python(&["-m", "unittest", "discover", "-s", &suite]);
    }
}

/// The conformance suite's coverage is what the sources, the recordings and the committed tables
/// derive, with a case or a word for every item, value and function; its derivations' suite passes.
#[test]
fn the_conformance_coverage_is_as_derived() {
    python(&["scripts/conformance-coverage/coverage.py", "--selftest"]);
    python(&["scripts/conformance-coverage/coverage.py", "--check"]);
}

/// The suite of the lavapipe image's test runner passes: a test ended by a signal ends the runner by
/// the same one.
#[test]
fn the_lavapipe_images_suite_passes() {
    python(&["-m", "unittest", "discover", "-s", "scripts/lavapipe-image"]);
}

/// The functions drawn by lot are what their generator draws of the seeds it names.
#[test]
fn the_functions_drawn_by_lot_are_as_drawn() {
    python(&["scripts/drawn-programs/drawn_programs.py", "--check"]);
    python(&["scripts/drawn-programs/threads_together.py", "--check"]);
    python(&["scripts/drawn-programs/simd_flow.py", "--check"]);
    python(&["scripts/drawn-programs/sampled_textures.py", "--check"]);
    python(&["scripts/drawn-programs/specialized_functions.py", "--check"]);
    python(&["scripts/drawn-programs/linked_functions.py", "--check"]);
    python(&["scripts/drawn-programs/argument_graphs.py", "--check"]);
    python(&["scripts/drawn-programs/mesh_payloads.py", "--check"]);
    python(&["scripts/drawn-programs/drawn_pixels.py", "--check"]);
    python(&["scripts/drawn-programs/written_textures.py", "--check"]);
    python(&["scripts/drawn-programs/stage_links.py", "--check"]);
    python(&["scripts/drawn-programs/patch_points.py", "--check"]);
    python(&["scripts/drawn-programs/walked_structures.py", "--check"]);
    python(&["scripts/drawn-programs/drawn_unions.py", "--check"]);
}
