//! The local gate runs every step of `.github/workflows/ci.yml` that executes on a device, where CI
//! runs it: in the lavapipe image. CI's device steps are the steps whose commands call
//! `scripts/lavapipe-image/lavapipe-image`. `scripts/linux-gate` runs them on its host through
//! `scripts/linux-gate-ci-device`, by the same names and in the same order, once
//! `scripts/linux-gate-ci` has passed in its container, and that container runs none of them: its
//! own Mesa is not the one the conformance ledger's llvmpipe rows hold on. A device step added to
//! ci.yml and not to the gate, or run in the gate's container instead, fails here.

use std::fs;

/// The command every device step of ci.yml runs.
const IMAGE: &str = "scripts/lavapipe-image/lavapipe-image";

/// The names of the steps in the workflow `text` whose commands (lines that are not comments)
/// call [`IMAGE`], in order. A step starts at its `- name:` line, at the steps' indentation.
fn ci_device_steps(text: &str) -> Vec<String> {
    let mut steps: Vec<(String, bool)> = Vec::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("      - name: ") {
            steps.push((name.trim().to_string(), false));
        } else if let Some((_, device)) = steps.last_mut() {
            let code = line.trim_start();
            if !code.starts_with('#') && code.contains(IMAGE) {
                *device = true;
            }
        }
    }
    (steps.into_iter())
        .filter_map(|(name, device)| device.then_some(name))
        .collect()
}

/// The names the gate script `text` gives its `step` calls (`step "NAME" ...`), in order.
fn gate_steps(text: &str) -> Vec<String> {
    (text.lines())
        .filter_map(|line| line.trim_start().strip_prefix("step \""))
        .filter_map(|rest| rest.split_once('"').map(|(name, _)| name.to_string()))
        .collect()
}

#[test]
fn the_parsers_read_steps_by_their_names() {
    let workflow = "jobs:\n  test:\n    steps:\n      - name: Format\n        run: cargo fmt\n\n      \
        # scripts/lavapipe-image/lavapipe-image in a comment\n      - name: Build the image\n        \
        run: scripts/lavapipe-image/lavapipe-image ensure\n      - name: Replay\n        run: |\n          \
        cargo build\n          scripts/lavapipe-image/lavapipe-image replay x\n";
    assert_eq!(ci_device_steps(workflow), ["Build the image", "Replay"]);
    let script = "step \"Format\" cargo fmt --all -- --check\nstep() {\n    step \"Clippy (all)\" \\\n        cargo clippy\n# step \"Gone\" x\n";
    assert_eq!(gate_steps(script), ["Format", "Clippy (all)"]);
}

#[test]
fn the_gate_runs_every_device_step_of_ci_in_the_lavapipe_image() {
    let root = metal2vulkan_devtools::workspace_dir();
    let workflow = fs::read_to_string(root.join(".github/workflows/ci.yml")).expect("ci.yml");
    let ci = ci_device_steps(&workflow);
    assert!(
        !ci.is_empty(),
        "ci.yml has no step that calls {IMAGE}: the parse is looking in the wrong place"
    );
    // A script that is missing has no steps, and the assertion below names every step it lacks.
    let script = |name: &str| fs::read_to_string(root.join(name)).unwrap_or_default();
    let on_host = gate_steps(&script("scripts/linux-gate-ci-device"));
    let in_container = gate_steps(&script("scripts/linux-gate-ci"));
    let missing: Vec<&String> = ci.iter().filter(|name| !on_host.contains(name)).collect();
    let misplaced: Vec<&String> = ci
        .iter()
        .filter(|name| in_container.contains(name))
        .collect();
    assert!(
        on_host == ci && misplaced.is_empty(),
        "ci.yml's device steps, in order: {ci:#?}\nscripts/linux-gate-ci-device's steps: \
         {on_host:#?}\nmissing from it: {missing:#?}\nrun in linux-gate's container instead of the \
         lavapipe image: {misplaced:#?}"
    );
}
