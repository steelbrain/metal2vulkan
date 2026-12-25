//! `.cargo/config.toml` unifies features over the workspace, so a command that turns a crate's
//! features off builds it with all of them on, and says nothing. A step of CI that checks a crate
//! under fewer features must turn the unification off for itself.

use std::fs;

#[test]
fn each_ci_step_that_turns_features_off_sees_them_off() {
    let root = metal2vulkan_devtools::workspace_dir();
    let workflow = fs::read_to_string(root.join(".github/workflows/ci.yml")).unwrap();
    let mut checked = 0;
    for step in workflow.split("\n      - name: ").skip(1) {
        if step.contains("--no-default-features") {
            let name = step.lines().next().unwrap();
            assert!(
                step.contains("\n          CARGO_RESOLVER_FEATURE_UNIFICATION: selected\n"),
                "CI's step \"{name}\" turns features off, and .cargo/config.toml's \
                 feature-unification turns them on again: give the step \
                 CARGO_RESOLVER_FEATURE_UNIFICATION: selected"
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no step of CI turns a crate's features off");
}
