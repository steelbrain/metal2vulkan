//! What the command refuses before it runs anything. No call here reaches a GPU: each names a selection
//! the command refuses, a case the suite does not hold or no case, where it refuses nothing else.

use std::process::Command;

/// The standard error of the command with `words` and the variable `set`, which it fails with.
fn refusal(words: &[&str], set: Option<&str>) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_conformance"));
    for tool in ["METAL_AS", "METALLIB", "METAL"] {
        command.env_remove(format!("METAL2VULKAN_{tool}"));
    }
    command
        .args(words)
        .envs(set.map(|name| (name, "/a/stand-in")));
    let ran = command.output().expect("the command");
    assert!(!ran.status.success(), "{words:?}");
    String::from_utf8(ran.stderr).expect("text")
}

#[test]
fn record_refuses_other_tools_than_apple_s() {
    let words = ["record", "no-such-case"];
    assert!(refusal(&words, None).contains("the suite holds no case"));
    for name in [
        "METAL2VULKAN_METAL_AS",
        "METAL2VULKAN_METALLIB",
        "METAL2VULKAN_METAL",
    ] {
        let why = refusal(&words, Some(name));
        assert!(why.contains("/a/stand-in") && why.contains(name), "{why}");
        // A check runs with them.
        let why = refusal(&["check", "no-such-case"], Some(name));
        assert!(why.contains("the suite holds no case"), "{why}");
    }
}

#[test]
fn check_refuses_what_it_would_not_do() {
    let no_case = "no-such-case";
    for words in [
        &["check", "--cpu", no_case][..],
        &["check", "--runs", "2", no_case],
        &["check", "--alone", no_case],
    ] {
        let why = refusal(words, None);
        assert!(why.contains("runs each case once on Metal"), "{why}");
    }
    let why = refusal(&["check", "--from", no_case], None);
    assert!(why.contains("no case of the selection"), "{why}");
}

/// One case has no second part.
#[test]
fn a_check_of_no_case_is_no_success() {
    let cases = Command::new(env!("CARGO_BIN_EXE_conformance"))
        .arg("cases")
        .output()
        .expect("the command");
    let cases = String::from_utf8(cases.stdout).expect("text");
    let first = (cases.split_whitespace().next()).expect("a case");
    let why = refusal(&["check", "--part", "2/2", first], None);
    assert!(why.contains("no case is selected"), "{why}");
}
