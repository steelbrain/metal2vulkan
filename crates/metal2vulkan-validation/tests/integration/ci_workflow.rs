//! CI's jobs run side by side, each step in the jobs its `if` names (.github/workflows/ci.yml). A
//! part of a suite that no job runs, or a step whose `if` names a job there is none of, leaves tests
//! out with every job green, so these hold the workflow's text to itself.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;

fn workflow() -> String {
    let root = metal2vulkan_devtools::workspace_dir();
    fs::read_to_string(root.join(".github/workflows/ci.yml")).unwrap()
}

/// What stands in `line` behind `key` and ahead of `end`.
fn behind<'a>(line: &'a str, key: &str, end: char) -> Option<&'a str> {
    let (_, rest) = line.split_once(key)?;
    rest.split(end).next().map(str::trim)
}

#[test]
fn every_part_of_a_suite_ci_splits_has_its_job() {
    let mut parts = BTreeMap::<_, Vec<u32>>::new();
    for line in workflow().lines().filter(|line| line.contains(" part: ")) {
        let of = |key| behind(line, key, ',').unwrap_or_else(|| panic!("no {key}in {line}"));
        let suite = [of("os: "), of("suite: "), of(" of: ")].map(str::to_owned);
        let part = of(" part: ").parse().unwrap();
        parts.entry(suite).or_default().push(part);
    }
    assert!(!parts.is_empty(), "CI splits no suite");
    for ([os, suite, of], mut held) in parts {
        held.sort_unstable();
        let all: Vec<u32> = (1..=of.parse().unwrap()).collect();
        assert_eq!(held, all, "the parts CI runs of the suite {suite} on {os}");
    }
}

#[test]
fn every_step_of_ci_for_a_kind_of_job_has_that_job() {
    let workflow = workflow();
    for key in ["suite", "form"] {
        let asked: BTreeSet<_> = (workflow.lines())
            .filter_map(|line| behind(line, &format!("matrix.{key} == '"), '\''))
            .collect();
        let listed: BTreeSet<_> = match key {
            "form" => (workflow.lines())
                .skip_while(|line| *line != "        form:")
                .skip(1)
                .map_while(|line| behind(line, "          - \"", '"'))
                .collect(),
            _ => (workflow.lines())
                .filter_map(|line| behind(line, " suite: ", ','))
                .collect(),
        };
        assert!(!asked.is_empty(), "no step of CI names a job's {key}");
        assert_eq!(
            asked, listed,
            "what CI's steps ask of a job's {key}, and its jobs"
        );
    }
}

#[test]
fn a_step_that_stands_in_several_jobs_of_ci_is_one_text() {
    let workflow = workflow();
    let mut texts = BTreeMap::<&str, String>::new();
    let mut twice = 0;
    for step in workflow.split("\n      - name: ").skip(1) {
        let (name, rest) = step.split_once('\n').unwrap();
        let text: String = (rest.lines())
            .take_while(|line| line.is_empty() || line.starts_with("        "))
            .filter(|line| !line.is_empty() && !line.trim_start().starts_with('#'))
            .flat_map(|line| [line, "\n"])
            .collect();
        if let Some(first) = texts.insert(name, text.clone()) {
            assert_eq!(first, text, "CI's step \"{name}\" differs between its jobs");
            twice += 1;
        }
    }
    assert!(twice > 0, "no step of CI stands in two jobs");
}

/// Apple's compiler is a part of Xcode that not every runner holds, and the test that runs it is red
/// on each source without it. Its step fetches the compiler where it does not run, and says so where
/// that fails.
#[test]
fn the_step_that_runs_apples_compiler_fetches_it_first() {
    let workflow = workflow();
    let mut steps = workflow.split("\n      - ").filter(|step| {
        let test = "a_function_translates_under_every_compiler_setting)";
        step.contains(test)
    });
    let step = steps.next().expect("no step of CI runs the test");
    assert!(steps.next().is_none(), "two steps of CI run the test");
    let places = [
        "xcrun metal --version || xcodebuild -downloadComponent MetalToolchain",
        "xcrun metal --version || { echo \"::error::",
        "cargo nextest run ",
    ]
    .map(|text| {
        step.find(text)
            .unwrap_or_else(|| panic!("no {text} in {step}"))
    });
    assert!(places.is_sorted(), "the step's commands in another order");
}
