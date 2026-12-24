//! Tests of what a repeated case holds, over answers built by hand: no device and no case.

use super::{Answered, Held, Repeats};
use crate::allowance::{Allowance, Justification, Loosening};
use crate::transcript::{Node, Observed, Sites, Value};
use std::time::Duration;

/// An answer whose one site read `counted`.
fn answered(counted: u64) -> Answered {
    let mut sites = Sites::new();
    sites.push(Node::leaf("counted", Observed::value(Value::Uint(counted))));
    Answered {
        ours: sites.finish(),
        abort: None,
    }
}

/// The report of one case that first answered 7 and then each of `later`, a second apart, with
/// `several` the sites its known gaps list several answers at.
fn repeated(later: &[u64], several: &[&str]) -> Repeats {
    let several = several.iter().map(|&site| site.to_owned()).collect();
    let mut held = Held::new("one-case", answered(7), several, Vec::new());
    for (at, &counted) in (1..).zip(later) {
        held.observe(Duration::from_secs(at), &answered(counted));
    }
    Repeats {
        venue: "stub".to_owned(),
        devices: 1,
        held: vec![held],
    }
}

/// One answer that differs among many is flagged with the case, the site and the device's age,
/// though the answers after it are the first's again.
#[test]
fn an_answer_that_moves_once_and_comes_back_is_flagged() {
    let repeats = repeated(&[7, 7, 9, 7], &[]);
    assert!(!repeats.is_steady());
    let told = repeats.render();
    assert!(
        told.contains("moved: one-case: 1 of 5 answers are not its first, the device 3.00 s old"),
        "{told}"
    );
    assert!(told.contains("    case/counted: "), "{told}");
}

/// Answers that are all the first's are steady.
#[test]
fn equal_answers_are_steady() {
    let repeats = repeated(&[7, 7], &[]);
    assert!(repeats.is_steady());
    assert!(repeats.render().contains("0 case(s) moved"));
}

/// A site whose known gaps list several answers is not compared, and any other site still is.
#[test]
fn a_site_of_several_answers_is_not_compared() {
    assert!(repeated(&[9], &["case/counted"]).is_steady());
    assert!(!repeated(&[9], &["case/other"]).is_steady());
}

/// A value the case leaves unchecked may move, and one it only loosens may not: a device is held
/// to its own answer.
#[test]
fn an_unchecked_value_may_move_and_a_loosened_one_may_not() {
    let steady = |loosening| {
        let slug = crate::allowance::accepted_differences()[0].clone();
        let allowed = Allowance::new("case/counted", loosening, Justification::accepted(slug));
        let mut held = Held::new("one-case", answered(7), Vec::new(), vec![allowed]);
        held.observe(Duration::from_secs(1), &answered(9));
        held.moved.is_empty()
    };
    assert!(steady(Loosening::Unchecked));
    assert!(!steady(Loosening::Absolute(5.0)));
}

/// A case whose answers vary by design records more runs than a settled one: its recording is the
/// set of its outcomes.
#[test]
fn a_case_whose_answers_vary_records_more_runs() {
    for case in crate::cases::all() {
        assert!(
            !case.answers_vary() || case.record_runs() > crate::run::RECORD_RUNS,
            "{}",
            case.name()
        );
    }
}
