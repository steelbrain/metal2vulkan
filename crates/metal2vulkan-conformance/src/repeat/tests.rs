//! Tests of what a repeated case holds, over answers built by hand: no device and no case.

use super::{Answered, Held, Repeats};
use crate::allowance::{Allowance, Justification, Loosening};
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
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

/// The report of a case that answered each of `answers`, four words, a second apart, on a venue whose
/// driver may lose a colour write of it where `loses` holds.
fn pictures(loses: bool, answers: &[[u32; 4]]) -> Repeats {
    let picture = |words: &[u32; 4]| {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let layout = ByteLayout::buffer(0, bytes.len() as u64, Element::U32);
        let mut sites = Sites::new();
        sites.push(Node::leaf("picture", Observed::bytes(bytes, layout)));
        Answered {
            ours: sites.finish(),
            abort: None,
        }
    };
    let mut held =
        Held::new("one-case", picture(&answers[0]), Vec::new(), Vec::new()).losing(loses);
    for (at, words) in (1..).zip(&answers[1..]) {
        held.observe(Duration::from_secs(at), &picture(words));
    }
    Repeats {
        venue: "stub".to_owned(),
        devices: 1,
        held: vec![held],
    }
}

/// On a venue whose driver loses colour writes now and then, an answer that differs as a lost write
/// does is counted and is no move, the first answer's own loss and one word lost twice too. More such
/// answers than a driver loses, three words of one and any other venue are moves.
#[test]
fn a_colour_write_the_driver_lost_is_counted_and_nothing_else_passes_for_one() {
    const RIGHT: [u32; 4] = [1, 2, 3, 4];
    const LOST: [u32; 4] = [1, 9, 3, 4];
    const ELSEWHERE: [u32; 4] = [1, 2, 9, 4];
    const LAST: [u32; 4] = [1, 2, 3, 9];
    for (answers, lost) in [
        (&[RIGHT, RIGHT, LOST, RIGHT][..], "\n1 lost colour write\n"),
        (
            &[RIGHT, RIGHT, LOST, RIGHT, ELSEWHERE],
            "\n2 lost colour writes\n",
        ),
        (
            &[RIGHT, RIGHT, LOST, RIGHT, LOST],
            "\n2 lost colour writes\n",
        ),
        (&[LOST, RIGHT, RIGHT, RIGHT], "\n1 lost colour write\n"),
        (&[RIGHT, LOST, RIGHT, RIGHT], "\n2 lost colour writes\n"),
    ] {
        let repeats = pictures(true, answers);
        let told = repeats.render();
        assert!(repeats.is_steady(), "{answers:?}: {told}");
        assert!(told.contains(lost), "{answers:?}: {told}");
        assert!(
            told.starts_with("lost colour write: one-case: the device "),
            "{told}"
        );
        assert!(!pictures(false, answers).is_steady(), "{answers:?}");
    }
    for answers in [
        &[RIGHT, RIGHT, LOST, LOST, LOST][..],
        &[RIGHT, LOST, RIGHT, LOST, RIGHT],
        &[RIGHT, RIGHT, LOST, ELSEWHERE, LAST],
        &[RIGHT, RIGHT, [9, 9, 9, 4]],
    ] {
        assert!(!pictures(true, answers).is_steady(), "{answers:?}");
    }
    // One answer in ten may have lost a write, and no more: of thirty, three and not four.
    let thirty = |lost: usize| {
        let mut answers = [RIGHT; 30];
        for at in 1..=lost {
            answers[5 * at] = LOST;
        }
        pictures(true, &answers)
    };
    assert!(thirty(3).is_steady(), "{}", thirty(3).render());
    assert!(!thirty(4).is_steady());
    let told = thirty(4).render();
    assert!(
        told.starts_with("moved: one-case: 4 of 30 answers differ as a lost colour write does"),
        "{told}"
    );

    let steady = pictures(true, &[RIGHT, RIGHT]).render();
    assert!(steady.starts_with("0 lost colour writes\n"), "{steady}");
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
