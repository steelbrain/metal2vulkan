//! Every recorded case replayed in a second process, over the cache directory a first one filled.
//!
//! A Metal program that runs again finds its pipelines compiled, and answers as it did the first
//! time. The runtime keeps lowerings, render records and pipeline cache data in a directory
//! (`DeviceOptions::pipeline_cache_dir`), so a case's second run takes them from files another
//! process wrote. Each test replays its part of the cases on a device over an empty directory, then
//! starts itself again over the same one, and both runs are compared with Metal's recordings and the
//! ledger of known gaps. The second lowers nothing the first kept: a run that read nothing from the
//! directory fails.

use crate::cut_work::{cases_of, named, PARTS, VENUE};
use crate::known_gaps::{self, KnownGap};
use crate::part::Part;
use crate::replay::replay;
use crate::rt_side::{RtDevice, RtSide};
use std::path::Path;

/// Names the directory to a test's second process.
const DIRECTORY: &str = "M2V_CONFORMANCE_SECOND_PROCESS";

/// Replays the cases of the part `part` on a device over `directory`: how many lowerings
/// it took from there, and what the replays came to.
fn replayed_over(directory: &Path, part: usize, ledger: &[KnownGap]) -> (u64, Part) {
    let device = RtDevice::open_over(VENUE, Some(directory)).unwrap_or_else(|why| panic!("{why}"));
    let mut held = Part::default();
    for (_, case) in cases_of(part, ledger, &device) {
        let replayed = || replay(case.as_ref(), &mut RtSide::new(&device));
        held.takes(replayed(), ledger, replayed);
    }
    let metrics = device.device().counters().metrics();
    println!(
        "part {part}: {} lowerings made, {} read",
        metrics.translations, metrics.translations_loaded
    );
    (metrics.translations_loaded, held)
}

/// The test `name`, of `part`, in its first process or its second.
fn twice(name: &str, part: usize) {
    let ledger = known_gaps::ledger().unwrap_or_else(|why| panic!("{why}"));
    if let Some(directory) = std::env::var_os(DIRECTORY) {
        let (read, held) = replayed_over(Path::new(&directory), part, &ledger);
        held.holds(&ledger);
        assert!(
            read != 0 || named().is_some(),
            "nothing came from the directory"
        );
        return;
    }
    let directory = std::env::temp_dir().join(format!("m2v-second-{}-{part}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("a directory");
    let (_, first) = replayed_over(&directory, part, &ledger);
    let second = std::process::Command::new(std::env::current_exe().expect("this test"))
        .args([&format!("second_process::{name}"), "--exact", "--nocapture"])
        .env(DIRECTORY, &directory)
        .output()
        .expect("a second process");
    std::fs::remove_dir_all(&directory).expect("the directory's removal");
    println!("{}", String::from_utf8_lossy(&second.stdout));
    first.holds(&ledger);
    assert!(
        second.status.success(),
        "the second process: {}",
        String::from_utf8_lossy(&second.stderr)
    );
}

/// A test of each part of the cases.
macro_rules! parts {
    ($($part:ident = $at:expr),+) => {
        $(#[test]
        fn $part() {
            twice(stringify!($part), $at);
        })+

        #[test]
        fn every_part_has_a_test() {
            assert_eq!([$($at),+], std::array::from_fn::<usize, PARTS, _>(|at| at));
        }
    };
}

parts!(
    each_case_answers_as_metal_from_the_cache_of_another_process_0 = 0,
    each_case_answers_as_metal_from_the_cache_of_another_process_1 = 1,
    each_case_answers_as_metal_from_the_cache_of_another_process_2 = 2,
    each_case_answers_as_metal_from_the_cache_of_another_process_3 = 3,
    each_case_answers_as_metal_from_the_cache_of_another_process_4 = 4,
    each_case_answers_as_metal_from_the_cache_of_another_process_5 = 5,
    each_case_answers_as_metal_from_the_cache_of_another_process_6 = 6,
    each_case_answers_as_metal_from_the_cache_of_another_process_7 = 7,
    each_case_answers_as_metal_from_the_cache_of_another_process_8 = 8,
    each_case_answers_as_metal_from_the_cache_of_another_process_9 = 9,
    each_case_answers_as_metal_from_the_cache_of_another_process_10 = 10,
    each_case_answers_as_metal_from_the_cache_of_another_process_11 = 11,
    each_case_answers_as_metal_from_the_cache_of_another_process_12 = 12,
    each_case_answers_as_metal_from_the_cache_of_another_process_13 = 13,
    each_case_answers_as_metal_from_the_cache_of_another_process_14 = 14,
    each_case_answers_as_metal_from_the_cache_of_another_process_15 = 15
);
