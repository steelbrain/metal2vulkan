//! A part of the cases replayed another way than the program wrote them (`cut_work`, `moved_blocks`,
//! `second_process`), held against Metal's recordings and the ledger of known gaps as a whole replay
//! is: by [`Report::unexpected`], a colour write its driver lost ([`lost_writes`]) among it.

use crate::known_gaps::{against, Expectation, KnownGap};
use crate::lost_writes::{self, Suspect};
use crate::replay::{ReplayError, Replayed};
use crate::report::Report;

/// What the replays of a part came to.
#[derive(Default)]
pub(crate) struct Part {
    /// What differs, and is no lost colour write.
    wrong: Vec<String>,
    /// The cases that differ as a lost colour write does, a loss or not: how many of them lost one
    /// is known at the part's end alone.
    suspects: Vec<(Replayed, Suspect)>,
}

impl Part {
    /// Something is wrong that no recording tells.
    pub(crate) fn fails(&mut self, why: String) {
        self.wrong.push(why);
    }

    /// Takes what a case was `replayed` to. Where that may be a lost colour write, `again` replays the
    /// case the same way.
    pub(crate) fn takes(
        &mut self,
        replayed: Result<Replayed, ReplayError>,
        ledger: &[KnownGap],
        again: impl FnMut() -> Result<Replayed, ReplayError>,
    ) {
        let row = match replayed {
            Ok(row) => row,
            Err(why) => return self.fails(why.to_string()),
        };
        match lost_writes::judged(&row, ledger, again) {
            Some(suspect) => self.suspects.push((row, suspect)),
            None => (self.wrong).extend(differs(against(&[row], ledger))),
        }
    }

    /// Takes what `more` came to.
    pub(crate) fn extend(&mut self, more: Part) {
        self.wrong.extend(more.wrong);
        self.suspects.extend(more.suspects);
    }

    /// What the part holds that `ledger` does not, and the report's lines of the colour writes lost
    /// with their count, empty where no case differed as one.
    pub(crate) fn came_to(self, ledger: &[KnownGap]) -> (Vec<String>, String) {
        let mut report = Report::new();
        for (row, suspect) in self.suspects {
            report.add(row);
            report.suspect(suspect);
        }
        let mut wrong = self.wrong;
        wrong.extend(differs(report.unexpected(ledger)));
        let lost = lost_writes::lines(report.rows(), report.suspects(), ledger);
        (wrong, lost)
    }

    /// The test fails where the part holds what `ledger` does not. The colour writes lost are printed.
    pub(crate) fn holds(self, ledger: &[KnownGap]) {
        let (wrong, lost) = self.came_to(ledger);
        print!("{lost}");
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}

/// Each of `found`, but for a gap that the case's plain replay has and this one has not, which is
/// printed alone.
fn differs(found: Vec<Expectation>) -> Vec<String> {
    (found.into_iter())
        .filter_map(|found| match &found {
            Expectation::NoLongerHeld { gap, .. } => {
                println!("{}: {found}", gap.case);
                None
            }
            _ => Some(found.to_string()),
        })
        .collect()
}
