//! Colour writes a driver loses now and then: the ledger's `loses` rows, and what a replay does where
//! a case differs from Metal on a venue one names.
//!
//! RADV on RDNA3 loses a few of a pass's writes into a colour target it compresses, in about one
//! replay of a hundred of a case that draws targets of a screen's size (the runtime's README, Known
//! gaps of textures). No row of a site and an answer can hold that: the texels move, and most replays
//! answer as Metal does. A row of the word `loses` names the case, the device and the driver's version
//! instead, and the replay judges each difference there:
//!
//! - the case holds no refusal, and at each site that differs it is at most [`MOST_WORDS`] elements of
//!   a byte region that do. The sites are not counted: a lost write stays in its target, so each later
//!   look at the target shows it again;
//! - replayed [`AGAIN`] times more, on the same device in the same process, it answers as Metal at
//!   every site each time;
//! - at most [`MOST_CASES`] cases of the replay come to that.
//!
//! What passes all three is printed as a lost colour write and counted, and does not fail the run; it
//! stays a divergent row in the report. The line says at how many places the case lost one and in how
//! many looks it shows, since two looks of a row that differ at one element are one write seen twice. Anything else is a gap as on every other venue. A fault of
//! ours that only such a device showed, in a word or two and rarely, would pass too, and its line is
//! then its trace, so the count is the report's last line on such a venue, whether or not it is 0.
//!
//! The cases show a picture as sums over its tiles, so a word says that its tile differs and not what
//! its texels held: that they held the clear colour or an older one is not judged.

use crate::diff::DivergenceKind;
use crate::known_gaps::{Expects, KnownGap, LEDGER_FILE};
use crate::replay::{ReplayError, Replayed};
use crate::verdict::Verdict;
use std::collections::BTreeSet;

/// The most elements of one look that a loss may differ in.
pub const MOST_WORDS: usize = 2;

/// The most cases of one replay that may come to a loss.
pub const MOST_CASES: usize = 2;

/// How often a case that may have lost a write is replayed again.
pub const AGAIN: usize = 2;

/// A case that differed from Metal as a lost write does, and answered as Metal each time after.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lost {
    pub case: String,
    /// The device it ran on.
    pub device: String,
    /// At how many places it lost one: the sites of one row of the case that differ first at the same
    /// element are one place, whose later looks show it again.
    pub places: usize,
    /// Each site that differed and how, as the report prints it.
    pub sites: Vec<String>,
}

/// The `loses` row of `ledger` for `row`'s case and venue.
fn of<'a>(row: &Replayed, ledger: &'a [KnownGap]) -> Option<&'a KnownGap> {
    (ledger.iter()).find(|gap| {
        gap.expects == Expects::Loses && gap.case == row.case && gap.covers_venue(&row.venue)
    })
}

/// What `row` lost, where a `loses` row of `ledger` names it and it differs by no more than a lost
/// write does: the case is then replayed again ([`confirmed`]).
pub fn suspected(row: &Replayed, ledger: &[KnownGap]) -> Option<Lost> {
    of(row, ledger)?;
    let Verdict::Divergent { found, refused } = &row.verdict else {
        return None;
    };
    let mut places = BTreeSet::new();
    for divergence in found {
        match &divergence.kind {
            DivergenceKind::Element { count, first, .. } if *count <= MOST_WORDS => {
                let row = divergence.path.split('/').nth(1);
                places.insert((row, first.image, first.row, first.index));
            }
            _ => return None,
        }
    }
    refused.is_empty().then(|| Lost {
        case: row.case.clone(),
        device: row.venue.label(),
        places: places.len(),
        sites: found.iter().map(ToString::to_string).collect(),
    })
}

/// Whether the replays `again` of a suspected case each answered as Metal, at every site.
pub fn confirmed(again: &[Result<Replayed, ReplayError>]) -> bool {
    let as_metal = |replayed: &Result<Replayed, ReplayError>| {
        (replayed.as_ref())
            .is_ok_and(|row| matches!(row.verdict, Verdict::Exact | Verdict::Announced { .. }))
    };
    again.len() == AGAIN && again.iter().all(as_metal)
}

/// The report's last lines where a `loses` row of `ledger` names a case and venue of `rows`: each of
/// `lost`, whether the driver is another version than the rows name, and the count. Empty elsewhere.
pub fn lines(rows: &[Replayed], lost: &[Lost], ledger: &[KnownGap]) -> String {
    let Some((row, gap)) = rows.iter().find_map(|row| Some((row, of(row, ledger)?))) else {
        return String::new();
    };
    let mut out = String::from("\n");
    for Lost {
        case,
        device,
        places,
        sites,
    } in lost
    {
        out.push_str(&format!(
            "lost colour write: {case} on {device}: {}, {}, right in {AGAIN} replays after: {}\n",
            counted(*places, "place"),
            counted(sites.len(), "look"),
            sites.join("; ")
        ));
    }
    if !row.venue.driver.contains(&gap.answer) {
        out.push_str(&format!(
            "{LEDGER_FILE}'s `loses` rows are of {}, and this is {}: see whether it still loses \
             colour writes, and mend or drop the rows\n",
            gap.answer, row.venue.driver
        ));
    }
    if lost.len() > MOST_CASES {
        out.push_str(&format!(
            "more than {MOST_CASES} cases of one replay lost a write, so each fails the run\n"
        ));
    }
    let places = lost.iter().map(|lost| lost.places).sum();
    out.push_str(&format!("{}\n", counted(places, "lost colour write")));
    out
}

/// `count` of `what`, one or more.
fn counted(count: usize, what: &str) -> String {
    let s = if count == 1 { "" } else { "s" };
    format!("{count} {what}{s}")
}
