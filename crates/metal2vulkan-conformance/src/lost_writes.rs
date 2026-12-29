//! Colour writes a driver loses now and then: the ledger's `loses` rows, and what a replay does where
//! a case differs from Metal on a venue one names.
//!
//! RADV on RDNA3 loses a few of a pass's writes into a colour target it compresses, in about one
//! replay of a hundred of a case that draws targets of a screen's size (the runtime's README, Known
//! gaps of textures). No row of a site and an answer can hold that: the texels move, and most replays
//! answer as Metal does. A row of the word `loses` names the case, the device and the driver's version
//! instead, and the replay judges each difference there. A loss moves and a fault of ours repeats, so
//! a [`Suspect`] is a loss where all of this holds:
//!
//! - the case holds no refusal, and at each site that differs it is at most [`MOST_WORDS`] elements of
//!   a byte region that do. The sites are not counted: a lost write stays in its target, so each later
//!   look at the target shows it again;
//! - replayed [`AGAIN`] times more, on the same device in the same process, it answers as Metal at
//!   every site at least [`RIGHT`] times;
//! - each other replay of those differs as the first point says, at elements no replay before it
//!   differed at. One that repeats an element, in any look of the row, or differs in another shape
//!   ends the judgement at once;
//! - at most [`MOST_CASES`] cases of the replay come to that.
//!
//! What passes is printed as a lost colour write and counted, and does not fail the run; it stays a
//! divergent row in the report. The line says at how many places the case lost one and in how many
//! looks it shows, since two looks of a row that differ at one element are one write seen twice.
//! Anything else is a gap as on every other venue, and a line says what each replay after the first
//! answered, each element with both values, so that the log alone tells a second loss from a fault.
//!
//! A fault of ours that only such a device showed, in a word or two, never at one element twice and
//! not in every replay, would pass too, as would one that hits an element half the time where the
//! [`AGAIN`] replays after all miss it, one time in sixteen. Its line is then its trace, so the count
//! is the report's last line on such a venue, whether or not it is 0.
//!
//! `conformance repeat` reads the same rows: it holds a case against its own first answer, some tens
//! of times on one device, and one in [`ONE_IN`] of those answers, or two of fewer, may differ as the
//! first point says. Over so many answers an element may differ twice: the driver loses some writes
//! rather than others, and on an RX 7900 XTX the same few words of `large-stencil-counted-up` came
//! back again and again, each with the value it had before.
//!
//! The cases show a picture as sums over its tiles, so a word says that its tile differs and not what
//! its texels held: that they held the clear colour or an older one is not judged.

use crate::case::Venue;
use crate::diff::{Divergence, DivergenceKind, ElementAt};
use crate::known_gaps::{Expects, KnownGap, LEDGER_FILE};
use crate::replay::{ReplayError, Replayed};
use crate::verdict::Verdict;
use std::collections::BTreeSet;

/// The most elements of one look that a loss may differ in. A divergence names its first and its
/// last element, which are all of so few.
pub const MOST_WORDS: usize = 2;

/// The most cases of one replay that may come to a loss.
pub const MOST_CASES: usize = 2;

/// Of how many answers of a case repeated on one device one may have lost a write. With eight devices
/// at work an RX 7900 XTX lost one in some 130 answers, and one in 19 of a case at worst.
pub const ONE_IN: usize = 10;

/// How often a case that may have lost a write is replayed again, unless a replay ends the judgement.
pub const AGAIN: usize = 4;

/// The fewest of those replays that answer as Metal where it was a loss.
pub const RIGHT: usize = 2;

/// The most sites a line names of one replay.
const MOST_SHOWN: usize = 6;

/// An element of a case's row: the row, then the element's image, row and index. The looks of a row
/// that differ at one element are one place.
type Place = (Option<String>, u32, u32, u32);

/// A case that differed from Metal as a lost write does, and what the replays after it answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Suspect {
    pub case: String,
    /// The device it ran on.
    pub device: String,
    /// At how many places it lost one: the sites of one row of the case that differ first at the same
    /// element are one place, whose later looks show it again.
    pub places: usize,
    /// In how many looks the first replay differed.
    pub looks: usize,
    /// What the first replay answered where it differs from Metal.
    pub first: String,
    /// What each replay after it answered, in order.
    pub again: Vec<String>,
    /// The places any replay differed at.
    differed: BTreeSet<Place>,
    /// How many of the replays after the first answered as Metal.
    right: usize,
    /// What told a later replay's answer from a loss.
    fault: Option<&'static str>,
}

impl Suspect {
    /// Whether another replay is asked for.
    pub fn is_open(&self) -> bool {
        self.fault.is_none() && self.again.len() < AGAIN
    }

    /// Take what the next replay of the case answered.
    pub fn answered(&mut self, replayed: &Result<Replayed, ReplayError>) {
        let row = match replayed {
            Ok(row) => row,
            Err(why) => {
                self.again.push(why.to_string());
                self.fault = Some("a later replay did not answer");
                return;
            }
        };
        if matches!(row.verdict, Verdict::Exact | Verdict::Announced { .. }) {
            self.right += 1;
            self.again.push("as Metal".to_owned());
            return;
        }
        self.again.push(shown(&row.verdict));
        match differed(&row.verdict) {
            None => self.fault = Some("a later replay differs as no lost write does"),
            Some(found) if !found.is_disjoint(&self.differed) => {
                self.fault = Some("a later replay differs at an element that differed before");
            }
            Some(found) => self.differed.extend(found),
        }
    }

    /// Whether the case lost a write: every replay was asked for, and what they answered is a loss's.
    pub fn is_loss(&self) -> bool {
        self.fault.is_none() && self.again.len() == AGAIN && self.right >= RIGHT
    }

    /// The report's line of it.
    fn line(&self) -> String {
        let answers: Vec<_> = (self.again.iter().enumerate())
            .map(|(at, answer)| format!("replay {} after it: {answer}", at + 1))
            .collect();
        let (case, device, first) = (&self.case, &self.device, &self.first);
        let answers = answers.join(" | ");
        if self.is_loss() {
            let (places, looks) = (counted(self.places, "place"), counted(self.looks, "look"));
            let right = self.right;
            return format!(
                "lost colour write: {case} on {device}: {places}, {looks}, right in {right} of \
                 {AGAIN} replays after: {first} | {answers}\n"
            );
        }
        let why = self
            .fault
            .unwrap_or("too few later replays answer as Metal");
        format!("not a lost colour write: {case} on {device}: {why}: {first} | {answers}\n")
    }
}

/// The elements `divergence` differs at that it names, its first and its last.
fn elements(divergence: &Divergence) -> Vec<&ElementAt> {
    match &divergence.kind {
        DivergenceKind::Element { first, last, .. } if first == last => vec![first],
        DivergenceKind::Element { first, last, .. } => vec![first, last],
        _ => Vec::new(),
    }
}

/// The place of `element` of `divergence`.
fn place(divergence: &Divergence, element: &ElementAt) -> Place {
    let row = divergence.path.split('/').nth(1).map(str::to_owned);
    (row, element.image, element.row, element.index)
}

/// Every place `verdict` differs from Metal at, where it differs by no more than a lost write does.
fn differed(verdict: &Verdict) -> Option<BTreeSet<Place>> {
    let Verdict::Divergent { found, refused } = verdict else {
        return None;
    };
    (refused.is_empty() && few(found)).then(|| {
        (found.iter())
            .flat_map(|divergence| {
                (elements(divergence).into_iter()).map(|element| place(divergence, element))
            })
            .collect()
    })
}

/// Whether each of `found` differs by no more than a lost write does.
pub(crate) fn few(found: &[Divergence]) -> bool {
    (found.iter()).all(|divergence| matches!(&divergence.kind, DivergenceKind::Element { count, .. } if *count <= MOST_WORDS))
}

/// What `verdict` answered, in one line: each site that differs, and the elements it names with both
/// values.
fn shown(verdict: &Verdict) -> String {
    let Verdict::Divergent { found, refused } = verdict else {
        return verdict.to_string().replace('\n', " ");
    };
    let mut sites: Vec<_> = (found.iter())
        .map(|divergence| match &divergence.kind {
            DivergenceKind::Element { count, .. } => {
                let named = elements(divergence).into_iter().map(ToString::to_string);
                let (count, named) = (counted(*count, "element"), named.collect::<Vec<_>>());
                format!("{}: {count}: {}", divergence.path, named.join(", "))
            }
            _ => divergence.to_string(),
        })
        .chain(refused.iter().map(|site| format!("refused {site}")))
        .collect();
    let more = sites.len().saturating_sub(MOST_SHOWN);
    sites.truncate(MOST_SHOWN);
    if more > 0 {
        sites.push(format!("and {}", counted(more, "more site")));
    }
    sites.join("; ")
}

/// The `loses` row of `ledger` for `row`'s case and venue.
fn of<'a>(row: &Replayed, ledger: &'a [KnownGap]) -> Option<&'a KnownGap> {
    names(&row.case, &row.venue, ledger)
}

/// The `loses` row of `ledger` for `case` on `venue`.
pub(crate) fn names<'a>(case: &str, venue: &Venue, ledger: &'a [KnownGap]) -> Option<&'a KnownGap> {
    (ledger.iter())
        .find(|gap| gap.expects == Expects::Loses && gap.case == case && gap.covers_venue(venue))
}

/// What `row` may have lost, where a `loses` row of `ledger` names it and it differs by no more than
/// a lost write does: the case is then replayed again, while the suspect [is open](Suspect::is_open).
pub fn suspected(row: &Replayed, ledger: &[KnownGap]) -> Option<Suspect> {
    of(row, ledger)?;
    let differed = differed(&row.verdict)?;
    let Verdict::Divergent { found, .. } = &row.verdict else {
        return None;
    };
    let firsts: BTreeSet<_> = (found.iter())
        .filter_map(|divergence| Some(place(divergence, elements(divergence).first()?)))
        .collect();
    Some(Suspect {
        case: row.case.clone(),
        device: row.venue.label(),
        places: firsts.len(),
        looks: found.len(),
        first: shown(&row.verdict),
        again: Vec::new(),
        differed,
        right: 0,
        fault: None,
    })
}

/// What `row` lost, or did not, where it is [`suspected`]: `again` replays the case while
/// another replay is asked for, and each answer goes to the standard error stream whole.
pub fn judged(
    row: &Replayed,
    ledger: &[KnownGap],
    mut again: impl FnMut() -> Result<Replayed, ReplayError>,
) -> Option<Suspect> {
    let mut suspect = suspected(row, ledger)?;
    while suspect.is_open() {
        eprintln!("replaying {} again", suspect.case);
        let replayed = again();
        match &replayed {
            Ok(row) => eprintln!("{} again: {}", suspect.case, row.verdict),
            Err(why) => eprintln!("{} again: {why}", suspect.case),
        }
        suspect.answered(&replayed);
    }
    Some(suspect)
}

/// The report's last lines where a `loses` row of `ledger` names a case and venue of `rows`: each of
/// `suspects`, a loss or not, whether the driver is another version than the rows name, and the count
/// of the writes lost. Empty elsewhere.
pub fn lines(rows: &[Replayed], suspects: &[Suspect], ledger: &[KnownGap]) -> String {
    let Some((row, gap)) = rows.iter().find_map(|row| Some((row, of(row, ledger)?))) else {
        return String::new();
    };
    let mut out = String::from("\n");
    for suspect in suspects {
        out.push_str(&suspect.line());
    }
    if !row.venue.driver.contains(&gap.answer) {
        out.push_str(&format!(
            "{LEDGER_FILE}'s `loses` rows are of {}, and this is {}: see whether it still loses \
             colour writes, and mend or drop the rows\n",
            gap.answer, row.venue.driver
        ));
    }
    let lost = || suspects.iter().filter(|suspect| suspect.is_loss());
    if lost().count() > MOST_CASES {
        out.push_str(&format!(
            "more than {MOST_CASES} cases of one replay lost a write, so each fails the run\n"
        ));
    }
    let places = lost().map(|suspect| suspect.places).sum();
    out.push_str(&format!("{}\n", counted(places, "lost colour write")));
    out
}

/// `count` of `what`, one or more.
pub(crate) fn counted(count: usize, what: &str) -> String {
    let s = if count == 1 { "" } else { "s" };
    format!("{count} {what}{s}")
}
