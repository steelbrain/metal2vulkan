//! The report over a selection: the verdict counts, and the matrix of case against venue.
//!
//! Errors are counted apart from verdicts. A stale recording is not a verdict, and printing it as
//! one would let it read as coverage.

use crate::compare::{Unfired, Used};
use crate::known_gaps::{against, Expectation, Expects, KnownGap};
use crate::late::Late;
use crate::lost_writes::{Suspect, MOST_CASES};
use crate::replay::{ReplayError, Replayed};
use crate::verdict::Verdict;
use std::collections::{BTreeMap, BTreeSet};

/// A report over a selection of cases and venues.
#[derive(Clone, Debug, Default)]
pub struct Report {
    rows: Vec<Replayed>,
    errors: Vec<ReplayError>,
    /// What the replay holds of each divergent case beyond its transcript, by the case's name
    /// ([`crate::diagnosis::divergent`]), for [`Report::divergences`].
    held: Vec<(String, Vec<String>)>,
    /// The cases that differed as a lost colour write does, a loss or not ([`crate::lost_writes`]).
    suspects: Vec<Suspect>,
    /// The cases whose first run met a translation not made in its time ([`crate::late`]).
    late: Vec<Late>,
}

impl Report {
    /// An empty report.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add what replaying one case on one venue came to.
    pub fn add(&mut self, row: Replayed) {
        self.rows.push(row);
    }

    /// Add a case that could not be replayed.
    pub fn add_error(&mut self, error: ReplayError) {
        self.errors.push(error);
    }

    /// Add either.
    pub fn add_result(&mut self, result: Result<Replayed, ReplayError>) {
        match result {
            Ok(row) => self.add(row),
            Err(error) => self.add_error(error),
        }
    }

    /// Hold `lines`, what the replay holds of the divergent case `case` beyond its transcript
    /// ([`crate::diagnosis::divergent`]), for [`Report::divergences`].
    pub fn hold(&mut self, case: &str, lines: Vec<String>) {
        self.held.push((case.to_owned(), lines));
    }

    /// Add a case that differed as a lost colour write does, replayed again: its divergence stays a
    /// row, and where it was a loss the ledger's reading passes it ([`Report::unexpected`]).
    pub fn suspect(&mut self, suspect: Suspect) {
        self.suspects.push(suspect);
    }

    /// The cases that differed as a lost colour write does, a loss or not.
    pub fn suspects(&self) -> &[Suspect] {
        &self.suspects
    }

    /// What the replay held of each case whose divergence the ledger does not expect (an
    /// [`Expectation::Unlisted`] of [`Expects::Divergent`] in `unexpected`), a block a case in the
    /// order the cases ran; empty where there is none, so a run whose divergences the ledger
    /// expects prints nothing more. A diagnostic: nothing in it is compared or decides the exit.
    pub fn divergences(&self, unexpected: &[Expectation]) -> String {
        let diverged = |case: &str| {
            unexpected.iter().any(|why| {
                matches!(why, Expectation::Unlisted {
                    case: at,
                    expects: Expects::Divergent,
                    ..
                } if at == case)
            })
        };
        let mut out = String::new();
        for (case, lines) in self.held.iter().filter(|(case, _)| diverged(case)) {
            out.push_str(&format!(
                "\n{case} diverged where the ledger expects otherwise; what the replay holds of \
                 it beyond its transcript:\n"
            ));
            for line in lines {
                out.push_str(&format!("  {line}\n"));
            }
        }
        out
    }

    /// Add a case whose first run met a translation not made in its time.
    pub fn late(&mut self, late: Late) {
        self.late.push(late);
    }

    /// The cases whose first run met a translation not made in its time.
    pub fn late_cases(&self) -> &[Late] {
        &self.late
    }

    /// The rows.
    pub fn rows(&self) -> &[Replayed] {
        &self.rows
    }

    /// The cases that could not be replayed.
    pub fn errors(&self) -> &[ReplayError] {
        &self.errors
    }

    /// How many rows hold each verdict, by the verdict's word.
    pub fn counts(&self) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        for row in &self.rows {
            *counts.entry(row.verdict.word()).or_default() += 1;
        }
        counts
    }

    /// What the matrix reads of the cases this venue lacks a feature for (`docs/VALIDATION.md`): a
    /// line naming each, as it names a test that skipped, then their count, a record. Such a row
    /// passes, so a feature the runtime stops offering changes no verdict's standing: the count
    /// against the base's is what tells it, and the names say of which case.
    pub fn lacking_records(&self) -> String {
        let mut out = String::new();
        let mut lacking = 0;
        for row in &self.rows {
            if let Verdict::LacksFeature { needs } = &row.verdict {
                let needs = needs.replace('\n', " ");
                out.push_str(&format!("M2V-SKIPPED conformance/{} {needs}\n", row.case));
                lacking += 1;
            }
        }
        out + &format!("M2V-MATRIX metric conformance/lacks_feature {lacking}\n")
    }

    /// Whether the selection is compliant: no divergence, no refusal, no unrecorded case and no
    /// error. A venue that lacks a feature does not spoil it; a case nobody recorded does.
    pub fn is_compliant(&self) -> bool {
        self.errors.is_empty() && self.rows.iter().all(|row| row.verdict.is_compliant())
    }

    /// How the run's refusals stand against the known-gaps `ledger`: nothing where the refused
    /// set is exactly the ledger's rows over the cases the run selected, and otherwise every way
    /// they differ ([`crate::known_gaps`]).
    ///
    /// This is what the command exits by. It does not touch a verdict: a refusal the ledger
    /// expects is still a `Refused` row in the counts and is still printed in full, because the
    /// ledger's rows are open bugs rather than accepted differences. Neither is a colour write its
    /// driver lost ([`Report::suspect`]), of [`MOST_CASES`] cases at most.
    pub fn unexpected(&self, ledger: &[KnownGap]) -> Vec<Expectation> {
        let mut found = against(&self.rows, ledger);
        let lost = || self.suspects.iter().filter(|suspect| suspect.is_loss());
        if lost().count() <= MOST_CASES {
            found.retain(|why| {
                let lost = |at: &str| lost().any(|lost| lost.case == at);
                !matches!(why, Expectation::Unlisted { case, .. } if lost(case))
            });
        }
        for error in &self.errors {
            found.push(Expectation::NotLedgerable {
                case: "a case that could not be replayed".to_owned(),
                why: error.to_string(),
            });
        }
        found
    }

    /// Every row whose verdict is not one a compliant run may hold, for a test's failure message.
    pub fn failures(&self) -> Vec<&Replayed> {
        self.rows
            .iter()
            .filter(|row| !row.verdict.is_compliant())
            .collect()
    }

    /// How many allowances the selection named, and how many of them no row needed.
    ///
    /// A tolerance that never fires is the suite's blind spot made visible. The up-front check
    /// over a case's allowances cannot catch it — a degrade notice is announced once per device
    /// per kind, so an allowance naming a notice this run did not announce has to be allowed to
    /// stand — which means a case could name a tolerance no venue ever justifies and no run would
    /// say a word. The day one did fire, the row would read "announced, justified" with nobody
    /// having checked whether the tolerance was right.
    ///
    /// It does not fail a run, because an allowance may legitimately be venue-specific. What the
    /// report calls out is the stronger shape: [`Report::unfired_everywhere`].
    pub fn allowance_counts(&self) -> (usize, usize) {
        let named = self.rows.iter().map(|row| row.allowances.named).sum();
        let unfired = self
            .rows
            .iter()
            .map(|row| row.allowances.unfired.len())
            .sum();
        (named, unfired)
    }

    /// The allowances no row of the report needed, by case and path: those that fired on no venue
    /// of this run at all, and what the case named to justify each.
    ///
    /// An allowance that fires on lavapipe and not on MoltenVK is doing its job; one that fires
    /// nowhere is a claim this run cannot vouch for. The key is (case, path, justification),
    /// because the same case may name several tolerances at one site — a notice is announced once
    /// per device per kind, so which of them a run sees depends on what ran before it — and each
    /// is its own claim.
    pub fn unfired_everywhere(&self) -> Vec<(&str, &Unfired)> {
        // A row says only which of its case's allowances went **unused**, so a claim fired on a
        // row where that row compared at all and the claim is absent from its unfired list. A row
        // that compared nothing — a venue that lacks the feature, a case with no answer — settles
        // nothing either way, which is why `named` is read and not just the list's length.
        let fired: BTreeSet<(&str, &str, &str)> = self
            .rows
            .iter()
            .filter(|row| row.allowances.named > 0)
            .flat_map(|row| {
                let unused: BTreeSet<(&str, &str)> = row
                    .allowances
                    .unfired
                    .iter()
                    .map(|claim| (claim.path.as_str(), claim.justified_by.as_str()))
                    .collect();
                self.rows
                    .iter()
                    .filter(move |other| other.case == row.case)
                    .flat_map(|other| &other.allowances.unfired)
                    .filter(move |claim| {
                        !unused.contains(&(claim.path.as_str(), claim.justified_by.as_str()))
                    })
                    .map(move |claim| {
                        (
                            row.case.as_str(),
                            claim.path.as_str(),
                            claim.justified_by.as_str(),
                        )
                    })
            })
            .collect();
        let mut everywhere: Vec<(&str, &Unfired)> = Vec::new();
        for row in &self.rows {
            for claim in &row.allowances.unfired {
                let key = (
                    row.case.as_str(),
                    claim.path.as_str(),
                    claim.justified_by.as_str(),
                );
                let already = everywhere.iter().any(|(case, held)| {
                    (*case, held.path.as_str(), held.justified_by.as_str()) == key
                });
                if !fired.contains(&key) && !already {
                    everywhere.push((row.case.as_str(), claim));
                }
            }
        }
        everywhere
    }

    /// The allowances no row needed **and** no row could justify: the case names a tolerance, no
    /// site of the run differed inside it, and the notice or entry it names did not hold either.
    ///
    /// This is the speculative shape at its plainest, and the one worth a stronger word than the
    /// rest. Nothing in the run connects the tolerance to anything: it is a sentence about a
    /// device that was not here. Two allowances of exactly this shape were written and deleted by
    /// hand in this round, which is why the suite now counts them.
    ///
    /// It is still **reported, not fatal**. A degrade notice fires on the device that needs it, so
    /// a tolerance for a notice no venue of this run announces may be right about another venue;
    /// what the suite can say honestly is that no run has checked it. Making it fatal would
    /// instead force a case to carry only the tolerances this Mac happens to need, which is a
    /// worse rule: it would read as proof of a device nobody tested.
    pub fn unchecked_everywhere(&self) -> Vec<(&str, &Unfired)> {
        self.unfired_everywhere()
            .into_iter()
            .filter(|(case, claim)| {
                // A row that did justify the claim settles it, whether or not it fired there: the
                // notice was announced, so the tolerance is about something that happened.
                self.rows.iter().all(|row| {
                    row.case != *case
                        || row.allowances.unfired.iter().all(|held| {
                            held.path != claim.path
                                || held.justified_by != claim.justified_by
                                || held.why.is_some()
                        })
                })
            })
            .collect()
    }

    /// How many of the report's rows were answered from a chip that is not the oracle's: a carried
    /// measurement taken on a machine this round cannot re-record on.
    pub fn carried_from_another_chip(&self) -> BTreeMap<&str, usize> {
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for row in &self.rows {
            if let Some(chip) = &row.measured_on {
                *counts.entry(chip.as_str()).or_default() += 1;
            }
        }
        counts
    }

    /// Every row that differed inside an allowance, or that the venue could not run.
    ///
    /// These are compliant, and they are still the report's most important lines: the claim under
    /// test is that a difference from Metal is a bug *unless we announced it*, so a run whose
    /// counts are all green while something was loosened has to say what. A reader who cannot see
    /// which field was allowed to differ cannot check that the allowance was the right one.
    pub fn noted(&self) -> Vec<&Replayed> {
        self.rows
            .iter()
            .filter(|row| {
                matches!(
                    row.verdict,
                    Verdict::Announced { .. }
                        | Verdict::MetalNeverReturned { .. }
                        | Verdict::LacksFeature { .. }
                )
            })
            .collect()
    }

    /// The report: the counts, the matrix of case against venue, then everything that was
    /// loosened or could not be run, and then each failure in full.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str("verdicts\n");
        if self.rows.is_empty() {
            out.push_str("  none\n");
        }
        for (word, count) in self.counts() {
            out.push_str(&format!("  {word:<14} {count}\n"));
        }
        if !self.errors.is_empty() {
            out.push_str(&format!("  {:<14} {}\n", "errors", self.errors.len()));
        }
        out.push_str(&self.allowances_section());
        out.push_str(&self.uses_section());
        let carried = self.carried_from_another_chip();
        if !carried.is_empty() {
            out.push_str("\ncarried from another chip\n");
            for (chip, count) in carried {
                out.push_str(&format!(
                    "  {count} row(s) answered from {chip}, which this round cannot re-record on\n"
                ));
            }
        }
        out.push_str(&self.matrix());
        // Every justified difference is printed, not only the failures. A tolerance that is never
        // read is a tolerance nobody is checking, and a refusal that Metal's own API validation
        // justifies must not read as a bare "announced" cell: the owner's rule is that a refusal
        // stays visible.
        for row in &self.rows {
            if let Verdict::Announced { fields } = &row.verdict {
                out.push_str(&format!(
                    "\n{} on {} differed, justified\n",
                    row.case, row.venue
                ));
                for field in fields {
                    out.push_str(&format!("  {field}\n"));
                }
            }
        }
        for error in &self.errors {
            out.push_str(&format!("\nerror: {error}\n"));
        }
        for row in self.noted() {
            out.push_str(&format!(
                "\n{} on {}: {}\n",
                row.case, row.venue, row.verdict
            ));
        }
        for row in self.failures() {
            out.push_str(&format!(
                "\n{} on {}: {}\n",
                row.case, row.venue, row.verdict
            ));
            let native = native_notes_announced(row);
            if !native.is_empty() {
                out.push_str(&format!(
                    "  the device's native notes this case announced: {}\n",
                    native.join(", ")
                ));
            }
        }
        out
    }

    /// What the selection's allowances did: the counts, what each justification went unused for,
    /// and the per-case tally.
    ///
    /// The whole point of the section is that an allowance which never fires is otherwise
    /// invisible, so it is written to be read: the totals first, then one line per justification
    /// rather than one per site, because 575 sites naming eleven notices is eleven facts and not
    /// 575.
    pub fn allowances_section(&self) -> String {
        let (named, unfired) = self.allowance_counts();
        if named == 0 {
            return String::new();
        }
        let mut out = format!(
            "\nallowances: {named} named, {} fired, {unfired} never fired\n",
            named - unfired
        );
        let everywhere = self.unfired_everywhere();
        if everywhere.is_empty() {
            out.push_str("  every allowance named fired on some venue of this run\n");
            return out;
        }
        let unchecked = self.unchecked_everywhere();
        out.push_str(&format!(
            "  {} of them fired on no venue of this run, and of those {} name nothing this run \
             justifies either, so no run of this suite has checked them:\n",
            everywhere.len(),
            unchecked.len()
        ));
        // One line per justification: eleven notices named by sixty cases is eleven claims.
        let mut by_justification: BTreeMap<&str, (usize, &str, &str)> = BTreeMap::new();
        for (case, claim) in &unchecked {
            let held = by_justification
                .entry(claim.justified_by.as_str())
                .or_insert((0, case, claim.path.as_str()));
            held.0 += 1;
        }
        for (justification, (count, case, path)) in &by_justification {
            out.push_str(&format!(
                "    {justification}: {count} site(s), first {case} at {path}\n"
            ));
        }
        let justified = everywhere.len() - unchecked.len();
        if justified > 0 {
            out.push_str(&format!(
                "  the other {justified} name something the run did justify — the device \
                 announced the notice, for another case's work — so they are tolerances this run \
                 did not need rather than claims nothing stands behind\n"
            ));
        }
        out
    }

    /// What each row used of its case's allowances, a line a row: those of one bound and one
    /// justification together, how many of them the run needed, and the largest difference they let
    /// through in the bound's own measure; where it needed none, the first one's path. A bound every
    /// venue stays far under, or never needs, is wider than its case has a reason for.
    pub fn uses_section(&self) -> String {
        let mut out = String::new();
        for row in &self.rows {
            let mut groups: Vec<(String, Vec<&Used>)> = Vec::new();
            for used in &row.allowances.used {
                let words = format!("{} by {}", used.how.describe(), used.justified_by);
                match groups.iter_mut().find(|(held, _)| *held == words) {
                    Some((_, held)) => held.push(used),
                    None => groups.push((words, vec![used])),
                }
            }
            if groups.is_empty() {
                continue;
            }
            let groups: Vec<String> = (groups.into_iter())
                .map(|(words, held)| {
                    let used = held.iter().filter(|used| used.count > 0);
                    let count = used.clone().count();
                    let largest = used.filter_map(|used| used.largest).reduce(f64::max);
                    let most = match largest {
                        Some(largest) => format!(", at most {largest}"),
                        None if count == 0 => format!(", the first at {}", held[0].path),
                        None => String::new(),
                    };
                    format!("{words}: {count} of {} used{most}", held.len())
                })
                .collect();
            let device = &row.venue.device;
            out.push_str(&format!(
                "allowed: {} on {device}: {}\n",
                row.case,
                groups.join("; ")
            ));
        }
        out
    }

    /// The matrix of case against venue, one row per case and one column per venue.
    pub fn matrix(&self) -> String {
        let venues: BTreeSet<String> = self.rows.iter().map(|row| row.venue.label()).collect();
        let cases: BTreeSet<&str> = self.rows.iter().map(|row| row.case.as_str()).collect();
        if venues.is_empty() {
            return String::new();
        }
        let mut cells: BTreeMap<(&str, String), &'static str> = BTreeMap::new();
        for row in &self.rows {
            cells.insert((row.case.as_str(), row.venue.label()), row.verdict.word());
        }
        let case_width = cases
            .iter()
            .map(|case| case.len())
            .max()
            .unwrap_or(4)
            .max(4);
        let widths: Vec<usize> = venues
            .iter()
            .map(|venue| venue.len().max("never-returned".len()))
            .collect();
        let mut out = String::from("\nmatrix\n");
        out.push_str(&format!("  {:<case_width$}", "case"));
        for (venue, width) in venues.iter().zip(&widths) {
            out.push_str(&format!("  {venue:<width$}"));
        }
        out.push('\n');
        for case in &cases {
            out.push_str(&format!("  {case:<case_width$}"));
            for (venue, width) in venues.iter().zip(&widths) {
                let cell = cells.get(&(case, venue.clone())).copied().unwrap_or("-");
                out.push_str(&format!("  {cell:<width$}"));
            }
            out.push('\n');
        }
        out
    }
}

/// The device's native notes ([`crate::replay::NATIVE_NOTES`]) `row`'s own run announced, by code.
///
/// The suite declares them for every case and they loosen no value, so a value the device's
/// native answer moves is a `known-gaps-rt.tsv` row whose words name the note that records it. That
/// row's claim is only as good as the note having fired, and nothing else in the report says so:
/// a declared note never reads as a difference. Printed under each failing row, it is the
/// evidence a row needs that the note fired in the case it describes, on the venue it is scoped
/// to; a note fires at each occurrence under the suite's device options, so the case's own run
/// is the one that announced it.
fn native_notes_announced(row: &Replayed) -> Vec<String> {
    row.ours
        .announced_notices()
        .into_keys()
        .filter(|code| {
            crate::replay::NATIVE_NOTES
                .iter()
                .any(|kind| kind.code() == code)
        })
        .collect()
}
