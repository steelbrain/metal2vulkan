//! The sites the pinned lavapipe cannot run for want of a device feature, held to a list.
//!
//! A site whose typed error names capabilities a device could enable is the venue's gap and not
//! ours ([`crate::compare::DeviceGap`]), so the row stays compliant and no ledger row is written.
//! That leaves one thing unsaid: a change that turns a compared site into such a one compares
//! nothing there and stays green. So one venue's sites are written down: the lavapipe of the
//! ledger's `# llvmpipe:` line, whose features move only when that pin does.
//!
//! - **A site the list does not name fails the run** ([`Surprise::New`]): it was compared before,
//!   or the case is new and compares nothing there on this venue.
//! - **A listed site that lacks nothing now fails it too** ([`Surprise::Gone`]), so the list says
//!   what is true.
//!
//! Every other venue's differences are the driver's own and move with it: the report prints each
//! row's as ever, and nothing is held.
//!
//! What a row lacks is a feature, a property, a format or a limit Vulkan states. A bound of our own
//! is no such thing, and a refusal by one is ours ([`crate::verdict::device_gap_of`]).

use crate::case::{lacks_recorded, Venue};
use crate::known_gaps::llvmpipe_pin;
use crate::replay::Replayed;
use crate::transcript::{Node, Transcript};
use std::collections::{BTreeMap, BTreeSet};

/// The committed list, compiled in as the ledger is.
const LIST: &str = include_str!("../lacked-features-llvmpipe.tsv");

/// The list's file, as a report names it.
pub const LIST_FILE: &str = "lacked-features-llvmpipe.tsv";

/// The vector width lavapipe takes on a host of its own choosing: its subgroup's lanes, and so what
/// it lacks of a wider one, follow from it.
const WIDTH: &str = "256 bits";

/// A site of a case that lacks something on the venue.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Lacking {
    pub case: String,
    /// The site, as node names from the root.
    pub site: String,
    /// What the venue lacks there, as [`crate::verdict::device_gap_of`] words it.
    pub needs: String,
}

impl std::fmt::Display for Lacking {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "{}\t{}\t{}", self.case, self.site, self.needs)
    }
}

/// How a run differs from the list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Surprise {
    /// A site lacks what the list does not say it lacks.
    New(Lacking),
    /// A listed site of a case the run held lacks nothing, or something else.
    Gone(Lacking),
}

impl std::fmt::Display for Surprise {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Surprise::New(at) => write!(
                out,
                "{} compares nothing at {}: the venue lacks {}. Where the site was compared \
                 before, the change took that away; else add the row to {LIST_FILE}:\n{at}",
                at.case, at.site, at.needs
            ),
            Surprise::Gone(at) => write!(
                out,
                "{} no longer lacks this at {}: take the row out of {LIST_FILE}:\n{at}",
                at.case, at.site
            ),
        }
    }
}

/// The committed list's rows.
pub fn listed() -> Result<Vec<Lacking>, String> {
    parse(LIST)
}

/// The rows of `text`: a case, a site and what the venue lacks there, by tabs. A line that starts
/// with `#` is a comment.
fn parse(text: &str) -> Result<Vec<Lacking>, String> {
    let mut rows = Vec::new();
    for (at, line) in (1..).zip(text.lines()) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        let [case, site, needs] = fields[..] else {
            return Err(format!(
                "{LIST_FILE} line {at}: a row is a case, a site and what the venue lacks, by tabs"
            ));
        };
        rows.push(Lacking {
            case: case.to_owned(),
            site: site.to_owned(),
            needs: needs.to_owned(),
        });
    }
    if !rows.is_sorted() {
        return Err(format!("{LIST_FILE}: the rows are not in order"));
    }
    Ok(rows)
}

/// Whether the list holds `venue`: the runtime on the pinned lavapipe, whole, at its own width.
fn holds(venue: &Venue) -> Result<bool, String> {
    let name = venue.to_string();
    let pin = llvmpipe_pin()?;
    Ok(!name.contains("runtime without ")
        && [&pin.mesa, &pin.llvm, WIDTH]
            .iter()
            .all(|part| name.contains(*part)))
}

/// Every site of `ours` that lacks something, with what.
fn sites(ours: &Transcript) -> BTreeMap<String, String> {
    fn walk(parent: &str, node: &Node, found: &mut BTreeMap<String, String>) {
        let path = match parent {
            "" => node.name.to_string(),
            _ => format!("{parent}/{}", node.name),
        };
        if let Some(needs) = lacks_recorded(&node.observed.value) {
            found.insert(path.clone(), needs.to_owned());
        }
        for child in &node.children {
            walk(&path, child, found);
        }
    }
    let mut found: BTreeMap<String, String> = ours.device_gaps.iter().cloned().collect();
    walk("", &ours.root, &mut found);
    found
}

/// How `rows` stand against `listed`: nothing on a venue the list does not hold.
pub fn against(rows: &[Replayed], listed: &[Lacking]) -> Result<Vec<Surprise>, String> {
    let mut held = BTreeSet::new();
    let mut now = BTreeSet::new();
    for row in rows {
        if !holds(&row.venue)? {
            continue;
        }
        held.insert(row.case.as_str());
        now.extend(sites(&row.ours).into_iter().map(|(site, needs)| Lacking {
            case: row.case.clone(),
            site,
            needs: needs.replace(['\n', '\t'], " "),
        }));
    }
    let new = (now.iter().filter(|at| !listed.contains(at))).map(|at| Surprise::New(at.clone()));
    let gone = (listed.iter())
        .filter(|at| held.contains(at.case.as_str()) && !now.contains(at))
        .map(|at| Surprise::Gone(at.clone()));
    Ok(new.chain(gone).collect())
}
