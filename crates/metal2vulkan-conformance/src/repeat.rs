//! Whether a case answers the same thing again and again on a device seconds old.
//!
//! A replay reads each case once, on a device whose age at that case is whatever the cases before
//! it took, so a driver that answers wrongly for fractions of a second while a device is young
//! passes nearly every replay. `conformance repeat` holds each case against itself instead: it
//! takes a few cases on a device of their own, repeats them until the device is [`AGE`] old, and
//! compares every answer with the case's first on that device. No recording is read, so an answer
//! that differs from Metal's every time is not this command's to find.
//!
//! The cases are the ones that draw or work on a texture, by the calls each makes of its side:
//! rendering, blending, resolves, sampling, copies of texels and visibility counts. A case whose
//! answers vary by design ([`Case::answers_vary`]) is left out. So is a site whose known-gaps row
//! lists several answers for the venue: the device may give either within one process, as an RTX
//! 5080 did for the bits of a NaN widened from `half`. The texels a case leaves unchecked
//! ([`Loosening::Unchecked`]) are not compared here either.

use crate::allowance::{Allowance, Loosening, Offered};
use crate::case::{Abort, Case};
use crate::compare::compare_run;
use crate::device::Venues;
use crate::known_gaps::ledger;
use crate::rt_side::{RtDevice, RtSide};
use crate::run::selected;
use crate::transcript::{Sites, Transcript};
use crate::watch::{Watcher, Watching};
use std::cell::Cell;
use std::fmt::Write as _;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// How old a device is when its cases are repeated no more.
pub const AGE: Duration = Duration::from_secs(10);

/// How old a device may grow while cases are still added to it: the rest of [`AGE`] is repeats.
const ADDING: Duration = Duration::from_secs(4);

/// How long one round over a device's cases may take before no case is added: short enough that a
/// fault of a fraction of a second meets most of the cases it could touch.
const ROUND: Duration = Duration::from_millis(250);

/// The devices alive at once, each on a thread of its own.
const DEVICES: usize = 8;

/// The words that name drawing or a texture in the calls of a case's side; `work` runs a program
/// of copies and fills, of textures for the most part.
const IMAGES: [&str; 8] = [
    "texture", "target", "render", "draw", "mesh", "tile", "fragment", "work",
];

/// Notes whether a call of [`IMAGES`] was made.
#[derive(Clone, Default)]
struct Images(Rc<Cell<bool>>);

impl Watcher for Images {
    type Span = ();

    fn enter(&self, call: &'static str) {
        if IMAGES.iter().any(|word| call.contains(word)) {
            self.0.set(true);
        }
    }
}

/// What one run of a case answered.
#[derive(Clone, Debug, PartialEq)]
struct Answered {
    ours: Transcript,
    abort: Option<Abort>,
}

/// One case on one device: its first answer, and what the later ones came to beside it.
#[derive(Debug)]
struct Held {
    case: &'static str,
    first: Answered,
    /// The sites not compared: the venue's known gaps list several answers there.
    several: Vec<String>,
    /// What the case leaves unchecked.
    unchecked: Vec<Allowance>,
    /// How many answers were taken, the first among them.
    taken: u32,
    /// The device's age at each answer that was not the first's.
    moved: Vec<Duration>,
    /// What the first answer that moved differs by, its "Metal" the case's first answer.
    by: Vec<String>,
}

impl Held {
    fn new(
        case: &'static str,
        first: Answered,
        several: Vec<String>,
        mut unchecked: Vec<Allowance>,
    ) -> Held {
        unchecked.retain(|allowance| matches!(allowance.loosening, Loosening::Unchecked));
        Held {
            case,
            first,
            several,
            unchecked,
            taken: 1,
            moved: Vec::new(),
            by: Vec::new(),
        }
    }

    /// Hold the answer taken when the device was `age` old against the first.
    fn observe(&mut self, age: Duration, again: &Answered) {
        self.taken += 1;
        if *again == self.first {
            return;
        }
        let by = self.differences(again);
        if by.is_empty() {
            return;
        }
        if self.moved.is_empty() {
            self.by = by;
        }
        self.moved.push(age);
    }

    /// What `again` differs from the first answer by, a line each, but at the sites not compared.
    fn differences(&self, again: &Answered) -> Vec<String> {
        let notices = Offered::notices(&[]);
        let found = compare_run(
            &self.first.ours,
            &again.ours,
            &self.unchecked,
            notices,
            false,
        );
        let compared = |path: &str| !self.several.iter().any(|site| site == path);
        let mut lines: Vec<String> = (found.divergences.iter())
            .filter(|divergence| compared(&divergence.path))
            .map(|divergence| match divergence.kind.detail() {
                Some(detail) => format!("{divergence}, {detail}"),
                None => divergence.to_string(),
            })
            .collect();
        lines.extend(
            (found.refusals.iter())
                .filter(|refusal| compared(&refusal.path))
                .map(|refusal| format!("{}: refused: {}", refusal.path, refusal.ours)),
        );
        lines.extend((found.device_gaps.iter()).map(|gap| format!("{gap:?}")));
        if self.first.abort != again.abort {
            let (first, again) = (&self.first.abort, &again.abort);
            lines.push(format!("stopped: first {first:?}, then {again:?}"));
        }
        lines
    }
}

/// What repeating a selection came to.
#[derive(Debug, Default)]
pub struct Repeats {
    venue: String,
    devices: usize,
    held: Vec<Held>,
}

impl Repeats {
    /// Whether every case answered as it first did.
    pub fn is_steady(&self) -> bool {
        self.held.iter().all(|held| held.moved.is_empty())
    }

    /// The cases that moved, with when and where, and how much was repeated.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let moved: Vec<&Held> = (self.held.iter())
            .filter(|held| !held.moved.is_empty())
            .collect();
        for held in &moved {
            let ages: Vec<String> = (held.moved.iter().take(12))
                .map(|age| format!("{:.2}", age.as_secs_f64()))
                .collect();
            // Writing to a `String` answers no error.
            let _ = writeln!(
                out,
                "moved: {}: {} of {} answers are not its first, the device {} s old{}",
                held.case,
                held.moved.len(),
                held.taken,
                ages.join(", "),
                if held.moved.len() > ages.len() {
                    ", ..."
                } else {
                    ""
                }
            );
            for by in &held.by {
                let _ = writeln!(out, "    {by}");
            }
        }
        let taken: u32 = self.held.iter().map(|held| held.taken).sum();
        let fewest = self.held.iter().map(|held| held.taken).min().unwrap_or(0);
        let _ = writeln!(
            out,
            "repeat on {}: {} case(s) that draw or work on a texture, on {} device(s) up to {} s \
             old: {taken} answers, at least {fewest} of a case; {} case(s) moved",
            self.venue,
            self.held.len(),
            self.devices,
            AGE.as_secs(),
            moved.len()
        );
        out
    }
}

/// Run `case` once on `device`: its answer, and whether it encoded a pass and made a call that
/// draws or works on a texture.
fn take(device: &RtDevice, case: &dyn Case) -> (Answered, bool) {
    let passes = || device.device().counters().metrics().passes;
    let before = passes();
    let images = Images::default();
    let mut side = Watching::with(RtSide::new(device), images.clone());
    let mut sites = Sites::new();
    let abort = case.run(&mut side, &mut sites).err();
    let ours = sites.finish();
    (
        Answered { ours, abort },
        images.0.get() && passes() > before,
    )
}

/// Repeat the cases `names` selects, or every case where `names` is empty, on devices `venues`
/// names. A selection with no case to repeat is an error, never a pass.
///
/// One thread runs cases alone until one has made a render pipeline: a driver may set up state of
/// the whole process at its first pipeline, and one was seen to crash where several threads made
/// a process's first together.
pub fn repeat(venues: Venues, names: &[String]) -> Result<Repeats, String> {
    let device = RtDevice::open(venues)?;
    let mut repeats = Repeats {
        venue: device.venue().label(),
        ..Repeats::default()
    };
    for case in selected(names)? {
        take(&device, case.as_ref());
        if device.device().counters().metrics().render_content_makes > 0 {
            break;
        }
    }
    drop(device);
    let next = AtomicUsize::new(0);
    let devices: Vec<Result<(usize, Vec<Held>), String>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..DEVICES)
            .map(|_| scope.spawn(|| on_devices(venues, names, &next)))
            .collect();
        threads
            .into_iter()
            .map(|thread| {
                thread
                    .join()
                    .unwrap_or_else(|_| Err("a case panicked".to_owned()))
            })
            .collect()
    });
    for of in devices {
        let (devices, held) = of?;
        repeats.devices += devices;
        repeats.held.extend(held);
    }
    if repeats.held.is_empty() {
        return Err(
            "no case of the selection draws or works on a texture: none was repeated".to_owned(),
        );
    }
    Ok(repeats)
}

/// Take cases from the selection at `next` until none is left, a few on each of one device after
/// another: how many devices, and what each case answered.
fn on_devices(
    venues: Venues,
    names: &[String],
    next: &AtomicUsize,
) -> Result<(usize, Vec<Held>), String> {
    let cases = selected(names)?;
    let ledger = ledger()?;
    let mut devices = 0;
    let mut all = Vec::new();
    while next.load(Ordering::Relaxed) < cases.len() {
        let device = RtDevice::open(venues)?;
        let opened = Instant::now();
        devices += 1;
        let mut on: Vec<(&dyn Case, Held)> = Vec::new();
        let mut round = Duration::ZERO;
        while round < ROUND && opened.elapsed() < ADDING {
            let Some(case) = cases.get(next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            if case.answers_vary() {
                continue;
            }
            let (first, images) = take(&device, case.as_ref());
            if !images {
                continue;
            }
            let several = (ledger.iter())
                .filter(|row| row.case == case.name() && row.covers_venue(device.venue()))
                .filter(|row| row.answers().count() > 1)
                .map(|row| row.site.clone())
                .collect();
            let mut held = Held::new(case.name(), first, several, case.allowances());
            // Timed on its second run, whose pipelines the first made.
            let again = Instant::now();
            held.observe(opened.elapsed(), &take(&device, case.as_ref()).0);
            round += again.elapsed();
            on.push((case.as_ref(), held));
        }
        while !on.is_empty() && opened.elapsed() < AGE {
            for (case, held) in &mut on {
                let age = opened.elapsed();
                held.observe(age, &take(&device, *case).0);
            }
        }
        all.extend(on.into_iter().map(|(_, held)| held));
    }
    Ok((devices, all))
}

#[cfg(test)]
mod tests;
