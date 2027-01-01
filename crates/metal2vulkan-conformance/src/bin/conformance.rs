//! The conformance suite's command: `record` takes Metal's answers on a Mac, `replay` runs the
//! runtime's side on a venue and reports.
//!
//! ```text
//! conformance record [case ...]
//! conformance replay [--cpu] [--part K/N] [--runs N | --alone] [--built DIR] [case ...]
//! conformance repeat [--cpu] [case ...]
//! conformance check [--device NAME] [--go-on [--limit SECONDS]] [--part K/N] [--from CASE] [case ...]
//! conformance vary [--cpu] TABLE NUMBER
//! conformance cases
//! ```
//!
//! `record` runs each case on Metal twice: plain, which is the behavioural oracle, and once under
//! Metal's own API validation layer, in a child of this command ([`metal2vulkan_conformance::validated`]).
//!
//! With no case named, the whole case set is selected. `--cpu` replays on a CPU Vulkan
//! implementation (lavapipe), which is how the no-Metal leg is proven.
//!
//! `replay` replays through the runtime (`metal2vulkan-runtime`), on its public API
//! ([`metal2vulkan_conformance::rt_side`]), held to the ledger, `known-gaps-rt.tsv`.
//!
//! The command's exit status is 0 only where the selection holds no surprise: no unrecorded case,
//! no stale recording, and exactly the gaps `known-gaps-rt.tsv` expects — a refusal or a
//! divergence it does not list, and a row it lists that the run no longer holds on a venue it
//! names, each fail the run. A venue that lacks a feature a case needs does not spoil it.
//!
//! The ledger never changes a verdict. A gap it expects is still printed as `Refused` or
//! `Divergent`, with our answer and Metal's, and still counted, because its rows are open bugs
//! rather than accepted differences.
//!
//! `replay --runs N` replays the selection N times in **this** process and on **this** device, and
//! flags every verdict and site that is not the same in all N
//! ([`metal2vulkan_conformance::stability`]). It is off by default — one pass, nothing compared —
//! because the point of a replay is one honest pass over a shared venue. It has its own line of
//! the exit status: a reading that moves run to run is not a difference from Metal, and a one-shot
//! gate reads it as a regression because that is the only reading it has.
//!
//! `replay --part K/N` replays the K-th of N parts of the selection ([`run::part_of`]), so N processes
//! replay it at once, as `scripts/lavapipe-image/lavapipe-image replay` does.
//!
//! `replay --alone` runs the runtime's side of each case once and prints its answers beside no
//! recording ([`run::alone`]): the way a case runs on lavapipe before a Mac records it. A note
//! nothing declares is printed as `undeclared CASE: CODE`, and a word Metal's validation layer would
//! say of the case as `layer CASE: CALL: KIND: PLACE`
//! ([`metal2vulkan_conformance::layer_says`]).
//!
//! `replay --built DIR` gives the runtime's side the builds `DIR` holds of the fixtures
//! ([`fixture::take_builds_from`]), such as those for an older macOS, against the same recordings;
//! with no case named it runs the cases that have one.
//!
//! `repeat` takes the cases that draw or work on a texture again and again on devices seconds old,
//! and fails where a case does not answer as it first did on its device
//! ([`metal2vulkan_conformance::repeat`]). It compares with no recording.
//!
//! `check` runs each case on this Mac's own Metal and compares it with its recording ([`run::check`]):
//! how another chip, another macOS or another Metal driver answers. `--device NAME` takes the one
//! device whose name or class holds `NAME` in place of the system's default. It writes no recording,
//! and reads no ledger. `--go-on` runs the cases in children of this command and goes on behind one
//! that ends its process ([`metal2vulkan_conformance::go_on`]); one that gives no answer within
//! `--limit SECONDS` stops the run, and the same command with `--from CASE` starts at that case of
//! its selection.
//!
//! `vary` runs one row of a table of options (`option-pairs-TABLE.tsv`), then the row with each of its
//! values set back to the first of its dimension ([`run::vary`]): what differs between two devices,
//! or between two builds, names the values it needs. It compares with no recording either.

use metal2vulkan_conformance::device::Venues;
use metal2vulkan_conformance::known_gaps::Expectation;
use metal2vulkan_conformance::{fixture, run};

/// What the command answers a bare invocation with. Printed rather than acted on: the verbs each
/// take the device, and `replay` with no case named selects every case, so defaulting to it meant
/// running the whole set against the GPU for anyone who typed the command to find out what it took.
const USAGE: &str = "\
conformance record [case ...]
conformance replay [--cpu] [--part K/N] [--runs N | --alone] [--built DIR] [case ...]
conformance repeat [--cpu] [case ...]
conformance check [--device NAME] [--go-on [--limit SECONDS]] [--part K/N] [--from CASE] [case ...]
conformance vary [--cpu] TABLE NUMBER
conformance cases

A verb is required. `cases` lists the case set and takes no device; every other verb runs work on
a GPU, and with no case named the whole set is selected.";

fn main() -> std::process::ExitCode {
    match command() {
        Ok(compliant) if compliant => std::process::ExitCode::SUCCESS,
        Ok(_) => std::process::ExitCode::FAILURE,
        Err(why) => {
            eprintln!("conformance: {why}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// Run the command, answering whether the selection is compliant.
fn command() -> Result<bool, String> {
    let mut words = std::env::args().skip(1);
    // No verb means no work, and the return is before anything reaches a device. Defaulting to
    // `replay` here cost two whole-set runs against the only Metal venue in one day, both from
    // reading the command's usage by invoking it bare; the GPU is shared with another project's
    // measurements, so taking it is something to ask for rather than to receive by default.
    let Some(verb) = words.next() else {
        eprintln!("{USAGE}");
        return Ok(false);
    };
    let mut on = None;
    let mut names = Vec::new();
    // One pass where nothing says otherwise: the point of a replay is one honest pass over a venue,
    // and a venue is shared. More than one is asked for, and what it buys is the run-to-run
    // comparison.
    let mut passes = 1;
    let mut alone = false;
    let mut built = false;
    let mut part = None;
    let mut device = None;
    let mut from = None;
    let mut going_on = false;
    let mut limit = None;
    let mut words = words.peekable();
    while let Some(word) = words.next() {
        match word.as_str() {
            "--cpu" => on = Some(Venues::Cpu),
            "--gpu" => on = Some(Venues::Gpu),
            "--alone" => alone = true,
            "--built" => {
                let dir = words.next().ok_or("--built wants a directory")?;
                fixture::take_builds_from(std::path::Path::new(&dir))?;
                built = true;
            }
            "--from" => from = Some(words.next().ok_or("--from wants a case")?),
            "--go-on" => going_on = true,
            "--limit" => {
                let value = words.next().ok_or("--limit wants a number of seconds")?;
                let seconds = (value.parse())
                    .map_err(|_| format!("--limit {value}: not a number of seconds"))?;
                limit = Some(std::time::Duration::from_secs(seconds));
            }
            "--device" => device = Some(words.next().ok_or("--device wants a name")?),
            "--part" => {
                part = Some(run::part_named(&words.next().ok_or("--part wants K/N")?)?);
            }
            "--runs" => {
                let value = words.next().ok_or("--runs wants a number")?;
                passes = value
                    .parse()
                    .map_err(|_| format!("--runs {value}: not a number"))?;
                if passes == 0 {
                    return Err("--runs 0: a run that happens no times reads nothing".to_owned());
                }
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag}")),
            name => names.push(name.to_owned()),
        }
    }
    if (device.is_some() || from.is_some() || going_on || limit.is_some()) && verb != "check" {
        return Err(format!(
            "{verb} takes no --device, --from, --go-on or --limit"
        ));
    }
    if limit.is_some() && !going_on {
        return Err("--limit bounds the cases of --go-on".to_owned());
    }
    if verb == "check" && (on.is_some() || alone || built || passes != 1) {
        return Err(format!(
            "{verb} runs each case once on Metal: it takes no --cpu, --gpu, --runs, --alone or --built"
        ));
    }
    if verb == "record" {
        metal2vulkan_conformance::metal_tools::apples_own()?;
    }
    let venues = on.unwrap_or(Venues::Gpu);
    if verb == "vary" {
        let [table, number] = &names[..] else {
            return Err("vary wants a table and a row's number".to_owned());
        };
        let number = (number.parse()).map_err(|_| format!("{number}: not a number"))?;
        return run::vary(venues, table, number);
    }
    let mut cases = run::selected(&names)?;
    if verb == "replay" && names.len() == 1 {
        metal2vulkan_conformance::gpu_fault::says_sites();
    }
    if cases.len() == 1 {
        metal2vulkan_conformance::held_memory::bound();
    }
    if built && names.is_empty() {
        cases.retain(|case| {
            (case.shaders().iter().flatten()).any(|shader| fixture::is_built(&shader.fixture))
        });
        println!("{} case(s) have a build there", cases.len());
    }
    if let Some(part) = part {
        cases = run::part_of(cases, part, |case| case.cost());
    }
    // Of the part, so that a run of one goes on with its own cases.
    if let Some(from) = from {
        cases = run::from_on(cases, &from)?;
    }
    if verb == "check" && cases.is_empty() {
        return Err("no case is selected, so nothing is checked".to_owned());
    }
    match verb.as_str() {
        "cases" => {
            for case in &cases {
                println!("{}  {:?}", case.name(), case.metal_source());
            }
            Ok(true)
        }
        "record" => record(&cases),
        metal2vulkan_conformance::validated::LEG_VERB => validated_leg(&cases),
        "replay" if alone => run::alone(venues, &cases),
        "replay" => {
            let (report, stability) = run::replay_rt_on_under(venues, &cases, passes)?;
            print!("{}", report.render());
            print!("{}", stability.render());
            if built {
                println!(
                    "{} fixture(s) were taken from there",
                    fixture::builds_taken()
                );
            }
            // Of the whole suite alone, whose parts' counts add up to its: a selection's count is no
            // other run's to compare with.
            if names.is_empty() && !built {
                print!("{}", report.lacking_records());
            }
            // The known-gaps ledger decides the exit status and nothing else: each of its rows
            // is still printed above as a `Refused` or `Divergent` row and still counted there.
            // It is held in both directions and per venue, so a new gap fails the run and a row
            // the run no longer holds fails it too.
            let ledger = metal2vulkan_conformance::known_gaps::ledger()?;
            let file = metal2vulkan_conformance::known_gaps::LEDGER_FILE;
            let unexpected = report.unexpected(&ledger);
            // What the pinned lavapipe lacks is held to a list of its own: such a site is no gap of
            // ours and stays compliant, and compares nothing.
            let lacked = metal2vulkan_conformance::lacked_features::listed()?;
            let lacked =
                metal2vulkan_conformance::lacked_features::against(report.rows(), &lacked)?;
            // The ledger's typed reasons, counted on every run: the rows not built yet are open
            // work, and the count is printed whether or not the run is green.
            println!(
                "\n{}",
                metal2vulkan_conformance::known_gaps::open_work(&ledger, file)
            );
            // A reading that moves between two runs of one unchanged selection is its own gate,
            // kept apart from the ledger: it is not a difference from Metal, and a one-shot gate
            // cannot tell it from one.
            let steady = stability.is_stable();
            let lost = metal2vulkan_conformance::lost_writes::lines(
                report.rows(),
                report.suspects(),
                &ledger,
            );
            if !steady {
                println!(
                    "\n{} reading(s) moved between runs of the same selection; they are listed \
                     above",
                    stability.moved().len()
                );
            }
            if !lacked.is_empty() {
                println!(
                    "\n{} site(s) are not what {} says this venue lacks:",
                    lacked.len(),
                    metal2vulkan_conformance::lacked_features::LIST_FILE
                );
                for why in &lacked {
                    println!("not what it lacked: {why}");
                }
            }
            // The cases the host held a translation of up, which fail the run where they are many.
            let late = metal2vulkan_conformance::late::lines(report.late_cases());
            let few = metal2vulkan_conformance::late::few(report.late_cases());
            if unexpected.is_empty() && lacked.is_empty() && steady && few {
                let expected = ledger
                    .iter()
                    .filter(|known| {
                        report
                            .rows()
                            .iter()
                            .any(|row| row.case == known.case && known.covers_venue(&row.venue))
                    })
                    .count();
                if expected > 0 {
                    println!(
                        "\nthe {expected} row(s) above are exactly the open gaps {file} \
                         expects on this venue, each one a bug with a todo behind it"
                    );
                }
                print!("{lost}{late}");
                return Ok(true);
            }
            // Grouped by what each is, each group under its count: a gap with no row for this
            // card apart from one whose row differs, and a row the card no longer holds by what it
            // answers now (it lacks the feature, it matches, or it answers otherwise).
            let mut classes: Vec<&str> = Vec::new();
            for why in &unexpected {
                if !classes.contains(&why.class()) {
                    classes.push(why.class());
                }
            }
            for class in classes {
                let of: Vec<&Expectation> = (unexpected.iter())
                    .filter(|why| why.class() == class)
                    .collect();
                println!("\n{class}: {}", of.len());
                for why in of {
                    println!("not what {file} expects: {why}");
                }
            }
            // What the replay holds of each case whose divergence the ledger does not expect,
            // beyond its transcript: a diagnostic, printed here alone.
            print!("{}", report.divergences(&unexpected));
            // The rows to add, in the ledger's own format, each on one line and all of them under
            // one unambiguous heading. The report above is prose for a person; this is for
            // whoever has to edit the file, and it removes the step where a site or an answer is
            // reconstructed by hand or by somebody's parser.
            let rows: Vec<String> = unexpected.iter().filter_map(Expectation::row).collect();
            if !rows.is_empty() {
                println!(
                    "\n{file} rows for the {} gap(s) above, one per line, tab-separated. \
                     Replace the last field with the open bug, and narrow the venue field to a \
                     stable part of this venue's name (an LLVM or driver version in it will move) \
                     or widen it to * if the gap is every venue's:",
                    rows.len()
                );
                for row in rows {
                    println!("{row}");
                }
            }
            print!("{lost}{late}");
            Ok(false)
        }
        "check" if going_on => {
            let limit = limit.unwrap_or(metal2vulkan_conformance::go_on::LIMIT);
            run::check_going_on(device.as_deref(), &cases, limit)
        }
        "check" => run::check(device.as_deref(), &cases),
        "repeat" => {
            let repeats = metal2vulkan_conformance::repeat::repeat(venues, &names)?;
            print!("{}", repeats.render());
            Ok(repeats.is_steady())
        }
        other => Err(format!(
            "unknown command {other}: expected record, replay, repeat, check, vary or cases"
        )),
    }
}

/// Take the selection's Metal answers, printing where each recording went.
#[cfg(target_os = "macos")]
fn record(cases: &[Box<dyn metal2vulkan_conformance::case::Case>]) -> Result<bool, String> {
    let mut all = true;
    for (case, written) in run::record_all(cases) {
        match written {
            Ok(path) => println!("{case}: {}", path.display()),
            Err(why) => {
                all = false;
                println!("{case}: {why}");
            }
        }
    }
    if let Some(seen) = metal2vulkan_conformance::held_memory::seen() {
        println!("it held {} MiB at most", seen >> 20);
    }
    Ok(all)
}

/// There is no Metal to record from off macOS.
#[cfg(not(target_os = "macos"))]
fn record(_cases: &[Box<dyn metal2vulkan_conformance::case::Case>]) -> Result<bool, String> {
    Err("record mode runs on macOS, where Metal is".to_owned())
}

/// Take one case's validated leg: the body of the child process record mode spawns with Metal's
/// API validation layer on. It is not part of the command's documented surface.
#[cfg(target_os = "macos")]
fn validated_leg(cases: &[Box<dyn metal2vulkan_conformance::case::Case>]) -> Result<bool, String> {
    let [case] = cases else {
        return Err(format!(
            "{}: one case at a time",
            metal2vulkan_conformance::validated::LEG_VERB
        ));
    };
    run::validated_leg(case.as_ref())?;
    Ok(true)
}

/// There is no Metal to validate against off macOS.
#[cfg(not(target_os = "macos"))]
fn validated_leg(_cases: &[Box<dyn metal2vulkan_conformance::case::Case>]) -> Result<bool, String> {
    Err("Metal's API validation layer is on macOS, where Metal is".to_owned())
}
