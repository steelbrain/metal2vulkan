//! Running the suite: record a selection's Metal answers, and replay a selection on a venue.
//!
//! One function per leg, so the command, a test and a device lane all drive the same code.

use crate::case::{Case, Side, Venue};
use crate::device::Venues;
use crate::known_gaps::{ending, KnownGap};
use crate::layer_says::{Called, Kind, NOT_FOLLOWED};
use crate::lost_writes;
use crate::replay::{replay, Allowances, Replayed};
use crate::report::Report;
use crate::stability::Stability;
use crate::transcript::Transcript;
use crate::verdict::Verdict;
use metal2vulkan_devtools::waits::thread_cpu;

/// The runs record mode takes a case's answer over by default, so a case whose behaviour varies
/// records its outcomes with their frequencies rather than whichever run came last.
///
/// A case whose work nothing orders asks for more through
/// [`crate::case::Case::record_runs`].
pub const RECORD_RUNS: u32 = 3;

/// What [`check`] prints ahead of a case's name before the case's first call.
pub const STARTS: &str = "checking ";

/// What [`check`] prints ahead of a case's name and its verdict's word.
pub const ANSWERS: &str = "checked ";

/// The cases `names` selects, or every case where `names` is empty.
pub fn selected(names: &[String]) -> Result<Vec<Box<dyn Case>>, String> {
    if names.is_empty() {
        return Ok(crate::cases::all());
    }
    names
        .iter()
        .map(|name| {
            crate::cases::named(name).ok_or_else(|| format!("the suite holds no case {name}"))
        })
        .collect()
}

/// Which part of how many `text` names, as `K/N`, the first being 1.
pub fn part_named(text: &str) -> Result<(usize, usize), String> {
    (text.split_once('/'))
        .and_then(|(part, of)| Some((part.parse().ok()?, of.parse().ok()?)))
        .filter(|&(part, of)| 1 <= part && part <= of)
        .ok_or_else(|| format!("--part {text}: not K/N with K from 1 to N"))
}

/// The `part`-th of `of` parts of `cases`, the first being 1, in the order of `cases`. Each case is in
/// one part, and the parts cost about the same: the costliest case by `cost` ([`Case::cost`]) is dealt
/// first, each to the part whose cases cost the least so far, the first of those. So of cases that
/// cost alike every `of`-th goes to a part, and neighbours, often one family and as long as each
/// other, are apart.
pub fn part_of<T>(cases: Vec<T>, (part, of): (usize, usize), cost: impl Fn(&T) -> u32) -> Vec<T> {
    let costs = Vec::from_iter(cases.iter().map(cost));
    let mut dealt = Vec::from_iter(0..costs.len());
    dealt.sort_by_key(|&at| std::cmp::Reverse(costs[at]));
    let mut sums = vec![0; of];
    let mut parts = vec![0; costs.len()];
    for at in dealt {
        let least = (0..of).min_by_key(|&part| sums[part]).unwrap_or(0);
        sums[least] += u64::from(costs[at]);
        parts[at] = least + 1;
    }
    (cases.into_iter().zip(parts))
        .filter_map(|(case, own)| (own == part).then_some(case))
        .collect()
}

/// The case named `from` and those behind it in `cases`.
pub fn from_on(mut cases: Vec<Box<dyn Case>>, from: &str) -> Result<Vec<Box<dyn Case>>, String> {
    let at = (cases.iter().position(|case| case.name() == from))
        .ok_or_else(|| format!("--from {from}: no case of the selection"))?;
    cases.drain(..at);
    Ok(cases)
}

/// Replay `cases` on the runtime (`metal2vulkan-runtime`), on the device `venues` names, as a report,
/// and say whether the same selection read the same thing in each of `runs` passes
/// ([`crate::stability`]).
///
/// Every pass is in **this** process and on **this** device, which is what makes the comparison
/// mean anything: a second process would differ in its caches, its pools and its shader compiles.
/// `runs` of 1 is the default replay: one pass, nothing compared.
///
/// A case that differs as a lost colour write does, on a venue the ledger names for it, is replayed
/// up to [`lost_writes::AGAIN`] times more behind the first pass, and the report holds whether it lost
/// one and what each replay answered ([`lost_writes`]). Each answer goes to the standard error stream
/// whole, too.
///
/// Each case is named on the standard error stream before it starts, so a run that hangs or dies
/// in a case names it. A case the known-gaps ledger says the venue's driver ends the process in
/// ([`ending`]) does not run there.
///
/// A case that made exported surfaces prints how many of each form it made
/// (`Metrics::surfaces_in_place`, `Metrics::surfaces_copied`), which is the evidence of the form a
/// venue's surfaces took, and a case whose whole grids ran an observing kernel's
/// partial-threadgroups variant prints how many (`Metrics::partial_variant_whole_grids`), and a
/// case whose dispatches and draws pushed a storage texture's level fields prints how many
/// (`Metrics::level_field_commands`), and a case that drew mesh draws prints how many of each form
/// (`Metrics::mesh_draws_launched`, `Metrics::mesh_object_grids_whole`,
/// `Metrics::mesh_object_grids_in_pieces`), and each pass prints its dispatches by the form their
/// kernels reached their buffers in (`Metrics::bound_dispatches`, `Metrics::address_dispatches`):
/// nothing in a verdict reads any of them.
///
/// A case that asks for a diagnostic ([`Case::diagnostic`]) prints it on every run, with the
/// whole metrics delta across it ([`crate::diagnosis::every_run`]), and the report holds what the
/// replay holds of each divergent case ([`crate::diagnosis::divergent`]), which the command
/// prints where the known-gaps ledger does not expect the divergence.
pub fn replay_rt_on_under(
    venues: Venues,
    cases: &[Box<dyn Case>],
    runs: u32,
) -> Result<(Report, Stability), String> {
    let device = crate::rt_side::RtDevice::open(venues)?;
    let opened = std::time::Instant::now();
    let counters = device.device().counters();
    let ledger = crate::known_gaps::ledger()?;
    let pass = || {
        let mut report = Report::new();
        let start = counters.metrics();
        for case in cases {
            if let Some(row) = ending(&ledger, case.name(), device.venue()) {
                report.add(kept_off(row, device.venue()));
                continue;
            }
            // Before the case's first call, on the unbuffered stream: where the case hangs the
            // device or ends the process, this line is the last and names it.
            eprintln!("replaying {}", case.name());
            let began = std::time::Instant::now();
            let before = counters.metrics();
            let gauges_before = counters.gauges();
            let mut side = crate::rt_side::RtSide::new(&device);
            // Asked again, on a side of its own, where the host held a translation of it up.
            let (result, late) = crate::late::asked(case.name(), thread_cpu, || {
                side = crate::rt_side::RtSide::new(&device);
                replay(case.as_ref(), &mut side)
            });
            if let Some(late) = late {
                eprintln!("{late}");
                report.late(late);
            }
            let colours = crate::diagnosis::colours(case.as_ref(), &mut side);
            drop(side);
            let after = counters.metrics();
            let around = crate::diagnosis::Around {
                opened,
                began,
                ended: std::time::Instant::now(),
                before: (before, gauges_before),
                after: (after, counters.gauges()),
            };
            let device_name = &device.venue().device;
            for line in crate::diagnosis::every_run(case.as_ref(), device_name, &around, colours) {
                println!("{line}");
            }
            if let Ok(row) = &result {
                if let Some(lines) = crate::diagnosis::divergent(row, case.as_ref(), &around) {
                    report.hold(case.name(), lines);
                }
            }
            report.add_result(result);
            let in_place = after.surfaces_in_place - before.surfaces_in_place;
            let copied = after.surfaces_copied - before.surfaces_copied;
            if in_place + copied > 0 {
                println!(
                    "surface forms: {} on {}: {in_place} in place, {copied} copied",
                    case.name(),
                    device.venue().device
                );
            }
            let whole = after.partial_variant_whole_grids - before.partial_variant_whole_grids;
            if whole > 0 {
                println!(
                    "dispatch forms: {} on {}: {whole} whole grids on the partial-threadgroups variant",
                    case.name(),
                    device.venue().device
                );
            }
            let launched = after.mesh_draws_launched - before.mesh_draws_launched;
            let grids = after.mesh_object_grids_whole - before.mesh_object_grids_whole;
            let pieces = after.mesh_object_grids_in_pieces - before.mesh_object_grids_in_pieces;
            if launched + grids + pieces > 0 {
                println!(
                    "mesh forms: {} on {}: {launched} launched, {grids} object grids whole, \
                     {pieces} in pieces",
                    case.name(),
                    device.venue().device
                );
            }
            let levels = after.level_field_commands - before.level_field_commands;
            if levels > 0 {
                println!(
                    "level fields: {} on {}: {levels} dispatches and draws pushed a texture's level fields",
                    case.name(),
                    device.venue().device
                );
            }
        }
        let end = counters.metrics();
        println!(
            "buffer forms on {}: {} dispatches bound, {} at their device addresses",
            device.venue().device,
            end.bound_dispatches - start.bound_dispatches,
            end.address_dispatches - start.address_dispatches
        );
        report
    };
    let mut report = pass();
    let ledger = crate::known_gaps::ledger()?;
    let suspects: Vec<_> = (report.rows().iter())
        .filter_map(|row| {
            let case = cases.iter().find(|case| case.name() == row.case)?;
            let again = || replay(case.as_ref(), &mut crate::rt_side::RtSide::new(&device));
            lost_writes::judged(row, &ledger, again)
        })
        .collect();
    for suspect in suspects {
        report.suspect(suspect);
    }
    let mut stability = Stability::new(runs);
    for at in 2..=runs {
        stability.observe(at, &report, &pass());
    }
    Ok((report, stability))
}

/// Run each of `cases` once on the runtime alone, on the device `venues` names, print what it
/// answered, and say whether each ran to its end. No recording is read, so a case can run on
/// lavapipe before Metal has answered it: a shader without an end shows there and not on a Mac's
/// GPU, which the desktop draws with. A note the run announces and nothing declares, which a replay
/// beside the recording calls a difference, is printed on a line of its own, and so is each word
/// Metal's validation layer would say, of the kinds [`crate::layer_says`] follows.
pub fn alone(venues: Venues, cases: &[Box<dyn Case>]) -> Result<bool, String> {
    let device = crate::rt_side::RtDevice::open(venues)?;
    println!("alone on {}", device.venue().label());
    let mut whole = true;
    for case in cases {
        eprintln!("replaying {}", case.name());
        let mut sites = crate::transcript::Sites::new();
        let called = Called::default();
        let mut side = crate::watch::Watching::with(
            crate::rt_side::RtSide::new(&device).listening(),
            called.clone(),
        );
        let stopped = case.run(&mut side, &mut sites);
        sites.notices(crate::replay::NOTICES_SITE, &side.announced());
        let ours = sites.finish();
        for code in crate::compare::undeclared_notices(&ours, &case.allowances()) {
            println!("undeclared {}: {code}", case.name());
        }
        let root = ours.root;
        let answers = serde_json::to_string(&root).map_err(|error| error.to_string())?;
        println!("answers {}: {answers}", case.name());
        let heard = side.inner.heard().expect("the side listens");
        if let Some((call, words)) = heard.words() {
            for word in words {
                println!(
                    "layer {}: {call}: {}: {}",
                    case.name(),
                    word.kind.name(),
                    word.at
                );
            }
        }
        for call in called.unfollowed() {
            println!("layer {}: {call} is not followed", case.name());
        }
        match (&stopped, root.first_error()) {
            (Err(abort), _) => println!("alone {}: stopped: {}", case.name(), abort.stopped()),
            (Ok(()), Some((at, _))) => println!("alone {}: ended, refused at {at}", case.name()),
            (Ok(()), None) => println!("alone {}: ended", case.name()),
        }
        whole &= stopped.is_ok();
    }
    let kinds = Kind::ALL.map(Kind::name).join("; ");
    println!("layer: the words looked for: {kinds}");
    println!("layer: not known: {NOT_FOLLOWED}");
    Ok(whole)
}

/// A row of a table of options and the row with each of its values set back, on a card
/// ([`crate::cases::option_pairs::varied`]): what each answered, as [`alone`] prints it.
pub fn vary(venues: Venues, table: &str, number: usize) -> Result<bool, String> {
    let device = crate::rt_side::RtDevice::open(venues)?;
    println!("alone on {}", device.venue().label());
    let mut sites = crate::transcript::Sites::new();
    let mut side = crate::rt_side::RtSide::new(&device);
    let mut ran = Ok(());
    crate::scene::on_side(&mut side, &mut sites, |b| {
        ran = crate::cases::option_pairs::varied(b, table, number);
    });
    ran?;
    let answers = serde_json::to_string(&sites.finish().root).map_err(|error| error.to_string())?;
    println!("answers {table}-{number}: {answers}");
    Ok(true)
}

/// The row of a case that did not run on `venue`, whose driver ends the process in it.
fn kept_off(row: &KnownGap, venue: &Venue) -> Replayed {
    Replayed {
        case: row.case.clone(),
        venue: venue.clone(),
        verdict: Verdict::LacksFeature {
            needs: format!(
                "a driver the case does not end the process in ({})",
                row.answer
            ),
        },
        allowances: Allowances::default(),
        measured_on: None,
        ours: Transcript::new(Vec::new()),
    }
}

/// Take `cases`' Metal answers on this Mac and write their recordings, answering where each
/// recording went or why it could not be written.
///
/// A case record mode must not run on Metal is refused there before anything is encoded; a case
/// whose answer is carried writes what its own measurement states. So one command fills a whole
/// selection's recordings without walking into a case whose Metal leg is not safe. One that faults
/// the GPU all the same ends the whole command there ([`crate::gpu_fault`]).
#[cfg(target_os = "macos")]
pub fn record_all(cases: &[Box<dyn Case>]) -> Vec<(String, Result<std::path::PathBuf, String>)> {
    cases
        .iter()
        .map(|case| (case.name().to_owned(), record_one(case.as_ref())))
        .collect()
}

/// Take one case's answer and write its recording.
///
/// A case record mode runs on Metal is run **twice**: plain, which is the behavioural oracle and
/// the transcript comparison uses, and once more under Metal's own API validation layer, in a
/// child process of its own ([`crate::validated`]). The second run is a fact of its own and is
/// never compared with our behaviour.
///
/// A case whose answer is carried was never run here, so its validated answer is
/// [`crate::recording::Validated::NotRun`]: the absence is recorded, not guessed at.
#[cfg(target_os = "macos")]
fn record_one(case: &dyn Case) -> Result<std::path::PathBuf, String> {
    use crate::recording::Validated;
    crate::gpu_fault::starts(case.name());
    let answer = match case.metal_source() {
        crate::case::MetalSource::Run => {
            crate::gpu_fault::says_sites();
            let validated = crate::validated::take(case).map_err(|error| error.to_string())?;
            crate::gpu_fault::passed("the run under Metal's validation layer");
            let mut side = crate::metal_side::MetalSide::new()?;
            crate::record::record(case, &mut side, case.record_runs(), validated)
                .map_err(|error| error.to_string())?
        }
        // Never run, and never written from here either: the call this row names is the call
        // Metal does not come back from, so there is nothing for record mode to take. Its
        // recording is written by hand from the probe that died
        // ([`crate::record::never_returned`]).
        crate::case::MetalSource::DidNotReturn { call, says, .. } => {
            return Err(format!(
                "{}: record mode must not run {call}: {says}. Its recording is written by hand \
                 from the probe that died, never by running the shape",
                case.name()
            ))
        }
        crate::case::MetalSource::Carried {
            from, measured_on, ..
        } => {
            let (runs, transcript) = case
                .carried_transcript()?
                .ok_or_else(|| format!("{}: it carries no answer", case.name()))?;
            crate::record::carried(
                from,
                measured_on,
                crate::recording::ORACLE_CHIP,
                runs,
                transcript,
                Validated::NotRun,
            )
        }
    };
    crate::record::write(case, vec![answer])
}

/// Run one case on native Metal once, announcing each call, and say nothing of what it observed.
///
/// This is the body of the child process [`crate::validated::take`] spawns: the parent reads what
/// this run's Metal said on its standard error. A call that did not answer is not a failure here —
/// the point is what the validation layer printed, whatever the call went on to do.
#[cfg(target_os = "macos")]
pub fn validated_leg(case: &dyn Case) -> Result<(), String> {
    use crate::transcript::Sites;
    crate::gpu_fault::starts(case.name());
    let inputs = case.inputs()?;
    let mut side = crate::validated::Announcing::new(crate::metal_side::MetalSide::new()?);
    let mut sites = Sites::new();
    sites.push(crate::case::inputs_node(&inputs));
    let _ = case.run(&mut side, &mut sites);
    Ok(())
}

/// Run each of `cases` on this Mac's own Metal, on the device `device` names or the system's
/// default one, compare it with its recording as a replay does, and say whether each is compliant.
///
/// A case prints [`STARTS`] and its name before its first call, then [`ANSWERS`], its name and its
/// verdict's word, and below that what differs. One that record mode doesn't run on Metal
/// ([`crate::case::MetalSource`]) is `skipped`, and one whose recording can't be held against is an
/// `error`.
///
/// The recordings are one chip's answers. On another, what the device's own arithmetic moves reads
/// `divergent` too, and no ledger excuses it.
#[cfg(target_os = "macos")]
pub fn check(device: Option<&str>, cases: &[Box<dyn Case>]) -> Result<bool, String> {
    let mut compliant = true;
    for case in cases {
        let name = case.name();
        // Ahead of the case's line: a device that is not there, or not there any more, is no
        // answer of the case, and it ends the check.
        let side = matches!(case.metal_source(), crate::case::MetalSource::Run).then(|| {
            device.map_or_else(
                crate::metal_side::MetalSide::new,
                crate::metal_side::MetalSide::on_named,
            )
        });
        let side = side.transpose()?;
        eprintln!("{STARTS}{name}");
        crate::gpu_fault::starts(name);
        let Some(mut side) = side else {
            println!("{ANSWERS}{name} skipped");
            continue;
        };
        match replay(case.as_ref(), &mut side) {
            Ok(row) => {
                compliant &= row.verdict.is_compliant();
                println!("{ANSWERS}{name} {}", row.verdict.word());
                if row.verdict != Verdict::Exact {
                    println!("{}", row.verdict);
                }
            }
            Err(why) => {
                compliant = false;
                println!("{ANSWERS}{name} error\n{why}");
            }
        }
    }
    Ok(compliant)
}

/// [`check`] in children of this command, which goes on behind a case that ends one and gives each
/// case `limit` to answer in ([`crate::go_on`]). The count of each verdict is its last lines.
pub fn check_going_on(
    device: Option<&str>,
    cases: &[Box<dyn Case>],
    limit: std::time::Duration,
) -> Result<bool, String> {
    let program =
        std::env::current_exe().map_err(|error| format!("this command's own path: {error}"))?;
    let names: Vec<String> = cases.iter().map(|case| case.name().to_owned()).collect();
    let child = |given: &[String]| {
        let mut command = std::process::Command::new(&program);
        command.arg("check");
        command.args(device.iter().flat_map(|&device| ["--device", device]));
        command.args(given);
        command
    };
    let went = crate::go_on::go_on(&names, limit, child, |line| println!("{line}"));
    print!("\n{}", went.render());
    if let Some(why) = &went.stopped {
        println!("\nThe run stopped: {why}. The GPU may still be at a case's work.");
        if let [next, ..] = &went.left[..] {
            println!("Once it answers again, the same command with `--from {next}` goes on.");
        }
    }
    Ok(went.compliant)
}

/// There is no Metal to check off macOS.
#[cfg(not(target_os = "macos"))]
pub fn check(_device: Option<&str>, _cases: &[Box<dyn Case>]) -> Result<bool, String> {
    Err("check runs on macOS, where Metal is".to_owned())
}
