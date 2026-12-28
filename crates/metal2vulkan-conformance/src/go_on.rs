//! `check --go-on`: a check that goes on behind a case that ends the process.
//!
//! A Metal driver under test can fault its GPU ([`crate::gpu_fault`]), abort, or never answer, and
//! each ends the process that runs the case. So the cases run in children of the command, one child
//! for as many of them as it gets through, and the next one starts behind the case that ended it.
//!
//! A case without an answer within its time stops the whole run: its command buffer may still hold
//! the GPU, which every later case, and the desktop, would then wait for. A child whose process does
//! not end, killed or not, is one the driver holds: the run stops there too, and leaves it.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::process::{Child, Command, ExitStatus};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::{Duration, Instant};

use crate::run::{ANSWERS, STARTS};

/// How many cases one child is given at most: their names are its arguments, which a system bounds.
const AT_ONCE: usize = 100;

/// The time a case has to answer where the command names none: a driver that compiles slowly can
/// take a minute and more over one case's shaders.
pub const LIMIT: Duration = Duration::from_secs(180);

/// The time a child has to end in once it closed its output, and again once it was killed.
const END: Duration = Duration::from_secs(10);

/// What a run in children came to.
#[derive(Debug, Default, PartialEq)]
pub struct Went {
    /// Each case that ran and its verdict's word, or how it ended its process.
    pub answers: Vec<(String, String)>,
    /// Why the run stopped ahead of its end.
    pub stopped: Option<String>,
    /// The cases that did not run, behind the one the run stopped at.
    pub left: Vec<String>,
    /// Whether every child ended as a compliant check does.
    pub compliant: bool,
}

impl Went {
    /// How many cases have each verdict, the most first, a line each.
    pub fn render(&self) -> String {
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, word) in &self.answers {
            *counts.entry(word).or_default() += 1;
        }
        if !self.left.is_empty() {
            counts.insert("not run", self.left.len());
        }
        let mut counts: Vec<_> = counts.into_iter().collect();
        counts.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        counts
            .iter()
            .map(|(word, count)| format!("{count:6} {word}\n"))
            .collect()
    }
}

/// How a run waits for its children, and stops one.
struct Bounds {
    /// The time a case has to answer.
    limit: Duration,
    /// [`END`].
    end: Duration,
    /// [`Child::kill`].
    kill: fn(&mut Child) -> std::io::Result<()>,
}

/// Run `names` in the children `child` makes of them, each a [`crate::run::check`], and hand every
/// line they print to `say`. A case has `limit` to answer in.
pub fn go_on(
    names: &[String],
    limit: Duration,
    child: impl Fn(&[String]) -> Command,
    say: impl FnMut(&str),
) -> Went {
    let bounds = Bounds {
        limit,
        end: END,
        kill: Child::kill,
    };
    go_on_in(names, &bounds, child, say)
}

/// [`go_on`] in `bounds`.
fn go_on_in(
    names: &[String],
    bounds: &Bounds,
    child: impl Fn(&[String]) -> Command,
    mut say: impl FnMut(&str),
) -> Went {
    let mut went = Went {
        compliant: true,
        ..Went::default()
    };
    // Every case behind the run has an answer, so their count is where it goes on.
    while went.stopped.is_none() && went.answers.len() < names.len() {
        let rest = &names[went.answers.len()..];
        let given = &rest[..rest.len().min(AT_ONCE)];
        went.stopped = one(given, bounds, child(given), &mut went, &mut say).err();
    }
    went.left = names[went.answers.len().min(names.len())..].to_vec();
    went.compliant &= went.stopped.is_none();
    went
}

/// The status `process` ends with within `end`.
fn ends(process: &mut Child, end: Duration) -> std::io::Result<Option<ExitStatus>> {
    let since = Instant::now();
    loop {
        let status = process.try_wait()?;
        if status.is_some() || since.elapsed() >= end {
            return Ok(status);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Run `command` over `given`, adding its answers to `went`, or say why the run stops behind it.
fn one(
    given: &[String],
    bounds: &Bounds,
    mut command: Command,
    went: &mut Went,
    say: &mut impl FnMut(&str),
) -> Result<(), String> {
    let said = |error: std::io::Error| format!("a child of the check: {error}");
    let (reader, writer) = std::io::pipe().map_err(said)?;
    // Both streams in one pipe, so a case's name comes ahead of its answer.
    command
        .stdout(writer.try_clone().map_err(said)?)
        .stderr(writer);
    let mut process = command.spawn().map_err(said)?;
    // The command holds the pipe's other end, and the reader ends once every such end is closed.
    drop(command);
    let (send, lines) = channel();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(reader).split(b'\n') {
            let Ok(line) = line else { break };
            if send.send((Instant::now(), line)).is_err() {
                break;
            }
        }
    });
    let behind = went.answers.len();
    let mut running: Option<String> = None;
    let mut since = Instant::now();
    let silent = loop {
        match lines.recv_timeout(bounds.limit.saturating_sub(since.elapsed())) {
            Ok((at, line)) => {
                let line = String::from_utf8_lossy(&line);
                say(&line);
                if let Some(name) = line.strip_prefix(STARTS) {
                    running = Some(name.to_owned());
                    since = at;
                } else if let Some((name, word)) =
                    (line.strip_prefix(ANSWERS)).and_then(|answer| answer.split_once(' '))
                {
                    went.answers.push((name.to_owned(), word.to_owned()));
                    running = None;
                    since = at;
                } else if at.duration_since(since) >= bounds.limit {
                    // A case may print without end and never answer.
                    break true;
                }
            }
            Err(RecvTimeoutError::Timeout) => break true,
            Err(RecvTimeoutError::Disconnected) => break false,
        }
    };
    let mut status = match silent {
        true => None,
        false => ends(&mut process, bounds.end).map_err(said)?,
    };
    if status.is_none() {
        (bounds.kill)(&mut process).map_err(said)?;
        status = ends(&mut process, bounds.end).map_err(said)?;
    }
    went.compliant &= status.is_some_and(|status| status.success());
    if let Some(name) = &running {
        let word = match status {
            Some(_) if silent => "no answer".to_owned(),
            None if silent => "no answer, the process does not end".to_owned(),
            None => "the process does not end".to_owned(),
            Some(status) if status.code() == Some(crate::gpu_fault::STOPPED) => {
                "GPU fault".to_owned()
            }
            Some(status) => format!("ended, {status}"),
        };
        say(&format!("{ANSWERS}{name} {word}"));
        went.answers.push((name.clone(), word));
    }
    let cases = went.answers.len() - behind;
    let at = format!("{cases} of its {} cases behind it", given.len());
    match (status, running) {
        (None, _) => Err(format!(
            "process {}, a child of the check, does not end though it was killed, {at}",
            process.id()
        )),
        (_, Some(name)) if silent => Err(format!(
            "{name} gave no answer in {} s",
            bounds.limit.as_secs()
        )),
        (_, None) if silent => Err(format!("a child of the check said nothing more, {at}")),
        (Some(status), None) if cases < given.len() => {
            Err(format!("a child of the check stopped, {at}: {status}"))
        }
        _ => Ok(()),
    }
}

// The children are `/bin/sh`, which only unix hosts have.
#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A check in a shell: a case answers its own name's first part, and `abort`, `fault` and
    /// `hang` are what they say. `quits` stops between two cases, `shuts` closes its output and
    /// stays, and `chats` prints on and on.
    const CHECK: &str = r#"
        for case; do
            echo "checking $case" >&2
            case $case in
                abort*) kill -ABRT $$ ;;
                fault*) exit 86 ;;
                hang*) exec sleep 5 ;;
                quits*) echo "checked $case exact"; exit 3 ;;
                shuts*) exec sleep 5 >/dev/null 2>&1 ;;
                chats*) while echo word; do sleep 0.05; done ;;
                *) echo "checked $case ${case%-*}"; echo "  a line below" ;;
            esac
        done"#;

    fn run(names: &[&str], limit: Duration) -> (Went, Vec<String>, usize) {
        let bounds = Bounds {
            limit,
            end: END,
            kill: Child::kill,
        };
        run_in(names, &bounds)
    }

    fn run_in(names: &[&str], bounds: &Bounds) -> (Went, Vec<String>, usize) {
        let names: Vec<String> = names.iter().map(|&name| name.to_owned()).collect();
        let mut said = Vec::new();
        let children = std::cell::Cell::new(0);
        let child = |given: &[String]| {
            children.set(children.get() + 1);
            let mut command = Command::new("/bin/sh");
            command.args(["-c", CHECK, "sh"]).args(given);
            command
        };
        let went = go_on_in(&names, bounds, child, |line| said.push(line.to_owned()));
        (went, said, children.get())
    }

    const LONG: Duration = Duration::from_secs(30);

    #[test]
    fn a_case_that_ends_its_process_costs_its_own_answer_alone() {
        let names = ["exact-1", "abort-1", "fault-1", "divergent-1", "exact-2"];
        let (went, said, children) = run(&names, LONG);
        let ended = "ended, signal: 6 (SIGABRT)";
        let words: Vec<&str> = went.answers.iter().map(|(_, word)| word.as_str()).collect();
        assert!(words[1].starts_with(ended), "{words:?}");
        assert_eq!(
            [words[0], words[2], words[3], words[4]],
            ["exact", "GPU fault", "divergent", "exact"]
        );
        let ran: Vec<&str> = went.answers.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(ran, names);
        assert!(!went.compliant && went.left.is_empty() && went.stopped.is_none());
        assert_eq!(children, 3);
        assert!(said.contains(&"checked fault-1 GPU fault".to_owned()));
        assert!(said.contains(&"  a line below".to_owned()));
        assert!(went.render().starts_with("     2 exact\n"));
    }

    #[test]
    fn a_case_without_an_answer_stops_the_run() {
        for case in ["hang-1", "chats-1"] {
            let (went, _, children) = run(&["exact-1", case, "exact-2"], Duration::from_secs(2));
            assert_eq!(went.answers[1], (case.into(), "no answer".into()));
            assert_eq!((went.left, children), (vec!["exact-2".to_owned()], 1));
            assert_eq!(went.stopped, Some(format!("{case} gave no answer in 2 s")));
            assert!(!went.compliant);
        }
        // The last case, behind which none is left, stops it as well.
        let (went, ..) = run(&["hang-1"], Duration::from_secs(1));
        assert!(went.left.is_empty() && went.stopped.is_some() && !went.compliant);
    }

    /// A process its driver holds outlives its kill, which a kill that does nothing stands in for.
    #[test]
    fn a_child_that_does_not_end_stops_the_run_and_is_left() {
        let bounds = Bounds {
            limit: Duration::from_secs(1),
            end: Duration::from_millis(200),
            kill: |_| Ok(()),
        };
        for (case, word) in [
            ("hang-1", "no answer, the process does not end"),
            ("shuts-1", "the process does not end"),
        ] {
            let began = Instant::now();
            let (went, said, children) = run_in(&["exact-1", case, "exact-2"], &bounds);
            assert!(
                began.elapsed() < Duration::from_secs(5),
                "{:?}",
                began.elapsed()
            );
            assert_eq!(went.answers[1], (case.to_owned(), word.to_owned()));
            assert_eq!(said.last(), Some(&format!("checked {case} {word}")));
            assert_eq!((went.left, children), (vec!["exact-2".to_owned()], 1));
            let stopped = went.stopped.expect("why it stopped");
            assert!(
                stopped.contains("does not end though it was killed"),
                "{stopped}"
            );
            assert!(!went.compliant);
        }
    }

    #[test]
    fn a_long_run_is_given_out_in_parts_and_a_child_that_quits_stops_it() {
        let names: Vec<String> = (0..=2 * AT_ONCE).map(|at| format!("exact-{at}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let (went, _, children) = run(&names, LONG);
        assert_eq!((went.answers.len(), children), (names.len(), 3));
        assert!(went.compliant);
        let (went, ..) = run(&["quits-1", "exact-1"], LONG);
        let stopped = went.stopped.expect("why it stopped");
        assert!(stopped.contains("1 of its 2 cases behind it"), "{stopped}");
        assert_eq!((went.answers.len(), went.left.len()), (1, 1));
        assert!(!went.compliant);
    }
}
