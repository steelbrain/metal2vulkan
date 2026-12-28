//! `check --go-on`: a check that goes on behind a case that ends the process.
//!
//! A Metal driver under test can fault its GPU ([`crate::gpu_fault`]), abort, or never answer, and
//! each ends the process that runs the case. So the cases run in children of the command, one child
//! for as many of them as it gets through, and the next one starts behind the case that ended it.
//!
//! A case without an answer within its time stops the whole run: its command buffer may still hold
//! the GPU, which every later case, and the desktop, would then wait for.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::process::Command;
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::{Duration, Instant};

use crate::run::{ANSWERS, STARTS};

/// How many cases one child is given at most: their names are its arguments, which a system bounds.
const AT_ONCE: usize = 100;

/// The time a case has to answer where the command names none: a driver that compiles slowly can
/// take a minute and more over one case's shaders.
pub const LIMIT: Duration = Duration::from_secs(180);

/// What a run in children came to.
#[derive(Debug, Default, PartialEq)]
pub struct Went {
    /// Each case that ran and its verdict's word, or how it ended its process.
    pub answers: Vec<(String, String)>,
    /// The cases that did not run, behind one that gave no answer in time.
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

/// Run `names` in the children `child` makes of them, each a [`crate::run::check`], and hand every
/// line they print to `say`. A case has `limit` to answer in.
pub fn go_on(
    names: &[String],
    limit: Duration,
    child: impl Fn(&[String]) -> Command,
    mut say: impl FnMut(&str),
) -> Result<Went, String> {
    let mut went = Went {
        compliant: true,
        ..Went::default()
    };
    let mut rest = names;
    while !rest.is_empty() {
        let given = &rest[..rest.len().min(AT_ONCE)];
        let ran = one(given, limit, child(given), &mut went, &mut say)?;
        rest = &rest[ran.cases..];
        if ran.silent {
            went.left = rest.to_vec();
            break;
        }
    }
    Ok(went)
}

/// What one child did.
struct Ran {
    /// How many of its cases are behind it, the one that ended it among them.
    cases: usize,
    /// Whether it was stopped for a case without an answer.
    silent: bool,
}

/// Run `command` over `given`, adding its answers to `went`.
fn one(
    given: &[String],
    limit: Duration,
    mut command: Command,
    went: &mut Went,
    say: &mut impl FnMut(&str),
) -> Result<Ran, String> {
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
            if send.send(line).is_err() {
                break;
            }
        }
    });
    let mut cases = 0;
    let mut running: Option<String> = None;
    let mut since = Instant::now();
    let silent = loop {
        match lines.recv_timeout(limit.saturating_sub(since.elapsed())) {
            Ok(line) => {
                let line = String::from_utf8_lossy(&line);
                say(&line);
                if let Some(name) = line.strip_prefix(STARTS) {
                    running = Some(name.to_owned());
                    since = Instant::now();
                } else if let Some((name, word)) =
                    (line.strip_prefix(ANSWERS)).and_then(|answer| answer.split_once(' '))
                {
                    went.answers.push((name.to_owned(), word.to_owned()));
                    cases += 1;
                    running = None;
                    since = Instant::now();
                }
            }
            Err(RecvTimeoutError::Timeout) => break true,
            Err(RecvTimeoutError::Disconnected) => break false,
        }
    };
    if silent {
        process.kill().map_err(said)?;
    }
    let status = process.wait().map_err(said)?;
    went.compliant &= status.success();
    if let Some(name) = running {
        let word = if silent {
            "no answer".to_owned()
        } else if status.code() == Some(crate::gpu_fault::STOPPED) {
            "GPU fault".to_owned()
        } else {
            format!("ended, {status}")
        };
        say(&format!("{ANSWERS}{name} {word}"));
        went.answers.push((name, word));
        cases += 1;
    } else if silent || cases < given.len() {
        return Err(format!(
            "a child of the check stopped between two cases, {cases} of {} behind it: {status}",
            given.len()
        ));
    }
    Ok(Ran { cases, silent })
}

// The children are `/bin/sh`, which only unix hosts have.
#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A check in a shell: a case answers its own name's first part, and `abort`, `fault` and
    /// `hang` are what they say.
    const CHECK: &str = r#"
        for case; do
            echo "checking $case" >&2
            case $case in
                abort*) kill -ABRT $$ ;;
                fault*) exit 86 ;;
                hang*) exec sleep 60 ;;
                quits*) echo "checked $case exact"; exit 3 ;;
                *) echo "checked $case ${case%-*}"; echo "  a line below" ;;
            esac
        done"#;

    fn run(names: &[&str], limit: Duration) -> (Result<Went, String>, Vec<String>, usize) {
        let names: Vec<String> = names.iter().map(|&name| name.to_owned()).collect();
        let mut said = Vec::new();
        let children = std::cell::Cell::new(0);
        let child = |given: &[String]| {
            children.set(children.get() + 1);
            let mut command = Command::new("/bin/sh");
            command.args(["-c", CHECK, "sh"]).args(given);
            command
        };
        let went = go_on(&names, limit, child, |line| said.push(line.to_owned()));
        (went, said, children.get())
    }

    const LONG: Duration = Duration::from_secs(30);

    #[test]
    fn a_case_that_ends_its_process_costs_its_own_answer_alone() {
        let names = ["exact-1", "abort-1", "fault-1", "divergent-1", "exact-2"];
        let (went, said, children) = run(&names, LONG);
        let went = went.expect("a run");
        let ended = "ended, signal: 6 (SIGABRT)";
        let words: Vec<&str> = went.answers.iter().map(|(_, word)| word.as_str()).collect();
        assert!(words[1].starts_with(ended), "{words:?}");
        assert_eq!(
            [words[0], words[2], words[3], words[4]],
            ["exact", "GPU fault", "divergent", "exact"]
        );
        let ran: Vec<&str> = went.answers.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(ran, names);
        assert!(!went.compliant && went.left.is_empty());
        assert_eq!(children, 3);
        assert!(said.contains(&"checked fault-1 GPU fault".to_owned()));
        assert!(said.contains(&"  a line below".to_owned()));
        assert!(went.render().starts_with("     2 exact\n"));
    }

    #[test]
    fn a_case_without_an_answer_stops_the_run() {
        let (went, _, children) = run(&["exact-1", "hang-1", "exact-2"], Duration::from_secs(2));
        let went = went.expect("a run");
        assert_eq!(went.answers[1], ("hang-1".into(), "no answer".into()));
        assert_eq!(
            (went.left.as_slice(), children),
            (&["exact-2".into()][..], 1)
        );
        assert!(!went.compliant);
    }

    #[test]
    fn a_long_run_is_given_out_in_parts_and_a_child_that_quits_is_an_error() {
        let names: Vec<String> = (0..=2 * AT_ONCE).map(|at| format!("exact-{at}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let (went, _, children) = run(&names, LONG);
        let went = went.expect("a run");
        assert_eq!((went.answers.len(), children), (names.len(), 3));
        assert!(went.compliant);
        let (went, ..) = run(&["quits-1", "exact-1"], LONG);
        assert!(went.unwrap_err().contains("1 of 2 behind it"));
    }
}
