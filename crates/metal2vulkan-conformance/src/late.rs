//! Translations the host held up: what a replay does where a case's answer is a translator error of
//! [`Retry::Later`], the translator's deadline above all.
//!
//! The deadline is 20 seconds of wall time, so a thread the host stops for most of them (paging on
//! a machine out of memory) meets it over a translation of milliseconds. Such an answer says nothing
//! of the runtime, and the next need of the function asks the translator again
//! (`metal2vulkan::error::Error::retry`), so the replay asks the case again, once, and prints a line
//! that names the case, the wall time of its first run and the CPU time its thread took in it. A
//! first run of more than [`MOST_CPU`] did translate for long and is not asked again, nor is one
//! whose thread's CPU time the host does not tell; and more than [`MOST_CASES`] such cases in one
//! replay fail it.

use metal2vulkan::error::{Error, Retry};
use std::cell::Cell;
use std::time::{Duration, Instant};

/// The most CPU time the thread of a case's first run may have taken for the case to be asked again.
pub const MOST_CPU: Duration = Duration::from_secs(5);

/// The most cases of one replay that may be asked again.
pub const MOST_CASES: usize = 2;

thread_local! {
    /// Whether this thread met such an error since [`asked`] looked.
    static MET: Cell<bool> = const { Cell::new(false) };
}

/// Notes `error`, met by the case this thread runs.
pub(crate) fn meets(error: &Error) {
    if error.retry() == Retry::Later {
        MET.set(true);
    }
}

/// A case whose first run met such an error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Late {
    /// The case.
    pub case: String,
    /// The first run's wall time.
    pub wall: Duration,
    /// The CPU time its thread took, where the host tells it.
    pub cpu: Option<Duration>,
    /// Whether the case was asked again, and that run's answer is the replay's.
    pub again: bool,
}

impl std::fmt::Display for Late {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cpu = match self.cpu {
            Some(cpu) => format!("{:.1} s", cpu.as_secs_f64()),
            None => "unknown".to_owned(),
        };
        write!(
            out,
            "a translation of {} was not made in its time: its first run took {:.1} s of wall time \
             and {cpu} of its thread's CPU time, and it was {}asked again",
            self.case,
            self.wall.as_secs_f64(),
            if self.again { "" } else { "not " }
        )
    }
}

/// The answer of `run`, a run of `case` on this thread: its second where the first met an error of
/// [`Retry::Later`] and took no more than [`MOST_CPU`] by `cpu`, the thread's CPU time so far.
pub(crate) fn asked<T>(
    case: &str,
    cpu: impl Fn() -> Option<Duration>,
    mut run: impl FnMut() -> T,
) -> (T, Option<Late>) {
    MET.set(false);
    let (began, before) = (Instant::now(), cpu());
    let answer = run();
    if !MET.take() {
        return (answer, None);
    }
    let took = (cpu().zip(before)).map(|(now, before)| now.saturating_sub(before));
    let late = Late {
        case: case.to_owned(),
        wall: began.elapsed(),
        cpu: took,
        again: took.is_some_and(|took| took <= MOST_CPU),
    };
    match late.again {
        true => (run(), Some(late)),
        false => (answer, Some(late)),
    }
}

/// What a replay prints last of its `late` cases, empty where it had none.
pub fn lines(late: &[Late]) -> String {
    if late.is_empty() {
        return String::new();
    }
    let mut out = String::from("\n");
    for one in late {
        out.push_str(&format!("{one}\n"));
    }
    out.push_str(&format!(
        "{} case(s) met a translation not made in its time; {}\n",
        late.len(),
        match few(late) {
            true => "the host held them up, and each was asked again",
            false => "that is not the host's to answer for",
        }
    ));
    out
}

/// Whether the `late` cases of a replay do not fail it: no more than [`MOST_CASES`], each asked
/// again. What the second run answered is the case's row, held to the ledger as any other.
pub fn few(late: &[Late]) -> bool {
    late.len() <= MOST_CASES && late.iter().all(|late| late.again)
}

/// This thread's CPU time so far, where the host tells it.
pub(crate) fn thread_cpu() -> Option<Duration> {
    #[cfg(unix)]
    return clock(libc::CLOCK_THREAD_CPUTIME_ID);
    #[cfg(not(unix))]
    None
}

/// What the host's clock `of` says.
#[cfg(unix)]
pub(crate) fn clock(of: libc::clockid_t) -> Option<Duration> {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `clock_gettime` writes the one `timespec` it is given and reads nothing else.
    let answered = unsafe { libc::clock_gettime(of, &mut now) };
    let seconds = u64::try_from(now.tv_sec).ok()?;
    let nanos = u32::try_from(now.tv_nsec).ok()?;
    (answered == 0).then(|| Duration::new(seconds, nanos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal2vulkan::error::BudgetExceeded;

    /// Runs a case whose first `late` runs meet the translator's deadline and whose thread takes
    /// `cpu` a run: how many runs there were, the answer (the run's number), and what it was.
    fn ran(late: usize, cpu: Option<Duration>) -> (usize, usize, Option<Late>) {
        let (runs, spent) = (Cell::new(0), Cell::new(Duration::ZERO));
        let clock = || cpu.map(|_| spent.get());
        let (answer, late) = asked("a-case", clock, || {
            runs.set(runs.get() + 1);
            spent.set(spent.get() + cpu.unwrap_or_default());
            if runs.get() <= late {
                let error = metal2vulkan_runtime::Error::Translation {
                    error: Error::Budget(BudgetExceeded::Time),
                    functions: Box::default(),
                };
                let _ = crate::case::Failure::of_rt(&error);
            }
            runs.get()
        });
        (runs.get(), answer, late)
    }

    /// A case whose translation the host held up is asked once more, and that run's answer is the
    /// replay's, late again or not. One that met no such error runs once, and so does one whose
    /// thread worked for long or whose CPU time is not told, which fails the replay.
    #[test]
    fn a_case_the_host_held_up_is_asked_once_more() {
        let short = Some(Duration::from_millis(700));
        assert_eq!(ran(0, short), (1, 1, None));
        for late in [1, 2] {
            let (runs, answer, met) = ran(late, short);
            assert_eq!((runs, answer), (2, 2));
            let met = met.expect("a late case");
            assert_eq!((met.cpu, met.again), (short, true));
            assert!(few(std::slice::from_ref(&met)));
            let said = lines(&[met]);
            assert!(said.contains("a-case") && said.contains("0.7 s"), "{said}");
            assert!(said.ends_with("each was asked again\n"), "{said}");
        }
        for cpu in [Some(MOST_CPU + Duration::from_millis(1)), None] {
            let (runs, answer, met) = ran(1, cpu);
            assert_eq!((runs, answer), (1, 1));
            let met = met.expect("a late case");
            assert!(!met.again && !few(&[met]));
        }
    }

    /// The third such case of a replay fails it.
    #[test]
    fn more_than_two_such_cases_fail_a_replay() {
        let one = ran(1, Some(Duration::ZERO)).2.expect("a late case");
        assert!(few(&vec![one.clone(); MOST_CASES]));
        assert!(!few(&vec![one; MOST_CASES + 1]));
        assert_eq!(lines(&[]), "");
    }

    /// An error the translator answers alike every time is not met as late.
    #[test]
    fn an_answer_of_the_translators_is_not_late() {
        MET.set(false);
        meets(&Error::LimitExceeded(metal2vulkan::error::Limit::WorkUnits));
        assert!(!MET.get());
    }
}
