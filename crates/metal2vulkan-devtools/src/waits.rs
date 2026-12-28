//! Waits a loaded host holds up.
//!
//! A CPU device compiles and runs a command buffer's work in the process that waits for it, so a
//! test's or a case's wait may pass its bound of wall time with nothing wrong: a compile of half a
//! minute took more than a minute on a machine with twice as many threads at work as it has. A wait
//! here ([`waited`]) goes on past its bound while the process still works, by the CPU time it gets,
//! until it had [`HANGS`] of it. One for what never comes ends at its bound, since nothing works for
//! it.

use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

/// The most CPU time a process gets for one thing it waits for: what takes more runs for ever.
pub const HANGS: Duration = Duration::from_secs(150);

/// This process's CPU time so far, where the host tells it.
pub fn process_cpu() -> Option<Duration> {
    #[cfg(unix)]
    return clock(libc::CLOCK_PROCESS_CPUTIME_ID);
    #[cfg(not(unix))]
    None
}

/// This thread's CPU time so far, where the host tells it.
pub fn thread_cpu() -> Option<Duration> {
    #[cfg(unix)]
    return clock(libc::CLOCK_THREAD_CPUTIME_ID);
    #[cfg(not(unix))]
    None
}

/// The CPU time of this process's other threads so far, where the host tells it: what a thread that
/// looks again and again for what it waits for goes by, whose own looks are no work.
pub fn others_cpu() -> Option<Duration> {
    Some(process_cpu()?.saturating_sub(thread_cpu()?))
}

/// What the host's clock `of` says.
#[cfg(unix)]
fn clock(of: libc::clockid_t) -> Option<Duration> {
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

/// Whether what a process waits for, silent for `silent` once more, may be held up by its host
/// alone, by the process's CPU time as the wait `began`, `silent` ago (`before`) and `now`. It gets
/// some, which a wait for what never comes does not, and had less than `most` in all, which work that
/// runs for ever has.
fn still_works(
    [began, before, now]: [Option<Duration>; 3],
    (silent, most): (Duration, Duration),
) -> bool {
    let since = |then: Option<Duration>| Some(now?.saturating_sub(then?));
    since(before).is_some_and(|got| got > silent / 20)
        && since(began).is_some_and(|spent| spent < most)
}

/// What a `period` brings, each of which looks for it for the `silent` it is given, or `None` after
/// the first that brought nothing and over which the process no longer worked by `cpu`, its CPU time
/// so far, or by which it had `most` of it.
pub fn waited<T>(
    (silent, most): (Duration, Duration),
    cpu: impl Fn() -> Option<Duration>,
    mut period: impl FnMut(Duration) -> Option<T>,
) -> Option<T> {
    let began = cpu();
    let mut before = began;
    loop {
        if let Some(brought) = period(silent) {
            return Some(brought);
        }
        let now = cpu();
        if !still_works([began, before, now], (silent, most)) {
            return None;
        }
        before = now;
    }
}

/// What `arrives` brings, by [`waited`]'s rule.
///
/// # Errors
///
/// `RecvTimeoutError` as `Receiver::recv_timeout` answers it.
pub fn brought<T>(
    arrives: &Receiver<T>,
    limits: (Duration, Duration),
    cpu: impl Fn() -> Option<Duration>,
) -> Result<T, RecvTimeoutError> {
    waited(limits, cpu, |silent| match arrives.recv_timeout(silent) {
        Err(RecvTimeoutError::Timeout) => None,
        next => Some(next),
    })
    .unwrap_or(Err(RecvTimeoutError::Timeout))
}

/// What this process's threads do now, for the message of a wait that ends with nothing: how many
/// are in each state and at each place in the kernel, as Linux tells them (`D` waits for a disk or a
/// driver, `S` for another thread or for time). Empty on another system.
pub fn threads() -> String {
    let mut at = std::collections::BTreeMap::<String, usize>::new();
    for task in std::fs::read_dir("/proc/self/task")
        .into_iter()
        .flatten()
        .flatten()
    {
        let read = |file: &str| std::fs::read_to_string(task.path().join(file)).unwrap_or_default();
        // The state is the first word behind the name, which stands in brackets and may hold any.
        let stat = read("stat");
        let state = stat
            .rsplit(") ")
            .next()
            .and_then(|rest| rest.split(' ').next());
        let line = [
            read("comm").trim(),
            state.unwrap_or("?"),
            read("wchan").trim(),
        ]
        .join(" ");
        *at.entry(line).or_default() += 1;
    }
    let lines: Vec<String> = at.iter().map(|(line, n)| format!("{n} x {line}")).collect();
    lines.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// The bug class: work that a loaded host gave little of a processor counted as hanging, and
    /// turned a suite red.
    #[test]
    fn work_hangs_by_what_it_was_given_not_by_the_time_that_passed() {
        let at = |seconds: [u64; 3]| {
            let cpu = seconds.map(|seconds| Some(Duration::from_secs(seconds)));
            still_works(cpu, (HANGS, HANGS))
        };
        // Held up: 40 seconds of a processor in each of the first three periods.
        assert!(at([5, 5, 45]));
        assert!(at([5, 45, 85]));
        assert!(at([5, 85, 125]));
        // It waits for what never comes, from the start or behind some work.
        assert!(!at([5, 5, 5]));
        assert!(!at([5, 45, 46]));
        // It ran for all of a period, or for as long in parts.
        assert!(!at([5, 5, 155]));
        assert!(!at([5, 125, 165]));
        // A host that tells no such time.
        assert!(!still_works([None; 3], (HANGS, HANGS)));
    }

    /// This process's clock goes on with this thread's work, and the other threads' does not.
    #[cfg(unix)]
    #[test]
    fn a_threads_own_work_is_not_the_others() {
        let (process, own, others) = (process_cpu(), thread_cpu(), others_cpu());
        let work = Duration::from_millis(50);
        while thread_cpu().unwrap() < own.unwrap() + work {}
        assert!(process_cpu().unwrap() >= process.unwrap() + work);
        let others = others_cpu().unwrap().saturating_sub(others.unwrap());
        // Under `cargo test` another test's thread works beside this one.
        assert!(
            others < work || std::env::var_os("NEXTEST").is_none(),
            "{others:?}"
        );
    }

    /// A wait whose process has the CPU times `cpu`, in seconds, as it begins and at the end of each
    /// period, and for which something arrives after `arrives` periods: whether it brought it, and
    /// after how many periods.
    fn waits(cpu: &[u64], arrives: Option<usize>) -> (bool, usize) {
        let (sent, received) = std::sync::mpsc::channel();
        let looked = Cell::new(0);
        let clock = || {
            let at = looked.replace(looked.get() + 1);
            if Some(at) == arrives {
                sent.send(()).unwrap();
            }
            Some(Duration::from_secs(cpu[at]))
        };
        let brought = brought(&received, (Duration::from_millis(1), HANGS), clock);
        (brought.is_ok(), looked.get() - 1)
    }

    /// A wait goes on over the periods in which its process works, and brings what arrives late. It
    /// ends after the first period without work, and once the process had [`HANGS`] of CPU time.
    #[test]
    fn a_wait_goes_on_while_its_process_works() {
        assert_eq!(waits(&[5, 25, 45], Some(2)), (true, 2));
        assert_eq!(waits(&[5, 5], None), (false, 1));
        assert_eq!(waits(&[5, 45, 45], None), (false, 2));
        assert_eq!(waits(&[5, 65, 125, 185], None), (false, 3));
    }

    /// Linux names this thread among the process's, and that it runs.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_wait_that_ends_says_what_the_threads_do() {
        let threads = threads();
        assert!(threads.contains(" R "), "{threads}");
    }
}
