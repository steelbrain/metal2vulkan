//! How much memory a run of one case on a Mac may hold: past that it ends itself.
//!
//! A case is recorded on a Mac's one GPU, in a process of its own, beside whatever else the machine
//! does. One that holds `MOST` makes objects without an end, so a thread that looks ten times a
//! second ends the process there with the status `PAST` and says why. A run elsewhere has no
//! bound: a row drawn by lot may shrink there ([`crate::scene::Bench::parted`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The most bytes a run on a Mac holds.
const MOST: u64 = 2 << 30;

/// The status of a run that held more.
const PAST: i32 = 75;

/// The most bytes a look has found.
static SEEN: AtomicU64 = AtomicU64::new(0);

/// The most bytes this process held at a look of [`bound`]'s thread, or none where none looks.
pub fn seen() -> Option<u64> {
    Some(SEEN.load(Ordering::Relaxed)).filter(|&seen| seen > 0)
}

/// The bound of a run on the operating system `os`.
fn most(os: &str) -> Option<u64> {
    (os == "macos").then_some(MOST)
}

/// Ends this process once it holds more than a run on this system may.
pub fn bound() {
    let Some(most) = most(std::env::consts::OS) else {
        return;
    };
    std::thread::spawn(move || {
        let looks = || held().inspect(|&held| _ = SEEN.fetch_max(held, Ordering::Relaxed));
        if let Some(held) = past(most, looks, Duration::from_millis(100)) {
            eprintln!(
                "conformance: ended itself: it holds {held} bytes, past the {most} a run here may"
            );
            std::process::exit(PAST);
        }
    });
}

/// The first of what `held` answers, asked `every` so often, that is more than `most`; `None` once it
/// answers none.
fn past(most: u64, mut held: impl FnMut() -> Option<u64>, every: Duration) -> Option<u64> {
    loop {
        let held = held()?;
        if held > most {
            return Some(held);
        }
        std::thread::sleep(every);
    }
}

/// The bytes this process holds, those of its GPU's objects among them, or none where the system does
/// not say.
#[cfg(target_os = "macos")]
fn held() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v2>::zeroed();
    // SAFETY: the call writes a `rusage_info_v2`, which its flavour names, into `usage`, and zeros are
    // one.
    let usage = unsafe {
        let answer = libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V2,
            usage.as_mut_ptr().cast(),
        );
        (answer == 0).then(|| usage.assume_init())
    };
    usage.map(|usage| usage.ri_phys_footprint)
}

/// The bytes this process holds, or none where the system does not say.
#[cfg(not(target_os = "macos"))]
fn held() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))?;
    let kibibytes: u64 = line.trim().strip_suffix(" kB")?.trim().parse().ok()?;
    Some(1024 * kibibytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run on a Mac has a bound, a run elsewhere none, and what holds more than it is found at the
    /// first look past it.
    #[test]
    fn a_run_on_a_mac_ends_past_its_bound() {
        assert_eq!(most("macos"), Some(MOST));
        assert!(["linux", "windows"].map(most).iter().all(Option::is_none));
        let mut looks = [1, MOST, MOST + 1, 5].into_iter();
        assert_eq!(past(MOST, || looks.next(), Duration::ZERO), Some(MOST + 1));
        assert_eq!(looks.next(), Some(5), "it looks no more");
        assert_eq!(past(MOST, || None, Duration::ZERO), None);
    }

    /// What this process holds grows by what it takes.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn what_a_process_holds_is_read() {
        let before = held().expect("the system says");
        let taken = vec![1_u8; 64 << 20];
        let after = held().expect("the system says");
        assert!(after >= before + (48 << 20), "{before} then {after}");
        assert_eq!(taken[taken.len() - 1], 1);
    }
}
