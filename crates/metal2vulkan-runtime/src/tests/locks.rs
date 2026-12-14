//! The lock budget: the locked instructions an encoder call executes, counted as the difference
//! between a recording of `2n` commands and one of `n`, over the `n` added; where the commit of
//! an added command does work of its own, which takes locks off the encoder calls, the encodings
//! alone are counted, against a control's ([`Locks::per_added_over`]). A locked instruction
//! between two recorded commands flushes a write-combining command stream (on a discrete Radeon,
//! about 490 ns each), so an encoder call's success path executes none (the runtime's README,
//! "Encoder calls"). The count is the whole test process's in user space: the encoding thread's,
//! the runtime's threads' and the driver's, whose locks per added command count as much.
//!
//! A node names the event that counts locked instructions on its CPU in `M2V_LOCK_EVENT`, as
//! `perf` names a raw event, or one per core type joined by commas
//! (`metal2vulkan_devtools::instructions::ProcessEvent`): `cpu_core/r21d0,cpu_atom/r21d0` (an
//! Intel hybrid CPU's locked loads on both its core types, `MEM_INST_RETIRED.LOCK_LOADS` and
//! `MEM_UOPS_RETIRED.LOCK_LOADS`) or `r1e25` (a Zen 4 core's locked instructions). The budget is
//! counted in an optimised build alone (`crate::tests::budget`). A test in an unoptimised build,
//! or on a node that names no event, counts nothing and passes, and says so in two lines:
//! `INSTRUCTIONS-NOT-MEASURED LOCKS <test>: ...` with the reason (`unoptimised build`, or `not
//! counted, the node names no ...`), and the matrix's `M2V-MATRIX uncounted lock_budget/<key>`,
//! which shows its leg as not counted.
//!
//! The devices are opened on an instance without the validation layer ([`Locks::each_device`]):
//! the layer takes a lock of its own on every command it checks, 74 locked instructions a draw on
//! the Radeon RX 7900 XTX and the RTX 2080, which would be all the count read.

use crate::tests::budget;
use crate::tests::labels::Label;
use crate::{Device, Instance};
use metal2vulkan_devtools::instructions::{pin_this_thread, ProcessEvent, NOT_MEASURED};

/// The variable naming the node's locked-instruction event.
const EVENT: &str = "M2V_LOCK_EVENT";
/// Measured pairs of a recording of `n` and one of `2n` commands, after the warm-up.
const ROUNDS: usize = 7;
/// The most locked instructions an added command may add, the least of the rounds' counts each:
/// one value on every device. A site of the runtime's that runs per command adds 1 or more, and
/// the drivers' own growth stays far below it (0.14 per added bound draw on Intel's Iris Xe, its
/// highest measured).
const BOUND: f64 = 0.25;

/// The node's locked-instruction counter, for the whole process from its opening.
pub(crate) struct Locks {
    test: Label,
    name: String,
    event: ProcessEvent,
}

impl Locks {
    /// The counter of the event the node names, with this thread, and so every thread it starts
    /// after, pinned to the CPUs its units count on; `None` in an unoptimised build or where the
    /// node names none, which the test `test`, of the matrix's record `lock_budget/<key>`, prints
    /// as not counted. Opened after the pin, so no thread of the process runs where its units do
    /// not count, and before the test makes its instance, so the runtime's and the driver's
    /// threads count.
    pub(crate) fn open(test: Label, key: &str) -> Option<Locks> {
        let reader = format!("LOCKS {test}");
        let name = if budget::optimised(&reader) {
            let name = std::env::var(EVENT).ok();
            if name.is_none() {
                println!("{NOT_MEASURED} {reader}: not counted, the node names no {EVENT}");
            }
            name
        } else {
            None
        };
        let Some(name) = name else {
            println!("M2V-MATRIX uncounted lock_budget/{key}");
            return None;
        };
        let open =
            || ProcessEvent::new(&name).unwrap_or_else(|error| panic!("{EVENT}={name}: {error}"));
        let cpus = open().cpus().to_vec();
        if !cpus.is_empty() {
            pin_this_thread(&cpus)
                .unwrap_or_else(|error| panic!("pinning to {name}'s CPUs: {error}"));
        }
        let event = open();
        Some(Locks { test, name, event })
    }

    /// Each device of the cfg's kind, as `each_device` opens it, under the label the counter was
    /// opened with, on an instance without the validation layer: the test fails where a device
    /// lists the layer active, since its locks would be the count.
    pub(crate) fn each_device(&self, body: impl FnMut(&str, &Instance, Device)) {
        let instance = crate::tests::validation::unlayered(self.test.name());
        crate::tests::command::on_device::on_each_device(self.test, &instance, body);
    }

    /// What `work` returned, and the locked instructions the process executed while it ran.
    fn count<R>(&self, work: impl FnOnce() -> R) -> (R, u64) {
        let before = self.event.read().expect("reading the lock counter");
        let done = work();
        let count = self.event.read().expect("reading the lock counter") - before;
        (done, count)
    }

    /// Records, through `record`, `2n` commands of kind `what` twice to warm every ring, list and
    /// pool to the longer recording's size, then [`ROUNDS`] pairs of `n` and `2n`; prints the
    /// locked instructions per added command, the least count of each length's against the
    /// other's, with every round's, and the matrix's `locks lock_budget/<key>` record of it per
    /// million added commands (none below 0), and asserts it is at most [`BOUND`].
    pub(crate) fn per_added(
        &self,
        device: &str,
        (what, key): (&str, &str),
        n: u32,
        mut record: impl FnMut(u32),
    ) {
        record(2 * n);
        record(2 * n);
        let mut short = Vec::with_capacity(ROUNDS);
        let mut long = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            short.push(self.count(|| record(n)).1);
            long.push(self.count(|| record(2 * n)).1);
        }
        let least = |counts: &[u64]| *counts.iter().min().expect("a round") as f64;
        let added = (least(&long) - least(&short)) / f64::from(n);
        let each: Vec<f64> = (short.iter().zip(&long))
            .map(|(&short, &long)| (long as f64 - short as f64) / f64::from(n))
            .collect();
        let spread = (each.iter().copied()).fold((f64::MAX, f64::MIN), |(low, high), round| {
            (low.min(round), high.max(round))
        });
        println!(
            "LOCKS {device}: {added:.4} locked instructions per added {what} ({} {what}s less {n}, \
             least of {ROUNDS} rounds each; the rounds' {:.4} to {:.4}; {short:?} and {long:?}; \
             {})",
            2 * n,
            spread.0,
            spread.1,
            self.name
        );
        println!(
            "M2V-MATRIX locks lock_budget/{key} {}",
            (added.max(0.0) * 1e6).round() as u64
        );
        budget::measured(self.test.name(), device);
        assert!(
            added <= BOUND,
            "{device}: {added:.4} locked instructions per added {what}, over the budget's {BOUND}"
        );
    }

    /// [`per_added`](Self::per_added) of the encoding alone, against a control: `encode` encodes
    /// `count` commands of the test's kind (`control` false) or of the control's (`control` true)
    /// into what it returns, counted, and `finish` commits and waits for that, uncounted. Encodes
    /// `2n` of each twice to warm every ring, list and pool, then [`ROUNDS`] rounds of `n` and `2n`
    /// of each; prints the locked instructions per added command of each kind, the least count
    /// of each length's against the other's, and how far the test's exceeds the control's, with
    /// every round's, and the matrix's `locks lock_budget/<key>` record of that excess per million
    /// added commands (none below 0), and returns the excess, which [`within`](Self::within)
    /// holds to [`BOUND`] once the caller has printed what it measured beside it.
    pub(crate) fn per_added_over<T>(
        &self,
        device: &str,
        (what, key): (&str, &str),
        n: u32,
        mut encode: impl FnMut(bool, u32) -> T,
        mut finish: impl FnMut(bool, T),
    ) -> f64 {
        for control in [false, true] {
            for _ in 0..2 {
                let encoded = encode(control, 2 * n);
                finish(control, encoded);
            }
        }
        // Each kind's counts, the test's then the control's, of `n` then `2n` commands.
        let mut counts: [[Vec<u64>; 2]; 2] = Default::default();
        for _ in 0..ROUNDS {
            for control in [false, true] {
                for (at, length) in [n, 2 * n].into_iter().enumerate() {
                    let (encoded, count) = self.count(|| encode(control, length));
                    finish(control, encoded);
                    counts[usize::from(control)][at].push(count);
                }
            }
        }
        let least = |counts: &[u64]| *counts.iter().min().expect("a round") as f64;
        let added = |[short, long]: &[Vec<u64>; 2]| (least(long) - least(short)) / f64::from(n);
        let (test, control) = (added(&counts[0]), added(&counts[1]));
        let beyond = test - control;
        println!(
            "LOCKS {device}: {beyond:.4} locked instructions per added {what} beyond the \
             control's ({test:.4} against {control:.4} per added command, the encoding alone; \
             {} less {n}, least of {ROUNDS} rounds each; the test's {:?} and {:?}, the \
             control's {:?} and {:?}; {})",
            2 * n,
            counts[0][0],
            counts[0][1],
            counts[1][0],
            counts[1][1],
            self.name
        );
        println!(
            "M2V-MATRIX locks lock_budget/{key} {}",
            (beyond.max(0.0) * 1e6).round() as u64
        );
        budget::measured(self.test.name(), device);
        beyond
    }

    /// Asserts that `beyond`, the locked instructions per added `what` beyond a control's
    /// ([`per_added_over`](Self::per_added_over)), is at most [`BOUND`].
    pub(crate) fn within(&self, device: &str, what: &str, beyond: f64) {
        assert!(
            beyond <= BOUND,
            "{device}: {beyond:.4} locked instructions per added {what} beyond the control's, over \
             the budget's {BOUND}"
        );
    }
}
