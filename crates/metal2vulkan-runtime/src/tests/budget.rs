//! The instruction budgets' rule: a device test that holds a count of instructions to a bar
//! measures only in an optimised build. An unoptimised build counts other code: on lavapipe (Mesa
//! 26.2.4) a dispatch of twelve slots retired about 74 000 instructions unoptimised with serde
//! 1.0.229 in the lock and about 82 000 with 1.0.230, though no call on its path reaches serde,
//! and about 3 150 optimised with either. So in an unoptimised build such a test prints
//! `INSTRUCTIONS-NOT-MEASURED <device>: unoptimised build` and passes. The build is decided when
//! the test compiles, by `debug_assertions`, which an optimised profile leaves off.
//!
//! Lavapipe's counts and bars are those of the profile `budgets` (`.cargo/config.toml`), release
//! with this crate in one codegen unit: in the default units a small draw's count moved by 14 at a
//! commit that changed no function of a draw.
//!
//! Having measured, a budget test prints `INSTRUCTIONS-MEASURED <test> <device>: optimised build`
//! ([`measured`]). Where the device lacks what the test runs, by the runtime's own typed refusal, it
//! prints `INSTRUCTIONS-NOT-OFFERED <test> <device>: <what>` ([`not_offered`]).
//! `scripts/instruction-budgets` runs the budget tests in a release build and fails unless every test
//! it ran printed one of those two lines and none printed `INSTRUCTIONS-NOT-MEASURED`.
//!
//! A budget whose count moves from process to process, one process keeping one of a few values
//! through its rounds, measures in child processes ([`counts_in_children`]) and holds the least of
//! their counts to its bar.

use crate::tests::validation::test_name;
use crate::Device;
use ash::vk;
use metal2vulkan_devtools::instructions::{InstructionCounter, NOT_MEASURED};

/// The word that opens a budget test's line saying it measured, with the test and the device.
const MEASURED: &str = "INSTRUCTIONS-MEASURED";

/// Whether this build measures a budget: true in an optimised build; in an unoptimised one,
/// false, after the line saying device `name`'s count was not measured.
pub(crate) fn optimised(name: &str) -> bool {
    if cfg!(debug_assertions) {
        println!("{NOT_MEASURED} {name}: unoptimised build");
        return false;
    }
    true
}

/// The calling thread's instruction counter for a budget on device `name`: [`open`]'s, in an
/// optimised build ([`optimised`]); `None` in an unoptimised one.
pub(crate) fn counter(name: &str) -> Option<InstructionCounter> {
    optimised(name).then(|| open(name)).flatten()
}

/// The calling thread's instruction counter, for any count on device `name`; `None` where the
/// kernel refuses it (off Linux, for one), after the line saying the count was not measured and
/// the refusal.
pub(crate) fn open(name: &str) -> Option<InstructionCounter> {
    (InstructionCounter::new())
        .map_err(|error| println!("{NOT_MEASURED} {name}: {error}"))
        .ok()
}

/// Prints the line saying the budget test this thread runs measured on device `name` in an
/// optimised build.
pub(crate) fn measured(name: &str) {
    println!("{MEASURED} {} {name}: optimised build", test_name());
}

/// Prints the line saying device `name` lacks `what`, which the budget test this thread runs needs,
/// so there is nothing to count.
pub(crate) fn not_offered(name: &str, what: &str) {
    println!("INSTRUCTIONS-NOT-OFFERED {} {name}: {what}", test_name());
}

/// A bar for each driver measured, for a count most of which is the driver's own work: one bar for
/// all would be the costliest driver's, under which the runtime's own work could grow to several
/// times itself on the others unseen.
#[derive(Clone, Copy)]
pub(crate) struct DriverBars {
    pub(crate) radv: u64,
    pub(crate) anv: u64,
    pub(crate) nvidia: u64,
}

impl DriverBars {
    /// The bar of `device`'s driver; the highest of them on a driver with none of its own.
    pub(crate) fn of(self, device: &Device) -> u64 {
        match driver(device) {
            vk::DriverId::MESA_RADV => self.radv,
            vk::DriverId::INTEL_OPEN_SOURCE_MESA => self.anv,
            vk::DriverId::NVIDIA_PROPRIETARY => self.nvidia,
            _ => self.radv.max(self.anv).max(self.nvidia),
        }
    }
}

/// The driver of `device`.
pub(crate) fn driver(device: &Device) -> vk::DriverId {
    let core = device.core();
    let (_, instance) = core.instance.raw();
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    // SAFETY: the physical device is the instance's, of Vulkan 1.3 or later, which defines the
    // driver's properties; `driver` lives through the call.
    unsafe { instance.get_physical_device_properties2(core.physical, &mut properties) };
    driver.driver_id
}

/// The processes a budget whose count moves from process to process measures in
/// ([`counts_in_children`]): one after another, each a process of its own, so the least of their
/// counts holds a bar where one process's would not.
pub(crate) const CHILDREN: usize = 4;

/// The word that opens a child's line giving its count ([`report`]).
const COUNT: &str = "CHILD-COUNT";

/// Prints the line giving a child's `count` to [`counts_in_children`].
pub(crate) fn report(count: u64) {
    report_rows(&[count]);
}

/// Prints the line giving a child's `counts`, one of each row, to [`rows_in_children`].
pub(crate) fn report_rows(counts: &[u64]) {
    let words: Vec<String> = counts.iter().map(u64::to_string).collect();
    println!("{COUNT} {}", words.join(" "));
}

/// The counts the ignored test `child` (its path in this test binary) reports ([`report`]), one
/// for each of [`CHILDREN`] processes, with `env` set beside the calling process's environment.
/// `Err` names the child that failed or reported no count, with its output.
pub(crate) fn counts_in_children(
    child: &str,
    env: &[(&str, &str)],
) -> Result<[u64; CHILDREN], String> {
    match rows_in_children(child, env)?[..] {
        [counts] => Ok(counts),
        ref rows => Err(format!("{child} reported {} counts, not one", rows.len())),
    }
}

/// [`counts_in_children`] of a child that reports a count for each of its rows ([`report_rows`]):
/// each row's counts, one a process, as many rows in every process.
pub(crate) fn rows_in_children(
    child: &str,
    env: &[(&str, &str)],
) -> Result<Vec<[u64; CHILDREN]>, String> {
    let binary = std::env::current_exe().map_err(|error| format!("the test binary: {error}"))?;
    let mut rows = Vec::new();
    for at in 0..CHILDREN {
        let counts = child_counts(&binary, child, env, at)?;
        if at == 0 {
            rows.resize(counts.len(), [0; CHILDREN]);
        }
        if counts.len() != rows.len() {
            return Err(format!(
                "child {at} of {child} reported {} rows, the first {}",
                counts.len(),
                rows.len()
            ));
        }
        for (row, count) in rows.iter_mut().zip(counts) {
            row[at] = count;
        }
    }
    Ok(rows)
}

/// The counts child test `child` of `binary` reports in a process of its own, the `at`th of its
/// calling test's children, with `env` set beside the calling process's environment.
fn child_counts(
    binary: &std::path::Path,
    child: &str,
    env: &[(&str, &str)],
    at: usize,
) -> Result<Vec<u64>, String> {
    let output = std::process::Command::new(binary)
        .args([
            "--exact",
            child,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .envs(env.iter().copied())
        .output()
        .map_err(|error| format!("child {at} of {child}: {error}"))?;
    let text = String::from_utf8_lossy(&output.stdout);
    let reported: Option<Vec<u64>> = (text.split(COUNT).nth(1))
        .and_then(|rest| rest.lines().next())
        .and_then(|line| (line.split_whitespace().map(|word| word.parse().ok())).collect());
    match reported {
        Some(counts) if output.status.success() && !counts.is_empty() => Ok(counts),
        _ => Err(format!(
            "child {at} of {child} ({:?}) reported no count:\n{text}{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )),
    }
}

/// Run only by [`each_count_comes_from_a_process_of_its_own`], in a process of its own: reports
/// its process's id.
#[test]
#[ignore = "a child of each_count_comes_from_a_process_of_its_own"]
fn child_reports_its_process() {
    report(u64::from(std::process::id()));
}

/// [`counts_in_children`] measures in [`CHILDREN`] processes of their own: the counts of a child
/// that reports its process's id are [`CHILDREN`] ids, each different, none the calling
/// process's.
#[test]
fn each_count_comes_from_a_process_of_its_own() {
    let ids = counts_in_children("tests::budget::child_reports_its_process", &[])
        .unwrap_or_else(|error| panic!("{error}"));
    let mut distinct = ids.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        CHILDREN,
        "the children's process ids: {ids:?}"
    );
    let caller = u64::from(std::process::id());
    assert!(
        !ids.contains(&caller),
        "the children's process ids {ids:?} hold the caller's, {caller}"
    );
}
