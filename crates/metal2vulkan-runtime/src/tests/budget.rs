//! The instruction budgets' rule: a device test that holds a count of instructions to a bar
//! measures only in an optimised build. An unoptimised build counts other code: on lavapipe (Mesa
//! 26.2.4) a dispatch of twelve slots retired about 74 000 instructions unoptimised with serde
//! 1.0.229 in the lock and about 82 000 with 1.0.230, though no call on its path reaches serde,
//! and about 3 150 optimised with either. So in an unoptimised build such a test prints
//! `INSTRUCTIONS-NOT-MEASURED <device>: unoptimised build` and passes. The build is decided when
//! the test compiles, by `debug_assertions`, which an optimised profile leaves off.
//!
//! Having measured, a budget test prints `INSTRUCTIONS-MEASURED <test> <device>: optimised build`
//! ([`measured`]). `scripts/instruction-budgets` runs the budget tests in a release build and fails
//! unless every test it ran printed that line and none printed `INSTRUCTIONS-NOT-MEASURED`.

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

/// Prints the line saying budget test `test` measured on device `name` in an optimised build.
pub(crate) fn measured(test: &str, name: &str) {
    println!("{MEASURED} {test} {name}: optimised build");
}
